package polyregion.ast.pass

import java.nio.charset.StandardCharsets

import scala.annotation.tailrec
import scala.collection.mutable.ListBuffer

import polyregion.ast.Traversal.*
import polyregion.ast.{Log, PolyAST as p, *, given}

// lowers `assert(code, message)` to a structured exit: an asserting lane raises a flag, fences its
// remaining per-lane work, and drains out - but still runs every collective barrier (and the code that feeds
// it) so a divergent assert cannot deadlock the workgroup. runs post-mono after inlining but before the arena
// passes, so a runtime message's copy loop is arena-lowered with the rest; a no-op without asserts. an entry
// that asserts gains `var #asserted = false` and a leading `#error: i8*` arg (leading so the arena passes'
// view args cannot displace it) the dispatch fills with a zeroed `[code:u32 little-endian][message: NUL-
// terminated, up to AssertMessageLimit]` buffer. the flag + break + guard are pure control flow and lower
// identically on every backend
// examples:
//   assert(c, m)             ->  #asserted = true; #error[0..4) = c (le);        // then m's bytes inlined
//   while (b) { p[i]=v; a }  ->  while (b) { if (#asserted) break; p[i]=v; a }   // a barrier-free loop drains
//   p[i]=v; a; q[i]=w        ->  p[i]=v; a; if (!#asserted) { q[i]=w }           // the tail is fenced
//   a; barrier(); q          ->  a; barrier(); if (!#asserted) { q }             // the barrier stays unfenced
// edge cases:
//   value-returning entry        ->  drains to `return poison`; the host discards it once it reads the buffer
//   string-literal message       ->  inlined as byte stores (rusticl's SPIR-V loader panics on a string global)
//   assert in a barrier loop     ->  no break; per-lane work is fenced, barriers and induction run on every lane
// an element boundary (a `Try` whose only handler names `Conventions.ElementBoundary`, emitted around the user
// functor invocation of a parallel algorithm) ends an exit there instead of at the entry: the flag clears after the
// body, an escaping raise is reported and cleaned up, and the next element runs. a boundary holding a barrier is
// transparent
// try/catch/finally uses the same drain flag plus a dense type tag and one payload slot per raised type:
// the first compatible handler clears the flag and binds its projected payload; an unmatched raise keeps
// draining. finally saves pending exception state, runs once on normal, exceptional, and abrupt exits, and
// replaces the pending exit when the finalizer itself exits.
// a host function reports its assert through the runtime and drains to an early return instead; an internal one
// also stores the flag through a trailing `#raised` arg, so its callers drain in turn, up to an exported function
// or a linked callable, where one body invocation ends like a work-item.
object StructuredExit extends ProgramPass {

  override def phase: p.Pass.Phase = p.Pass.Phase.PostMono

  private val AssertedSym               = p.Conventions.AssertedFlag
  private val ErrorSym                  = p.Conventions.ErrorArg
  private val ErrorPtr                  = p.Type.Ptr(p.Type.IntS8, p.Type.Space.Global)
  private val CodeBytes                 = 4 // the [code:u32 little-endian] prefix; matches polyrt::assertCodeBytes
  private val MessageLimit              = p.Conventions.assertMessageLimit
  private val TagSym                    = "#exn_tag"
  private[pass] val ExceptionSlotPrefix = "#exn_v"
  private val SlotPrefix                = ExceptionSlotPrefix
  private val ExceptionSym              = p.Conventions.ExceptionValue
  private val ExceptionWhatSym          = p.Conventions.ExceptionWhat
  private val ExceptionWhatBufferSym    = "#exn_what"
  private val ExceptionWhatBuffer       = p.Type.Arr(p.Type.IntS8, MessageLimit, p.Type.Space.Private)
  private val ExceptionWhatPtr          = p.Type.Ptr(p.Type.IntS8, p.Type.Space.Private)
  private val ExceptionCodeSym          = p.Conventions.ExceptionCode
  private val AssertTag                 = 0
  private val HostAssertSym             = p.Conventions.HostAbi.BuiltinAssert
  private val RaisedSym                 = "#raised"
  private val RemoteFailedSym           = p.Conventions.HostAbi.RemoteFailed
  private val ErrorMessageSym           = p.Conventions.HostAbi.ErrorMessage
  private val RemoteFailedPrefix        = "#remote_failed"
  private val AssertedPtrSym            = "#asserted_ptr"
  private val DiscardSym                = "#raised_discard"
  private val FlagPtr                   = p.Type.Ptr(p.Type.Bool1, p.Type.Space.Private)

  private val asserted    = sel(p.Named(AssertedSym, p.Type.Bool1))
  private val assertedPtr = p.Named(AssertedPtrSym, FlagPtr)
  private val raisedArg   = p.Named(RaisedSym, FlagPtr)
  private val error       = sel(p.Named(ErrorSym, ErrorPtr))
  private val tagSel      = sel(p.Named(TagSym, p.Type.IntS32))

  private val BoundaryKind = p.ExceptionKind(p.Type.Nothing, p.Conventions.ElementBoundary)

  @SuppressWarnings(Array("bonsai:test-only-member"))
  private[pass] def elementBoundary(body: List[p.Stmt]): p.Stmt =
    p.Stmt.Try(body, List(p.Handler(Some(BoundaryKind), None, Nil)), Nil)

  private def isBoundary(t: p.Stmt.Try): Boolean = t.fin.isEmpty && (t.handlers match {
    case List(p.Handler(Some(kind), None, Nil)) => kind == BoundaryKind
    case _                                      => false
  })

  private def swallows(t: p.Stmt.Try): Boolean = isBoundary(t) && !t.body.exists(containsBarrier)

  private def declarations(body: List[p.Stmt]): List[p.Named] = body.flatMap {
    case p.Stmt.Var(n, _, _)                      => List(n)
    case p.Stmt.While(_, b)                       => declarations(b)
    case p.Stmt.ForRange(induction = i, body = b) => i :: declarations(b)
    case p.Stmt.Cond(_, t, f)                     => declarations(t) ::: declarations(f)
    case p.Stmt.Raise(_, _, cleanup)              => declarations(cleanup)
    case p.Stmt.Try(b, hs, fin) =>
      declarations(b) ::: hs.flatMap(h => h.binder.toList ::: declarations(h.body)) ::: declarations(fin)
    case p.Stmt.Annotated(inner, _, _) => declarations(List(inner))
    case _                             => Nil
  }

  private def renameDeclared(stmts: List[p.Stmt], rename: p.Named => p.Named): List[p.Stmt] = stmts
    .modifyAll[p.Term] {
      case p.Term.Select(root, steps, tpe) => p.Term.Select(rename(root), steps, tpe)
      case other                           => other
    }
    .modifyAll[p.Stmt](Binders.renameBinders(rename))

  private final class FinallySymbols(body: List[p.Stmt]) {
    private var counter = 0L
    private val occupied = scala.collection.mutable.Set.from(
      declarations(body).map(_.symbol) ::: body.flatMap(
        _.collectWhere[p.Term] { case p.Term.Select(root, _, _) => root.symbol }
      )
    )

    def fresh(suffix: String): String = {
      counter += 1
      var candidate = s"#finally${counter}_$suffix"
      while (occupied(candidate)) {
        counter += 1
        candidate = s"#finally${counter}_$suffix"
      }
      occupied += candidate
      candidate
    }
  }

  private def materialiseFinally(stmts: List[p.Stmt], symbols: FinallySymbols): List[p.Stmt] = {

    def freshCopy(stmts: List[p.Stmt]): List[p.Stmt] = {
      val declared           = declarations(stmts)
      val names              = declared.distinct.map(n => n -> n.copy(symbol = symbols.fresh(n.symbol))).toMap
      def rename(n: p.Named) = names.getOrElse(n, n)
      renameDeclared(stmts, rename)
    }

    def rewrite(body: List[p.Stmt], cleanups: List[(List[p.Stmt], Int)], loopDepth: Int): List[p.Stmt] = {
      val enclosing = cleanups.filter(_._2 >= loopDepth)
      body.flatMap {
        case r: p.Stmt.Return => cleanups.flatMap((fin, _) => freshCopy(fin)) :+ r
        case p.Stmt.Break =>
          enclosing.flatMap((fin, _) => freshCopy(fin)) :+ p.Stmt.Break
        case p.Stmt.Cont =>
          enclosing.flatMap((fin, _) => freshCopy(fin)) :+ p.Stmt.Cont
        case p.Stmt.Cond(c, t, f) =>
          List(p.Stmt.Cond(c, rewrite(t, cleanups, loopDepth), rewrite(f, cleanups, loopDepth)))
        case p.Stmt.While(c, b) => List(p.Stmt.While(c, rewrite(b, cleanups, loopDepth + 1)))
        case p.Stmt.ForRange(i, lb, ub, step, b) =>
          List(p.Stmt.ForRange(i, lb, ub, step, rewrite(b, cleanups, loopDepth + 1)))
        case p.Stmt.Try(b, hs, fin) =>
          if (fin.isEmpty)
            List(
              p.Stmt.Try(
                rewrite(b, cleanups, loopDepth),
                hs.map(h => h.copy(body = rewrite(h.body, cleanups, loopDepth))),
                Nil
              )
            )
          else {
            val completed    = p.Named(symbols.fresh("done"), p.Type.Bool1)
            val rewrittenFin = rewrite(fin, cleanups, loopDepth)
            val runOnce      = p.Stmt.Mut(sel(completed), p.Expr.Alias(p.Term.Bool1Const(true))) :: rewrittenFin
            val nested       = (runOnce -> loopDepth) :: cleanups
            List(
              p.Stmt.Var(completed, Some(p.Expr.Alias(p.Term.Bool1Const(false))), isMutable = true),
              p.Stmt.Try(
                rewrite(b, nested, loopDepth),
                hs.map { h =>
                  val body = rewrite(h.body, nested, loopDepth)
                  h.copy(body = List(p.Stmt.Cond(sel(completed), List(p.Stmt.Rethrow), body)))
                },
                List(p.Stmt.Cond(sel(completed), Nil, runOnce))
              )
            )
          }
        case p.Stmt.Annotated(inner, pos, comment) =>
          rewrite(List(inner), cleanups, loopDepth).map(p.Stmt.Annotated(_, pos, comment))
        case other => List(other)
      }
    }

    rewrite(stmts, Nil, 0)
  }

  private def isAssert(s: p.Stmt): Boolean = s match {
    case p.Stmt.Var(_, Some(p.Expr.SpecOp(p.Spec.Assert(_, _))), _) => true
    case _                                                          => false
  }

  private def isBarrier(s: p.Stmt): Boolean = s match {
    case p.Stmt.Var(
          _,
          Some(p.Expr.SpecOp(p.Spec.GpuBarrierGlobal | p.Spec.GpuBarrierLocal | p.Spec.GpuBarrierAll)),
          _
        ) =>
      true
    case _ => false
  }

  private def mayAssert(s: p.Stmt): Boolean       = s.collectFirst_[p.Stmt] { case x if isAssert(x) => x }.isDefined
  private def containsBarrier(s: p.Stmt): Boolean = s.collectFirst_[p.Stmt] { case x if isBarrier(x) => x }.isDefined

  private def pureSpec(spec: p.Spec): Boolean = spec match {
    case _: p.Spec.GpuGlobalIdx | _: p.Spec.GpuGlobalSize | _: p.Spec.GpuGroupIdx | _: p.Spec.GpuGroupSize |
        _: p.Spec.GpuLocalIdx | _: p.Spec.GpuLocalSize | p.Spec.GpuLaneIdx | p.Spec.GpuSubgroupSize =>
      true
    case p.Spec.GpuBarrierGlobal | p.Spec.GpuBarrierLocal | p.Spec.GpuBarrierAll | p.Spec.GpuFenceGlobal |
        p.Spec.GpuFenceLocal | p.Spec.GpuFenceAll =>
      true
    case _ => false
  }

  private def effectfulExpr(expr: p.Expr): Boolean = expr match {
    case p.Expr.Alias(_)   => false
    case p.Expr.SpecOp(op) => !pureSpec(op)
    case p.Expr.MathOp(_) | p.Expr.IntrOp(_) | p.Expr.Cast(_, _) | p.Expr.BitCast(_, _) | p.Expr.OffsetOf(_, _) |
        p.Expr.SizeOf(_) | p.Expr.RefTo(_, _, _, _, _) =>
      false
    case p.Expr.Index(_, _, _) | p.Expr.Alloc(_, _, _, _) | p.Expr.Invoke(_, _, _, _, _) |
        p.Expr.ForeignCall(_, _, _) =>
      true
  }

  private def effectfulTerm(term: p.Term): Boolean = term match {
    case p.Term.Select(_, steps, tpe) => steps.nonEmpty || tpe.isInstanceOf[p.Type.Ptr]
    case _                            => false
  }

  private def effectful(s: p.Stmt): Boolean = s match {
    case p.Stmt.Var(_, expr, _)        => expr.exists(effectfulExpr)
    case p.Stmt.Mut(target, expr)      => effectfulTerm(target) || effectfulExpr(expr)
    case p.Stmt.Update(_, _, _)        => true
    case p.Stmt.Raise(_, _, _)         => true
    case p.Stmt.Rethrow                => true
    case p.Stmt.Return(value)          => effectfulExpr(value)
    case p.Stmt.Annotated(inner, _, _) => effectful(inner)
    case _                             => false
  }

  private def defined(s: p.Stmt): Option[String] = s match {
    case p.Stmt.Var(n, _, _)                        => Some(n.symbol)
    case p.Stmt.Mut(p.Term.Select(root, Nil, _), _) => Some(root.symbol)
    case p.Stmt.Annotated(inner, _, _)              => defined(inner)
    case _                                          => None
  }

  private def used(s: p.Stmt): Set[String] = {
    val terms = s match {
      case p.Stmt.Var(_, expr, _)          => expr.collectAll[p.Term]
      case p.Stmt.Mut(target, expr)        => target :: expr.collectAll[p.Term]
      case p.Stmt.Update(lhs, idx, value)  => List(lhs, idx, value)
      case p.Stmt.Raise(v, _, _)           => List(v)
      case p.Stmt.Return(v)                => List(v)
      case p.Stmt.Cond(c, _, _)            => List(c)
      case p.Stmt.While(c, _)              => List(c)
      case p.Stmt.ForRange(_, l, u, st, _) => List(l, u, st)
      case _                               => Nil
    }
    terms.collect { case p.Term.Select(n, _, _) => n.symbol }.toSet
  }

  private object Loop {
    def unapply(s: p.Stmt): Option[List[p.Stmt]] = s match {
      case p.Stmt.While(_, body)     => Some(body)
      case p.Stmt.ForRange(body = b) => Some(b)
      case _                         => None
    }
  }

  private def tainted(body: List[p.Stmt]): Set[String] = {
    val stmts = body.collectAll[p.Stmt]
    val flows = stmts.map { s =>
      val nested = s match {
        case c: p.Stmt.Cond => (c.trueBr ::: c.falseBr).flatMap(_.collectAll[p.Stmt].flatMap(defined(_)))
        case Loop(b)        => b.collectAll[p.Stmt].flatMap(defined(_))
        case _              => Nil
      }
      (used(s), defined(s).toList ::: nested)
    }
    @tailrec def grow(names: Set[String]): Set[String] = {
      val next = names ++ flows.flatMap((uses, defs) => if (uses.exists(names)) defs else Nil)
      if (next.size == names.size) names else grow(next)
    }
    grow(stmts.filter(effectful(_)).flatMap(defined(_)).toSet)
  }

  private def diverges(ss: List[p.Stmt]): Boolean = ss.exists {
    case p.Stmt.Break | p.Stmt.Cont    => true
    case s if containsBarrier(s)       => true
    case p.Stmt.Cond(_, t, f)          => diverges(t) || diverges(f)
    case p.Stmt.While(_, b)            => diverges(b)
    case p.Stmt.ForRange(body = b)     => diverges(b)
    case p.Stmt.Annotated(inner, _, _) => diverges(List(inner))
    case p.Stmt.Try(b, hs, fin)        => diverges(b) || hs.exists(h => diverges(h.body)) || diverges(fin)
    case _                             => false
  }

  private def hasDivergentDrain(body: List[p.Stmt], flagNeeded: Boolean): Boolean = {
    def control(ss: List[p.Stmt], taint: Set[String]): Boolean = ss.exists {
      case c: p.Stmt.Cond if diverges(c.trueBr) || diverges(c.falseBr) => used(c).exists(taint)
      case l @ Loop(_)                                                 => used(l).exists(taint)
      case _                                                           => false
    }
    if (!flagNeeded) false
    else
      body.collectAll[p.Stmt].exists {
        case l @ Loop(b) if b.exists(containsBarrier(_)) =>
          val taint = tainted(b)
          used(l).exists(taint) || control(b, taint)
        case _ => false
      }
  }

  private def isHost(f: p.Function): Boolean =
    f.affinity == p.Function.Affinity.Host && f.convention == p.CallConvention.RegularCall

  private val allocationMessage = "device heap exhausted"

  private def guardAllocations(program: p.Program): p.Program = {
    def guardFunction(f: p.Function): p.Function = {
      val fresh = Binders.freshNamer(f, "_alloc_guard_")
      def guard(a: p.Expr.Alloc, ptr: p.Term): List[p.Stmt] = {
        val code = p.Term.IntU32Const(p.Enums.AssertCode.Allocation.value)
        val assertion =
          p.Stmt.Var(
            fresh(p.Type.Unit0),
            Some(p.Expr.SpecOp(p.Spec.Assert(code, p.Term.StringConst(allocationMessage)))),
            false
          )
        val size    = fresh(p.Type.IntS64)
        val nonzero = fresh(p.Type.Bool1)
        val isNull  = fresh(p.Type.Bool1)
        val nullPtr = p.Term.NullPtrConst(a.comp, a.space, a.region)
        List(
          p.Stmt.Var(size, Some(p.Expr.Cast(a.size, p.Type.IntS64))),
          p.Stmt.Var(nonzero, Some(p.Expr.IntrOp(p.Intr.LogicNeq(sel(size), p.Term.IntS64Const(0))))),
          p.Stmt.Var(isNull, Some(p.Expr.IntrOp(p.Intr.LogicEq(ptr, nullPtr)))),
          p.Stmt.Cond(sel(nonzero), List(p.Stmt.Cond(sel(isNull), List(assertion), Nil)), Nil)
        )
      }
      val body = Binders.mapStmts(f.body) {
        case s @ p.Stmt.Var(n, Some(a @ p.Expr.Alloc(_, _, p.Type.Space.Global, _)), _) => s :: guard(a, sel(n))
        case p.Stmt.Mut(lhs, a @ p.Expr.Alloc(_, _, p.Type.Space.Global, _)) =>
          val tmp = fresh(p.Type.Ptr(a.comp, a.space))
          p.Stmt.Var(tmp, Some(a), false) :: guard(a, sel(tmp)) ::: List(p.Stmt.Mut(lhs, p.Expr.Alias(sel(tmp))))
        case other => List(other)
      }
      f.copy(body = body)
    }
    program.copy(
      entry = program.entry.map(guardFunction),
      functions = program.functions.map(f => if (isHost(f)) guardFunction(f) else f)
    )
  }

  private def isRemote(s: p.Stmt): Boolean = s match {
    case p.Stmt.Var(_, Some(p.Expr.SpecOp(spec)), _) => isRemote(spec)
    case p.Stmt.Mut(_, p.Expr.SpecOp(spec))          => isRemote(spec)
    case p.Stmt.Annotated(inner, _, _)               => isRemote(inner)
    case _                                           => false
  }

  private def isRemote(spec: p.Spec): Boolean = spec match {
    case _: (p.Spec.RemoteLaunch | p.Spec.RemoteAlloc | p.Spec.RemoteTempAlloc | p.Spec.RemoteFree |
          p.Spec.RemoteMemcpy | p.Spec.RemoteSync | p.Spec.RemoteExtent) =>
      true
    case _ => false
  }

  private def remoteFailureCheck(index: Int): List[p.Stmt] = {
    val failed  = p.Named(s"$RemoteFailedPrefix$index", p.Type.Bool1)
    val message = p.Named(s"$RemoteFailedPrefix${index}_message", ErrorPtr)
    val reason  = p.Expr.SpecOp(p.Spec.Assert(p.Term.IntU32Const(p.Enums.AssertCode.Runtime.value), sel(message)))
    List(
      p.Stmt.Var(failed, Some(p.Expr.ForeignCall(RemoteFailedSym, Nil, p.Type.Bool1))),
      p.Stmt.Cond(
        sel(failed),
        List(
          p.Stmt.Var(message, Some(p.Expr.ForeignCall(ErrorMessageSym, Nil, ErrorPtr))),
          p.Stmt.Var(p.Named(s"$RemoteFailedPrefix${index}_assert", p.Type.Unit0), Some(reason))
        ),
        Nil
      )
    )
  }

  private def checkRemoteFailures(f: p.Function): p.Function = {
    def block(body: List[p.Stmt], first: Int): (List[p.Stmt], Int) =
      body.foldLeft((List.empty[p.Stmt], first)) { case ((out, next), stmt) =>
        val (inner, after) = stmt match {
          case p.Stmt.Cond(c, taken, other) =>
            val (t, n) = block(taken, next)
            val (o, m) = block(other, n)
            (p.Stmt.Cond(c, t, o), m)
          case p.Stmt.While(c, loop) =>
            val (l, n) = block(loop, next)
            (p.Stmt.While(c, l), n)
          case p.Stmt.ForRange(i, lb, ub, step, loop) =>
            val (l, n) = block(loop, next)
            (p.Stmt.ForRange(i, lb, ub, step, l), n)
          case p.Stmt.Try(attempt, handlers, fin) =>
            val (a, n) = block(attempt, next)
            val (hs, m) = handlers.foldLeft((List.empty[p.Handler], n)) { case ((done, at), h) =>
              val (handled, to) = block(h.body, at)
              (done :+ h.copy(body = handled), to)
            }
            val (r, k) = block(fin, m)
            (p.Stmt.Try(a, hs, r), k)
          case p.Stmt.Annotated(wrapped, position, comment) if !isRemote(wrapped) =>
            val (checked, n) = block(List(wrapped), next)
            (p.Stmt.Annotated(checked.head, position, comment), n)
          case other => (other, next)
        }
        if (isRemote(inner)) (out ::: inner :: remoteFailureCheck(after), after + 1) else (out :+ inner, after)
      }
    f.copy(body = block(f.body, 0)._1)
  }

  private def callee(s: p.Stmt): Option[p.Sym] = s match {
    case p.Stmt.Var(_, Some(p.Expr.Invoke(p.Type.FnRef(f), _, _, _, _)), _) => Some(f)
    case p.Stmt.Mut(_, p.Expr.Invoke(p.Type.FnRef(f), _, _, _, _))          => Some(f)
    case p.Stmt.Return(p.Expr.Invoke(p.Type.FnRef(f), _, _, _, _))          => Some(f)
    case _                                                                  => None
  }

  private def flagRef(flag: p.Named): p.Expr =
    p.Expr.RefTo(sel(flag), None, p.Type.Bool1, p.Type.Space.Private, p.Region.Rooted(flag))

  private def passFlag(body: List[p.Stmt], raising: Set[p.Sym], flag: p.Named): List[p.Stmt] =
    body.modifyAll[p.Expr] {
      case invoke @ p.Expr.Invoke(p.Type.FnRef(f), _, _, args, _) if raising(f) => invoke.copy(args = args :+ sel(flag))
      case other                                                                => other
    }

  private final class Flow(defs: List[p.StructDef], val raising: Set[p.Sym] = Set.empty) {
    private val byName      = defs.map(d => d.name -> d).toMap
    private val baseByField = defs.map(d => s"${p.Conventions.BaseFieldPrefix}_${d.name.fqcn}" -> d).toMap

    def projection(from: p.Type, to: p.Type): Option[List[p.PathStep]] =
      if (from == to) Some(Nil)
      else
        (from, to) match {
          case (s: p.Type.Struct, target: p.Type.Struct) =>
            byName
              .get(s.name)
              .toList
              .flatMap(_.members)
              .collect {
                case p.Named(name, parent: p.Type.Struct, _) if name.startsWith(p.Conventions.BaseFieldPrefix) =>
                  name -> parent
              }
              .iterator
              .flatMap { (name, parent) =>
                val direct = baseByField.get(name)
                if (direct.exists(d => d.name == target.name || (d.name != parent.name && d.parents.contains(target))))
                  Some(List(p.PathStep.Field(name)))
                else projection(parent, to).map(p.PathStep.Field(name) :: _)
              }
              .nextOption()
          case _ => None
        }

    private def convertible(raised: p.Type, caught: p.Type): Boolean = (raised, caught) match {
      case (s: p.Type.Struct, p.Type.Struct(_, _)) =>
        byName.get(s.name).exists(_.parents.contains(caught)) && projection(raised, caught).isDefined
      case (p.Type.Ptr(p.Type.Nothing, p.Type.Space.Constant), p.Type.Ptr(_, _))        => true
      case (p.Type.Ptr(from, _), p.Type.Ptr(p.Type.Unit0, _)) if from != p.Type.Nothing => true
      case (p.Type.Ptr(from: p.Type.Struct, _), p.Type.Ptr(to: p.Type.Struct, _)) =>
        byName.get(from.name).exists(_.parents.contains(to)) && projection(from, to).isDefined
      case _ => false
    }

    def catches(handler: p.Handler, raised: p.ExceptionKind): Boolean =
      handler.caught.forall(_.catches(raised)(convertible))

    private def rethrowsCurrent(stmts: List[p.Stmt]): Boolean = stmts.exists {
      case p.Stmt.Rethrow                => true
      case p.Stmt.Cond(_, t, f)          => rethrowsCurrent(t) || rethrowsCurrent(f)
      case p.Stmt.While(_, b)            => rethrowsCurrent(b)
      case p.Stmt.ForRange(body = b)     => rethrowsCurrent(b)
      case p.Stmt.Annotated(inner, _, _) => rethrowsCurrent(List(inner))
      case p.Stmt.Try(body, _, fin)      => rethrowsCurrent(body) || rethrowsCurrent(fin)
      case _                             => false
    }

    private def unhandled(t: p.Stmt.Try): Set[p.ExceptionKind] = raised(t.body).filter { thrown =>
      t.handlers.find(h => catches(h, thrown)).forall(h => rethrowsCurrent(h.body))
    }

    def raised(stmts: List[p.Stmt]): Set[p.ExceptionKind] = stmts.iterator.flatMap(raised).toSet

    private def raised(s: p.Stmt): Set[p.ExceptionKind] = s match {
      case p.Stmt.Raise(_, exceptionKind, _) => Set(exceptionKind)
      case p.Stmt.Rethrow                    => Set.empty
      case p.Stmt.Cond(_, t, f)              => raised(t) ++ raised(f)
      case p.Stmt.While(_, b)                => raised(b)
      case p.Stmt.ForRange(body = b)         => raised(b)
      case p.Stmt.Annotated(inner, _, _)     => raised(inner)
      case t: p.Stmt.Try if swallows(t)      => Set.empty
      case t: p.Stmt.Try                     => unhandled(t) ++ raised(t.handlers.flatMap(_.body)) ++ raised(t.fin)
      case _                                 => Set.empty
    }

    def callsRaising(s: p.Stmt): Boolean = callee(s).exists(raising)
    def exits(s: p.Stmt): Boolean        = isAssert(s) || callsRaising(s)
    def mayExit(s: p.Stmt): Boolean      = s.collectFirst_[p.Stmt] { case x if exits(x) => x }.isDefined

    def escapes(s: p.Stmt): Boolean = s match {
      case _ if exits(s)                 => true
      case p.Stmt.Raise(_, _, _)         => true
      case p.Stmt.Rethrow                => true
      case p.Stmt.Cond(_, t, f)          => t.exists(escapes) || f.exists(escapes)
      case p.Stmt.While(_, b)            => b.exists(escapes)
      case p.Stmt.ForRange(body = b)     => b.exists(escapes)
      case p.Stmt.Annotated(inner, _, _) => escapes(inner)
      case t: p.Stmt.Try if swallows(t)  => false
      case t: p.Stmt.Try =>
        t.body.exists(mayExit) || t.handlers.exists(_.body.exists(escapes)) || t.fin.exists(escapes) ||
        unhandled(t).nonEmpty
      case _ => false
    }

    def reportsRaise(s: p.Stmt): Boolean =
      s.collectFirst_[p.Stmt] { case t: p.Stmt.Try if swallows(t) && raised(t.body).nonEmpty => t }.isDefined
  }

  private def hasStorage(t: p.Type): Boolean = t != p.Type.Unit0 && t != p.Type.Nothing

  private final case class Raised(exceptionKind: p.ExceptionKind, cleanup: List[p.Stmt], carriesWhat: Boolean = false) {
    def thrown: p.ExceptionKind = exceptionKind
    def tpe: p.Type             = exceptionKind.tpe
  }

  // Canonical type ordering keeps the dense tags stable in emitted images.
  private def tagTable(f: p.Function): List[Raised] = {
    def walk(body: List[p.Stmt], incomingWhat: Boolean): Vector[Raised] =
      body
        .foldLeft((incomingWhat, Vector.empty[Raised])) { case ((what, found), stmt) =>
          def within(blocks: List[p.Stmt]*) = (what, found ++ blocks.flatMap(walk(_, what)))
          stmt match {
            case p.Stmt.Mut(p.Term.Select(root, Nil, _), _) if root.symbol == ExceptionWhatSym => (true, found)
            case p.Stmt.Raise(_, kind, cleanup) => (false, found :+ Raised(kind, cleanup, what))
            case p.Stmt.Cond(_, taken, other)   => within(taken, other)
            case p.Stmt.While(_, loop)          => within(loop)
            case p.Stmt.ForRange(body = loop)   => within(loop)
            case p.Stmt.Try(attempt, handlers, fin) =>
              within(attempt :: handlers.map(_.body) ::: List(fin)*)
            case p.Stmt.Annotated(inner, _, _) => within(List(inner))
            case _                             => (what, found)
          }
        }
        ._2
    walk(f.body, incomingWhat = false).toList
      .distinctBy(_.thrown)
      .sortBy(x => (x.tpe.canonicalName, x.exceptionKind.sourceName))
  }

  private def observesExceptionWhat(stmts: List[p.Stmt]): Boolean = {
    def termUsesWhat(s: p.Stmt): Boolean = s
      .collectFirst_[p.Term] {
        case t @ p.Term.Select(root, _, _)
            if root.symbol == ExceptionWhatSym || root.symbol.endsWith(p.Conventions.ExceptionWhatSuffix) =>
          t
      }
      .isDefined
    stmts.exists {
      case p.Stmt.Mut(p.Term.Select(root, Nil, _), _) if root.symbol == ExceptionWhatSym => true
      case p.Stmt.While(_, body)                                                         => observesExceptionWhat(body)
      case p.Stmt.ForRange(body = body)                                                  => observesExceptionWhat(body)
      case p.Stmt.Cond(_, ifTrue, ifFalse) => observesExceptionWhat(ifTrue) || observesExceptionWhat(ifFalse)
      case p.Stmt.Try(body, handlers, fin) =>
        observesExceptionWhat(body) || handlers.exists(h => observesExceptionWhat(h.body)) || observesExceptionWhat(fin)
      case p.Stmt.Annotated(inner, _, _) => observesExceptionWhat(List(inner))
      case other                         => termUsesWhat(other)
    }
  }

  private final class Lower(
      tags: List[Raised],
      flow: Flow,
      usesWhat: Boolean,
      finallySymbols: FinallySymbols,
      report: Boolean,
      hasFlag: Boolean
  ) {

    private val tagOf   = tags.map(_.thrown).zipWithIndex.map((t, i) => t -> (i + 1)).toMap
    private val raised  = tags.map(x => x.thrown -> x).toMap
    private var counter = 0L

    private def fresh(tpe: p.Type): p.Named = {
      counter += 1
      p.Named(s"#as$counter", tpe)
    }

    private def freshCopy(stmts: List[p.Stmt]): List[p.Stmt] = {
      def declarations(body: List[p.Stmt]): List[p.Named] = body.flatMap {
        case p.Stmt.Var(n, _, _)                      => List(n)
        case p.Stmt.While(_, b)                       => declarations(b)
        case p.Stmt.ForRange(induction = i, body = b) => i :: declarations(b)
        case p.Stmt.Cond(_, t, f)                     => declarations(t) ::: declarations(f)
        case p.Stmt.Try(b, hs, fin) =>
          declarations(b) ::: hs.flatMap(h => h.binder.toList ::: declarations(h.body)) ::: declarations(fin)
        case p.Stmt.Annotated(inner, _, _) => declarations(List(inner))
        case _                             => Nil
      }
      val names                       = declarations(stmts).distinct.map(n => n -> fresh(n.tpe)).toMap
      def rename(n: p.Named): p.Named = names.getOrElse(n, n)
      renameDeclared(stmts, rename)
    }

    private def let(tpe: p.Type, e: p.Expr, into: ListBuffer[p.Stmt]): p.Term = {
      val n = fresh(tpe)
      into += p.Stmt.Var(n, Some(e))
      sel(n)
    }

    private def ifThen(test: p.Expr, taken: List[p.Stmt], els: List[p.Stmt]): List[p.Stmt] = {
      val c = fresh(p.Type.Bool1)
      List(p.Stmt.Var(c, Some(test)), p.Stmt.Cond(sel(c), taken, els))
    }

    private def selectTag(
        subject: p.Term,
        cases: List[(p.ExceptionKind, List[p.Stmt])],
        otherwise: List[p.Stmt] = Nil
    ): List[p.Stmt] =
      cases.foldRight(otherwise) { case ((tpe, taken), els) =>
        ifThen(p.Expr.IntrOp(p.Intr.LogicEq(subject, p.Term.IntS32Const(tagOf(tpe)))), taken, els)
      }

    private def writeBytes(target: p.Term.Select, offset: Int, bytes: Array[Byte], limit: Int): List[p.Stmt] =
      bytes
        .take(math.max(0, math.min(limit, MessageLimit)))
        .zipWithIndex
        .map { (byte, k) =>
          p.Stmt.Update(target, p.Term.IntU32Const(offset + k), p.Term.IntS8Const(byte))
        }
        .toList

    // the error buffer is a byte protocol, not a sequence of UTF-16 chars
    private def writeMessage(s: String): List[p.Stmt] =
      writeBytes(error, CodeBytes, s.getBytes(StandardCharsets.UTF_8), MessageLimit)

    private def slotOf(t: p.ExceptionKind): p.Named = p.Named(s"$SlotPrefix${tagOf(t)}", t.tpe)

    private val messageBuffer = p.Named(ExceptionWhatBufferSym, ExceptionWhatBuffer)

    private def messageRef(buffer: p.Named): p.Expr =
      p.Expr.RefTo(
        sel(buffer),
        Some(p.Term.IntU32Const(0)),
        p.Type.IntS8,
        p.Type.Space.Private,
        p.Region.Rooted(buffer)
      )

    def slotDecls: List[p.Stmt] =
      tags.map(_.thrown).filter(t => hasStorage(t.tpe)).map(t => p.Stmt.Var(slotOf(t), None, isMutable = true))

    def messageDecls: List[p.Stmt] =
      Option
        .when(tags.nonEmpty)(
          p.Stmt.Var(messageBuffer, None, isMutable = true) ::
            Option
              .when(usesWhat)(
                p.Stmt.Var(
                  p.Named(ExceptionWhatSym, ExceptionWhatPtr),
                  Some(messageRef(messageBuffer))
                )
              )
              .toList
        )
        .toList
        .flatten

    private def copyCString(
        source: p.Term,
        bound: Int,
        initiallyActive: p.Term = p.Term.Bool1Const(true)
    )(write: (p.Term, p.Term) => List[p.Stmt]): List[p.Stmt] = {
      require(bound > 0)
      val i      = fresh(p.Type.IntU32)
      val active = fresh(p.Type.Bool1)
      val body   = ListBuffer.empty[p.Stmt]
      val ch     = let(p.Type.IntS8, p.Expr.Index(source, sel(i), p.Type.IntS8), body)
      body ++= write(sel(i), ch)
      val next = let(
        p.Type.IntU32,
        p.Expr.IntrOp(p.Intr.Add(sel(i), p.Term.IntU32Const(1), p.Type.IntU32)),
        body
      )
      body += p.Stmt.Mut(sel(i), p.Expr.Alias(next))
      val notNul = let(p.Type.Bool1, p.Expr.IntrOp(p.Intr.LogicNeq(ch, p.Term.IntS8Const(0))), body)
      val within = let(
        p.Type.Bool1,
        p.Expr.IntrOp(p.Intr.LogicLt(next, p.Term.IntU32Const(bound))),
        body
      )
      body += p.Stmt.Mut(sel(active), p.Expr.IntrOp(p.Intr.LogicAnd(notNul, within)))
      List(
        p.Stmt.Var(i, Some(p.Expr.Alias(p.Term.IntU32Const(0))), isMutable = true),
        p.Stmt.Var(active, Some(p.Expr.Alias(initiallyActive)), isMutable = true),
        p.Stmt.While(sel(active), body.toList)
      )
    }

    private def copyMessage(source: p.Term, target: p.Named = messageBuffer): List[p.Stmt] = {
      source match {
        case p.Term.StringConst(s) =>
          val bytes = s.getBytes(StandardCharsets.UTF_8).take(MessageLimit - 1).toList
          return bytes.zipWithIndex.map((byte, i) =>
            p.Stmt.Update(sel(target), p.Term.IntU32Const(i), p.Term.IntS8Const(byte))
          ) :+ p.Stmt.Update(sel(target), p.Term.IntU32Const(bytes.size), p.Term.IntS8Const(0))
        case _ =>
      }
      copyCString(source, MessageLimit - 1)((i, ch) => List(p.Stmt.Update(sel(target), i, ch))) :+
        p.Stmt.Update(sel(target), p.Term.IntU32Const(MessageLimit - 1), p.Term.IntS8Const(0))
    }

    private def copyBuffer(source: p.Named, target: p.Named): List[p.Stmt] = {
      val i  = fresh(p.Type.IntU32)
      val ch = fresh(p.Type.IntS8)
      List(
        p.Stmt.ForRange(
          i,
          p.Term.IntU32Const(0),
          p.Term.IntU32Const(MessageLimit),
          p.Term.IntU32Const(1),
          List(
            p.Stmt.Var(ch, Some(p.Expr.Index(sel(source), sel(i), p.Type.IntS8))),
            p.Stmt.Update(sel(target), sel(i), sel(ch))
          )
        )
      )
    }

    private def assertTag: List[p.Stmt] =
      Option.when(tags.nonEmpty)(p.Stmt.Mut(tagSel, p.Expr.Alias(p.Term.IntS32Const(AssertTag)))).toList

    private def reportCall(code: p.Term, message: p.Term): List[p.Stmt] = {
      val out  = ListBuffer.empty[p.Stmt]
      val text = if (message.tpe == ErrorPtr) message else let(ErrorPtr, p.Expr.Cast(message, ErrorPtr), out)
      let(p.Type.Unit0, p.Expr.ForeignCall(HostAssertSym, List(code, text), p.Type.Unit0), out)
      out.toList
    }

    private def reportAssert(code: p.Term, message: p.Term): List[p.Stmt] =
      reportCall(code, message) ::: p.Stmt.Mut(asserted, p.Expr.Alias(p.Term.Bool1Const(true))) :: assertTag

    private def lowerAssert(code: p.Term, message: p.Term): List[p.Stmt] = {
      val out = ListBuffer[p.Stmt](p.Stmt.Mut(asserted, p.Expr.Alias(p.Term.Bool1Const(true))))
      // do not let a handled raise turn a later assertion into a catchable exception
      if (tags.nonEmpty) out += p.Stmt.Mut(tagSel, p.Expr.Alias(p.Term.IntS32Const(AssertTag)))
      (0 until CodeBytes).foreach { k =>
        val shifted =
          let(p.Type.IntU32, p.Expr.IntrOp(p.Intr.BSR(code, p.Term.IntU32Const(8 * k), p.Type.IntU32)), out)
        val byte = let(p.Type.IntS8, p.Expr.Cast(shifted, p.Type.IntS8), out)
        out += p.Stmt.Update(error, p.Term.IntU32Const(k), byte)
      }
      message match {
        case p.Term.StringConst(s) => out ++= writeMessage(s)
        case _                     =>
          // Materialise a complex select once before the loop. Reusing it in every Index can retain
          // a stale capture-root type after capture flattening.
          val localMessage = fresh(message.tpe)
          out += p.Stmt.Var(localMessage, None, isMutable = true)
          out += p.Stmt.Mut(sel(localMessage), p.Expr.Alias(message))
          out ++= copyCString(sel(localMessage), MessageLimit) { (i, ch) =>
            val write = ListBuffer.empty[p.Stmt]
            val off = let(
              p.Type.IntU32,
              p.Expr.IntrOp(p.Intr.Add(p.Term.IntU32Const(CodeBytes), i, p.Type.IntU32)),
              write
            )
            write += p.Stmt.Update(error, off, ch)
            write.toList
          }
      }
      out.toList
    }

    private def lowerRaise(v: p.Term, exceptionKind: p.ExceptionKind): List[p.Stmt] =
      List(
        p.Stmt.Mut(asserted, p.Expr.Alias(p.Term.Bool1Const(true))),
        p.Stmt.Mut(tagSel, p.Expr.Alias(p.Term.IntS32Const(tagOf(exceptionKind))))
      ) ::: (if (hasStorage(v.tpe)) List(p.Stmt.Mut(sel(slotOf(exceptionKind)), p.Expr.Alias(v))) else Nil)

    private def materialiseRethrow(
        stmts: List[p.Stmt],
        value: p.Term,
        raised: Raised,
        marker: p.Term.Select,
        what: p.Term,
        code: p.Term
    ): (List[p.Stmt], Boolean) = {
      var found = false

      val whatNamed = p.Named(ExceptionWhatSym, ExceptionWhatPtr)
      val codeNamed = p.Named(ExceptionCodeSym, p.Type.IntS32)
      val raiseStmt = p.Stmt.Raise(value, raised.exceptionKind, raised.cleanup)
      def rewrite(body: List[p.Stmt]): List[p.Stmt] = {
        val out = List.newBuilder[p.Stmt]
        body.foreach {
          case p.Stmt.Rethrow =>
            found = true
            out ++= List(
              p.Stmt.Mut(marker, p.Expr.Alias(p.Term.Bool1Const(true))),
              p.Stmt.Mut(sel(whatNamed), p.Expr.Alias(what)),
              p.Stmt.Mut(sel(codeNamed), p.Expr.Alias(code)),
              raiseStmt
            )
          case p.Stmt.Cond(c, t, f)            => out += p.Stmt.Cond(c, rewrite(t), rewrite(f))
          case p.Stmt.While(c, b)              => out += p.Stmt.While(c, rewrite(b))
          case p.Stmt.ForRange(i, l, u, s, b)  => out += p.Stmt.ForRange(i, l, u, s, rewrite(b))
          case p.Stmt.Try(b, hs, fin)          => out += p.Stmt.Try(rewrite(b), hs, rewrite(fin))
          case p.Stmt.Annotated(inner, pos, c) => out ++= rewrite(List(inner)).map(p.Stmt.Annotated(_, pos, c))
          case other                           => out += other
        }
        out.result()
      }
      rewrite(stmts) -> found
    }

    private def cleanupFor(thrown: p.ExceptionKind, storage: p.Named): List[p.Stmt] =
      freshCopy(raised(thrown).cleanup).modifyAll[p.Term] {
        case p.Term.Select(root, steps, selected) if root.symbol == ExceptionSym =>
          p.Term.Select(storage, steps, selected)
        case other => other
      }

    private def runFinally(fin: List[p.Stmt], pendingPossible: Boolean): List[p.Stmt] =
      if (fin.isEmpty) Nil
      else if (!pendingPossible) guard(fin)
      else {
        val savedFlag  = fresh(p.Type.Bool1)
        val savedTag   = Option.when(tags.nonEmpty)(fresh(p.Type.IntS32))
        val savedWhat  = Option.when(tags.nonEmpty && usesWhat)(fresh(ExceptionWhatBuffer))
        val savedCode  = Option.when(tags.nonEmpty)(fresh(p.Type.IntS32))
        val savedSlots = tags.collect { case x if hasStorage(x.tpe) => x.thrown -> fresh(x.tpe) }
        val slotDecls  = savedSlots.map((_, saved) => p.Stmt.Var(saved, None, isMutable = true))
        val saveSlots = selectTag(
          tagSel,
          savedSlots.map((tpe, saved) => tpe -> List(p.Stmt.Mut(sel(saved), p.Expr.Alias(sel(slotOf(tpe))))))
        )
        val restoreSlots = savedTag.fold(List.empty[p.Stmt])(tag =>
          selectTag(
            sel(tag),
            savedSlots.map((tpe, saved) => tpe -> List(p.Stmt.Mut(sel(slotOf(tpe)), p.Expr.Alias(sel(saved)))))
          )
        )
        val restoreRaised =
          savedTag.toList.map(t => p.Stmt.Mut(tagSel, p.Expr.Alias(sel(t)))) :::
            savedWhat.toList.flatMap(t => copyBuffer(t, messageBuffer)) :::
            savedCode.toList.map(t =>
              p.Stmt.Mut(sel(p.Named(ExceptionCodeSym, p.Type.IntS32)), p.Expr.Alias(sel(t)))
            ) :::
            restoreSlots
        val restore =
          p.Stmt.Mut(asserted, p.Expr.Alias(sel(savedFlag))) ::
            ifThen(p.Expr.Alias(sel(savedFlag)), restoreRaised, Nil)
        val discardPending = savedTag.toList.flatMap(tag =>
          ifThen(
            p.Expr.Alias(sel(savedFlag)),
            selectTag(
              sel(tag),
              savedSlots.map((thrown, saved) => thrown -> cleanupFor(thrown, saved))
            ),
            Nil
          )
        )
        def discardBeforeAbrupt(stmts: List[p.Stmt], loopDepth: Int = 0): List[p.Stmt] = stmts.flatMap {
          case exit: p.Stmt.Return            => freshCopy(discardPending) :+ exit
          case p.Stmt.Break if loopDepth == 0 => freshCopy(discardPending) :+ p.Stmt.Break
          case p.Stmt.Cont if loopDepth == 0  => freshCopy(discardPending) :+ p.Stmt.Cont
          case p.Stmt.While(cond, body) =>
            List(p.Stmt.While(cond, discardBeforeAbrupt(body, loopDepth + 1)))
          case p.Stmt.ForRange(induction, lb, ub, step, body) =>
            List(p.Stmt.ForRange(induction, lb, ub, step, discardBeforeAbrupt(body, loopDepth + 1)))
          case p.Stmt.Cond(cond, ifTrue, ifFalse) =>
            List(
              p.Stmt.Cond(
                cond,
                discardBeforeAbrupt(ifTrue, loopDepth),
                discardBeforeAbrupt(ifFalse, loopDepth)
              )
            )
          case p.Stmt.Try(body, handlers, nestedFin) =>
            List(
              p.Stmt.Try(
                discardBeforeAbrupt(body, loopDepth),
                handlers.map(h => h.copy(body = discardBeforeAbrupt(h.body, loopDepth))),
                discardBeforeAbrupt(nestedFin, loopDepth)
              )
            )
          case p.Stmt.Annotated(inner, pos, comment) =>
            discardBeforeAbrupt(List(inner), loopDepth).map(p.Stmt.Annotated(_, pos, comment))
          case other => List(other)
        }

        List(p.Stmt.Var(savedFlag, Some(p.Expr.Alias(asserted)))) :::
          savedTag.toList.map(t => p.Stmt.Var(t, Some(p.Expr.Alias(tagSel)))) :::
          savedWhat.toList.flatMap(t => p.Stmt.Var(t, None, isMutable = true) :: copyBuffer(messageBuffer, t)) :::
          savedCode.toList.map(t =>
            p.Stmt.Var(t, Some(p.Expr.Alias(sel(p.Named(ExceptionCodeSym, p.Type.IntS32)))))
          ) :::
          slotDecls ::: saveSlots :::
          List(p.Stmt.Mut(asserted, p.Expr.Alias(p.Term.Bool1Const(false)))) :::
          assertTag :::
          discardBeforeAbrupt(guard(fin)) :::
          ifThen(p.Expr.Alias(asserted), discardPending, restore)
      }

    private def bindHandler(
        handler: p.Handler,
        thrown: p.ExceptionKind,
        storage: p.Named,
        body: List[p.Stmt]
    ): List[p.Stmt] =
      (handler.caught.map(_.tpe), handler.binder) match {
        case (Some(caught), Some(binder)) if hasStorage(caught) =>
          val slot = storage
          (thrown.tpe, caught) match {
            case (from: p.Type.Ptr, to: p.Type.Ptr) if from != to =>
              val source = sel(slot)
              val init = (from.comp, to.comp) match {
                case (p.Type.Nothing, _) if from.space == p.Type.Space.Constant =>
                  p.Expr.Alias(p.Term.NullPtrConst(to.comp, to.space, p.Region.Opaque))
                case (_, p.Type.Unit0) => p.Expr.Cast(source, to)
                case (fromComp: p.Type.Struct, toComp: p.Type.Struct) =>
                  val projection = flow.projection(fromComp, toComp).get
                  val projected  = p.Term.Select(slot, p.PathStep.Deref :: projection, toComp)
                  val nonNull = p.Expr.IntrOp(
                    p.Intr.LogicNeq(source, p.Term.NullPtrConst(from.comp, from.space, p.Region.Opaque))
                  )
                  val projectedBody = body.modifyAll[p.Term] {
                    case p.Term.Select(root, steps, tpe) if root == binder && steps.nonEmpty =>
                      p.Term.Select(slot, p.PathStep.Deref :: projection ::: steps, tpe)
                    case other => other
                  }
                  val usesPointerValue = body
                    .collectFirst_[p.Term] {
                      case term @ p.Term.Select(root, Nil, _) if root == binder => term
                    }
                    .isDefined
                  if (!usesPointerValue) return projectedBody
                  val nullBinder = fresh(to)
                  val nullBody = freshCopy(body.modifyAll[p.Term] {
                    case p.Term.Select(root, steps, tpe) if root == binder =>
                      p.Term.Select(nullBinder, steps, tpe)
                    case other => other
                  })
                  return ifThen(
                    nonNull,
                    p.Stmt.Var(
                      binder,
                      Some(p.Expr.RefTo(projected, None, toComp, to.space, p.Region.Opaque))
                    ) :: projectedBody,
                    p.Stmt.Var(
                      nullBinder,
                      Some(p.Expr.Alias(p.Term.NullPtrConst(to.comp, to.space, p.Region.Opaque)))
                    ) :: nullBody
                  )
                case _ => throw IllegalStateException(s"invalid pointer handler conversion ${from.repr} -> ${to.repr}")
              }
              p.Stmt.Var(binder, Some(init)) :: body
            case _ =>
              val source = p.Term.Select(slot, flow.projection(thrown.tpe, caught).get, caught)
              val init = binder.tpe match {
                case p.Type.Ptr(component, space) if component == caught =>
                  p.Expr.RefTo(source, None, caught, space, p.Region.Rooted(slot))
                case _ => p.Expr.Alias(source)
              }
              p.Stmt.Var(binder, Some(init)) :: body
          }
        case _ => body
      }

    private def handlerState(handler: p.Handler, suffix: String, tpe: p.Type, value: p.Term): List[p.Stmt] =
      handler.binder.toList.flatMap { binder =>
        val state = p.Named(s"${binder.symbol}$suffix", tpe)
        Option
          .when(
            handler.body.collectFirst_[p.Term] { case s @ p.Term.Select(root, _, _) if root == state => s }.isDefined
          )(
            p.Stmt.Var(state, Some(p.Expr.Alias(value)))
          )
          .toList
      }

    private def lowerTry(
        body: List[p.Stmt],
        handlers: List[p.Handler],
        fin: List[p.Stmt],
        loopDrain: Boolean = false
    ): List[p.Stmt] = {
      val raised     = flow.raised(body)
      val raisedList = raised.toList
      val codeNamed  = p.Named(ExceptionCodeSym, p.Type.IntS32)
      val chain =
        if (raised.isEmpty) Nil
        else
          handlers.foldRight(List.empty[p.Stmt]) { (h, nextHandler) =>
            val matches = raisedList.filter(flow.catches(h, _)).sortBy(tagOf)
            selectTag(
              tagSel,
              matches.map { thrown =>
                val saved        = fresh(thrown.tpe)
                val savedWhat    = Option.when(usesWhat)(fresh(ExceptionWhatBuffer))
                val savedWhatPtr = Option.when(usesWhat)(fresh(ExceptionWhatPtr))
                val savedCode    = fresh(p.Type.IntS32)
                val rethrowing   = fresh(p.Type.Bool1)
                val info         = this.raised(thrown)
                val what = savedWhatPtr.fold[p.Term](
                  p.Term.NullPtrConst(p.Type.IntS8, p.Type.Space.Private, p.Region.Opaque)
                )(sel)
                val (handlerBody, rethrows) =
                  materialiseRethrow(h.body, sel(saved), info, sel(rethrowing), what, sel(savedCode))
                val cleanup = cleanupFor(thrown, saved)
                val finalizer =
                  if (cleanup.isEmpty) Nil
                  else if (rethrows) List(p.Stmt.Cond(sel(rethrowing), Nil, cleanup))
                  else cleanup
                val protectedBody =
                  if (finalizer.isEmpty) handlerBody
                  else materialiseFinally(List(p.Stmt.Try(handlerBody, Nil, finalizer)), finallySymbols)
                val setup = List(p.Stmt.Var(saved, Some(p.Expr.Alias(sel(slotOf(thrown)))))) :::
                  savedWhat.toList
                    .flatMap(t => p.Stmt.Var(t, None, isMutable = true) :: copyBuffer(messageBuffer, t)) :::
                  savedWhat
                    .zip(savedWhatPtr)
                    .toList
                    .map((buffer, ptr) => p.Stmt.Var(ptr, Some(messageRef(buffer)))) :::
                  List(
                    p.Stmt.Var(
                      savedCode,
                      Some(p.Expr.Alias(sel(codeNamed)))
                    )
                  ) :::
                  savedWhatPtr.toList
                    .flatMap(t => handlerState(h, p.Conventions.ExceptionWhatSuffix, ExceptionWhatPtr, sel(t))) :::
                  handlerState(h, p.Conventions.ExceptionCodeSuffix, p.Type.IntS32, sel(savedCode)) :::
                  Option
                    .when(rethrows)(
                      p.Stmt.Var(
                        rethrowing,
                        Some(p.Expr.Alias(p.Term.Bool1Const(false))),
                        isMutable = true
                      )
                    )
                    .toList
                val taken = setup :::
                  p.Stmt.Mut(asserted, p.Expr.Alias(p.Term.Bool1Const(false))) ::
                  bindHandler(h, thrown, saved, guard(protectedBody, loopDrain = loopDrain))
                thrown -> taken
              },
              nextHandler
            )
          }
      val dispatch = if (chain.isEmpty) Nil else List(p.Stmt.Cond(asserted, chain, Nil))
      val pendingPossible = body.exists(flow.mayExit) ||
        raised.exists(t => !handlers.exists(h => flow.catches(h, t))) || handlers.exists(
          _.body.exists(flow.escapes)
        )
      guard(body, loopDrain = loopDrain) ::: dispatch ::: runFinally(fin, pendingPossible)
    }

    private def lower(s: p.Stmt, canBreak: Boolean, breakOnRaise: Boolean, loopDrain: Boolean): List[p.Stmt] =
      s match {
        case p.Stmt.Var(_, Some(p.Expr.SpecOp(p.Spec.Assert(code, message))), _) =>
          if (report) reportAssert(code, message) else lowerAssert(code, message)
        case p.Stmt.Return(call) if flow.callsRaising(s) =>
          val result = fresh(call.tpe)
          val value  = if (call.tpe == p.Type.Unit0) p.Term.Unit0Const else sel(result)
          assertTag ::: p.Stmt.Var(result, Some(call)) ::
            fence(List(p.Stmt.Return(p.Expr.Alias(value))), canBreak, breakOnRaise)
        case _ if flow.callsRaising(s) => assertTag :+ s
        case p.Stmt.Mut(p.Term.Select(root, Nil, _), p.Expr.Alias(source)) if root.symbol == ExceptionWhatSym =>
          if (usesWhat) copyMessage(source) else Nil
        case p.Stmt.Raise(v, exceptionKind, _) =>
          lowerRaise(v, exceptionKind) ::: Option.when(breakOnRaise)(p.Stmt.Break).toList
        case p.Stmt.Rethrow =>
          throw IllegalStateException("rethrow reached structured-exit lowering outside a handler")
        case t: p.Stmt.Try if swallows(t) => guard(t.body, loopDrain = loopDrain) ::: settle(t.body)
        case p.Stmt.Try(b, hs, f)         => lowerTry(b, hs, f, loopDrain)
        case p.Stmt.While(c, b) =>
          val draining = loopDrain || b.exists(containsBarrier)
          List(p.Stmt.While(c, drainTop(b, !draining, draining)))
        case p.Stmt.ForRange(i, lb, ub, st, b) =>
          val draining = loopDrain || b.exists(containsBarrier)
          List(p.Stmt.ForRange(i, lb, ub, st, drainTop(b, !draining, draining)))
        case p.Stmt.Cond(c, t, f) =>
          List(
            p.Stmt.Cond(c, guard(t, canBreak, breakOnRaise, loopDrain), guard(f, canBreak, breakOnRaise, loopDrain))
          )
        case p.Stmt.Annotated(inner, pos, c) =>
          if (loopDrain) guard(List(inner), canBreak, breakOnRaise, loopDrain = true).map(p.Stmt.Annotated(_, pos, c))
          else lower(inner, canBreak, breakOnRaise, loopDrain = false).map(p.Stmt.Annotated(_, pos, c))
        case other => List(other)
      }

    private def drainTop(body: List[p.Stmt], breaking: Boolean, draining: Boolean): List[p.Stmt] =
      if (breaking) {
        val lowered = guard(body, canBreak = true, breakOnRaise = true)
        if (body.exists(flow.escapes)) p.Stmt.Cond(asserted, List(p.Stmt.Break), Nil) :: lowered
        else lowered
      } else guard(body, loopDrain = draining)

    def guard(
        stmts: List[p.Stmt],
        canBreak: Boolean = false,
        breakOnRaise: Boolean = false,
        loopDrain: Boolean = false
    ): List[p.Stmt] = {
      val out = ListBuffer.empty[p.Stmt]
      @annotation.tailrec
      def go(rest: List[p.Stmt]): Unit = rest match {
        case Nil => ()
        case s :: tail =>
          val lowered = lower(s, canBreak, breakOnRaise, loopDrain)
          val emitted =
            if (!loopDrain || !hasFlag || !effectful(s)) lowered
            else
              s match {
                case p.Stmt.Var(n, Some(init), _) if !isAssert(s) && !flow.callsRaising(s) =>
                  p.Stmt.Var(n, None, isMutable = true) ::
                    List(p.Stmt.Cond(asserted, Nil, List(p.Stmt.Mut(sel(n), init))))
                case _ => List(p.Stmt.Cond(asserted, Nil, lowered))
              }
          out ++= emitted
          if (!loopDrain && flow.escapes(s)) out ++= fence(tail, canBreak, breakOnRaise)
          else go(tail)
      }
      go(stmts)
      out.toList
    }

    private def fence(stmts: List[p.Stmt], canBreak: Boolean, breakOnRaise: Boolean): List[p.Stmt] = {
      val (free, rest) = stmts.span(s => !containsBarrier(s))
      rest match {
        case Nil if free.isEmpty => Nil
        case Nil if canBreak =>
          p.Stmt.Cond(asserted, List(p.Stmt.Break), Nil) :: guard(free, canBreak, breakOnRaise)
        case Nil => List(p.Stmt.Cond(asserted, Nil, guard(free, canBreak, breakOnRaise)))
        case barrier :: tail =>
          guard(free, canBreak, breakOnRaise) ::: lower(barrier, canBreak, breakOnRaise, loopDrain = false) :::
            fence(tail, canBreak, breakOnRaise)
      }
    }

    private def exceptionReport: List[p.Stmt] = {
      val code = p.Enums.AssertCode.Exception.value
      val head = (0 until CodeBytes).toList.map { k =>
        p.Stmt.Update(error, p.Term.IntU32Const(k), p.Term.IntS8Const(((code >> (8 * k)) & 0xff).toByte))
      }
      val chain = tags.zipWithIndex.foldRight(List.empty[p.Stmt]) { case ((raised, i), els) =>
        ifThen(
          p.Expr.IntrOp(p.Intr.LogicEq(tagSel, p.Term.IntS32Const(i + 1))),
          writeExceptionMessage(error, CodeBytes, CodeBytes + MessageLimit, raised),
          els
        )
      }
      if (chain.isEmpty) Nil
      else {
        val cleanup = selectTag(tagSel, tags.map(x => x.thrown -> cleanupFor(x.thrown, slotOf(x.thrown))))
        ifThen(p.Expr.IntrOp(p.Intr.LogicNeq(tagSel, p.Term.IntS32Const(AssertTag))), head ::: chain ::: cleanup, Nil)
      }
    }

    // only an escaping raise writes the exception report; assertions already filled the buffer at their site
    def escapeReport: List[p.Stmt] = {
      val report = exceptionReport
      if (report.isEmpty) Nil else List(p.Stmt.Cond(asserted, report, Nil))
    }

    private def integralRep(tpe: p.Type): Option[(p.Type, Int)] = tpe match {
      case p.Type.Bool1 | p.Type.IntU8 | p.Type.IntS8 => Some(p.Type.IntU8 -> 8)
      case p.Type.IntU16 | p.Type.IntS16              => Some(p.Type.IntU16 -> 16)
      case p.Type.IntU32 | p.Type.IntS32              => Some(p.Type.IntU32 -> 32)
      case p.Type.IntU64 | p.Type.IntS64              => Some(p.Type.IntU64 -> 64)
      case _                                          => None
    }

    private def numericConst(tpe: p.Type, value: Long): p.Term = tpe match {
      case p.Type.IntU8  => p.Term.IntU8Const(value.toByte)
      case p.Type.IntU16 => p.Term.IntU16Const(value.toChar)
      case p.Type.IntU32 => p.Term.IntU32Const(value.toInt)
      case p.Type.IntU64 => p.Term.IntU64Const(value)
      case other         => throw IllegalStateException(s"not an unsigned integer type: ${other.repr}")
    }

    private def writeHexDigits(
        target: p.Term.Select,
        base: Int,
        value: p.Term,
        out: ListBuffer[p.Stmt],
        count: Int
    ): Unit =
      integralRep(value.tpe).foreach { (unsigned, bits) =>
        val v =
          if (value.tpe == p.Type.Bool1) {
            val coerced = fresh(p.Type.IntU8)
            out += p.Stmt.Var(coerced, Some(p.Expr.Cast(value, p.Type.IntU8)))
            val masked = fresh(p.Type.IntU8)
            out += p.Stmt.Var(
              masked,
              Some(p.Expr.IntrOp(p.Intr.BAnd(sel(coerced), p.Term.IntU8Const(1), p.Type.IntU8)))
            )
            sel(masked)
          } else if (value.tpe == unsigned) value
          else {
            val n = fresh(unsigned)
            out += p.Stmt.Var(n, Some(p.Expr.Cast(value, unsigned)))
            sel(n)
          }
        (0 until count).foreach { k =>
          val shift   = bits - 4 * (k + 1)
          val shifted = fresh(unsigned)
          out += p.Stmt.Var(shifted, Some(p.Expr.IntrOp(p.Intr.BSR(v, numericConst(unsigned, shift.toLong), unsigned))))
          val digit = fresh(unsigned)
          out += p.Stmt.Var(
            digit,
            Some(p.Expr.IntrOp(p.Intr.BAnd(sel(shifted), numericConst(unsigned, 0xf), unsigned)))
          )
          val small = fresh(p.Type.Bool1)
          out += p.Stmt.Var(small, Some(p.Expr.IntrOp(p.Intr.LogicLt(sel(digit), numericConst(unsigned, 10)))))
          def branch(add: Long): List[p.Stmt] = {
            val b     = ListBuffer.empty[p.Stmt]
            val ascii = fresh(unsigned)
            b += p.Stmt.Var(ascii, Some(p.Expr.IntrOp(p.Intr.Add(sel(digit), numericConst(unsigned, add), unsigned))))
            val byte = fresh(p.Type.IntS8)
            b += p.Stmt.Var(byte, Some(p.Expr.Cast(sel(ascii), p.Type.IntS8)))
            b += p.Stmt.Update(target, p.Term.IntU32Const(base + k), sel(byte))
            b.toList
          }
          out += p.Stmt.Cond(sel(small), branch(48), branch(87))
        }
      }

    private def writeWhat(target: p.Term.Select, base: Int, capacity: Int): List[p.Stmt] = {
      val out = ListBuffer.empty[p.Stmt]
      out ++= copyCString(sel(messageBuffer), capacity) { (i, ch) =>
        val off  = fresh(p.Type.IntU32)
        val body = ListBuffer.empty[p.Stmt]
        body += p.Stmt.Var(off, Some(p.Expr.IntrOp(p.Intr.Add(p.Term.IntU32Const(base), i, p.Type.IntU32))))
        body += p.Stmt.Update(target, sel(off), ch)
        body.toList
      }
      out += p.Stmt.Update(target, p.Term.IntU32Const(base + capacity - 1), p.Term.IntS8Const(0))
      out.toList
    }

    private def writeExceptionMessage(target: p.Term.Select, base: Int, total: Int, raised: Raised): List[p.Stmt] = {
      val out      = ListBuffer.empty[p.Stmt]
      val name     = raised.thrown.sourceName.getBytes(StandardCharsets.UTF_8)
      val integral = integralRep(raised.tpe)
      val digits   = integral.map(_._2 / 4).getOrElse(0)
      val payload  = integral.isDefined || raised.carriesWhat
      val nameCap  = math.max(0, math.min(name.length, total - base - (if (payload) 3 + digits else 1)))
      out ++= writeBytes(target, base, name, nameCap)
      if (!payload) {
        out += p.Stmt.Update(target, p.Term.IntU32Const(base + nameCap), p.Term.IntS8Const(0))
        return out.toList
      }
      val start     = base + nameCap
      val payloadAt = start + 2
      out ++= writeBytes(target, start, Array(':'.toByte, ' '.toByte), total - start)
      val capacity = math.max(0, total - payloadAt - 1)
      integral match {
        case Some((_, bits)) =>
          val written = math.min(bits / 4, capacity)
          writeHexDigits(target, payloadAt, sel(slotOf(raised.thrown)), out, written)
          out += p.Stmt.Update(target, p.Term.IntU32Const(payloadAt + written), p.Term.IntS8Const(0))
        case _ if raised.carriesWhat && capacity > 0 => out ++= writeWhat(target, payloadAt, capacity)
        case _ => out += p.Stmt.Update(target, p.Term.IntU32Const(payloadAt), p.Term.IntS8Const(0))
      }
      out.toList
    }

    private def hostReportFor(raised: Raised, code: p.Term): List[p.Stmt] = {
      val buf = p.Named(s"#exn_report${tagOf(raised.thrown)}", ExceptionWhatBuffer)
      val out = ListBuffer.empty[p.Stmt]
      out += p.Stmt.Var(buf, None, isMutable = true)
      out ++= writeExceptionMessage(sel(buf), 0, MessageLimit, raised)
      out ++= reportCall(code, let(ErrorPtr, messageRef(buf), out))
      out.toList
    }

    def hostEscapeReport: List[p.Stmt] = {
      val code = p.Term.IntU32Const(p.Enums.AssertCode.Exception.value)
      val chain = tags.zipWithIndex.foldRight(List.empty[p.Stmt]) { case ((raised, i), els) =>
        ifThen(
          p.Expr.IntrOp(p.Intr.LogicEq(tagSel, p.Term.IntS32Const(i + 1))),
          hostReportFor(raised, code),
          els
        )
      }
      if (chain.isEmpty) Nil
      else {
        val cleanup = selectTag(tagSel, tags.map(x => x.thrown -> cleanupFor(x.thrown, slotOf(x.thrown))))
        List(
          p.Stmt.Cond(
            asserted,
            ifThen(p.Expr.IntrOp(p.Intr.LogicNeq(tagSel, p.Term.IntS32Const(AssertTag))), chain ::: cleanup, Nil),
            Nil
          )
        )
      }
    }

    // the exit ends at the element boundary; the host reads the error buffer after the launch
    private def settle(body: List[p.Stmt]): List[p.Stmt] = {
      val raises = flow.raised(body).nonEmpty
      if (!raises && !body.exists(flow.mayExit)) Nil
      else {
        val reported = if (raises && !report) exceptionReport else Nil
        List(p.Stmt.Cond(asserted, reported :+ p.Stmt.Mut(asserted, p.Expr.Alias(p.Term.Bool1Const(false))), Nil))
      }
    }
  }

  private enum Exit {
    case Buffer
    case Report(propagates: Boolean)
  }

  private def lowerFunction(source: p.Function, flow: Flow, exit: Exit, log: Log): p.Function = {
    val finallySymbols = FinallySymbols(source.body)
    val e              = source.copy(body = materialiseFinally(source.body, finallySymbols))
    val touched = e
      .collectFirst_[p.Stmt] {
        case s if flow.exits(s)                    => s
        case s @ (_: p.Stmt.Raise | _: p.Stmt.Try) => s
      }
      .isDefined
    val tags       = tagTable(e)
    val flagNeeded = tags.nonEmpty || e.body.exists(flow.mayExit)
    if (!touched) source
    else if (hasDivergentDrain(e.body, flagNeeded))
      throw RuntimeException(
        "raise escaping a loop that also carries a collective barrier is unsupported: draining the loop would " +
          "skip the barrier and deadlock the workgroup"
      )
    else {
      val lower = Lower(
        tags,
        flow,
        observesExceptionWhat(e.body),
        finallySymbols,
        exit != Exit.Buffer,
        flagNeeded
      )
      val lowered = lower.guard(e.body)
      // the deferred path predicts the #error arg before lowering, so pure try/finally must not change the ABI
      if (tags.isEmpty && !e.body.exists(flow.mayExit)) e.copy(body = lowered)
      else {
        val tagDecls =
          if (tags.isEmpty) Nil
          else
            p.Stmt.Var(p.Named(TagSym, p.Type.IntS32), Some(p.Expr.Alias(p.Term.IntS32Const(AssertTag))), true) ::
              lower.messageDecls :::
              p.Stmt.Var(
                p.Named(ExceptionCodeSym, p.Type.IntS32),
                Some(p.Expr.Alias(p.Term.IntS32Const(0))),
                true
              ) :: lower.slotDecls
        val flagDecls = Option
          .when(e.body.exists(_.collectFirst_[p.Stmt] { case s if flow.callsRaising(s) => s }.isDefined))(
            p.Stmt.Var(assertedPtr, Some(flagRef(p.Named(AssertedSym, p.Type.Bool1))))
          )
          .toList
        val decls =
          p.Stmt.Var(p.Named(AssertedSym, p.Type.Bool1), Some(p.Expr.Alias(p.Term.Bool1Const(false))), true) ::
            flagDecls ::: tagDecls
        val (sentinel, drain) = exit match {
          case Exit.Buffer =>
            (if (e.rtn == p.Type.Unit0) p.Term.Unit0Const else p.Term.Poison(e.rtn), lower.escapeReport)
          case Exit.Report(propagates) =>
            defaultTerm(e.rtn) -> (lower.hostEscapeReport :::
              Option.when(propagates)(p.Stmt.Update(sel(raisedArg), p.Term.IntU32Const(0), asserted)).toList)
        }
        val epilogue = if (e.body.exists(flow.escapes)) drain ::: List(p.Stmt.Return(p.Expr.Alias(sentinel))) else Nil
        val decl = exit match {
          case Exit.Buffer =>
            log.info(s"${e.signatureKey}: lowered ${tags.size} raised type(s) to a structured drain + error buffer")
            val needsError =
              e.body.exists(flow.mayExit) || e.body.exists(flow.escapes) || e.body.exists(flow.reportsRaise)
            if (!needsError || (e.moduleCaptures ::: e.termCaptures ::: e.args).exists(_.named.symbol == ErrorSym))
              e.decl
            else withLeadingError(e.decl)
          case Exit.Report(propagates) =>
            log.info(s"${e.signatureKey}: lowered ${tags.size} raised type(s) to a structured drain + runtime report")
            e.decl.remapArgs(if (propagates) e.args :+ p.Arg(raisedArg) else e.args)
        }
        e.copy(decl = decl, body = decls ::: lowered ::: epilogue)
      }
    }
  }

  private def withLeadingError(decl: p.FunctionDecl): p.FunctionDecl = {
    val error = p.Arg(p.Named(ErrorSym, ErrorPtr))
    if (decl.moduleCaptures.nonEmpty) decl.copy(moduleCaptures = error +: decl.moduleCaptures)
    else if (decl.termCaptures.nonEmpty) decl.copy(termCaptures = error +: decl.termCaptures)
    else decl.remapArgs(error +: decl.args)
  }

  private def lowerEntry(program: p.Program, log: Log): p.Program =
    program.entry.fold(program)(entry =>
      program.copy(entry = Some(lowerFunction(entry, Flow(program.defs), Exit.Buffer, log)))
    )

  private def discardRaised(function: p.Function, raising: Set[p.Sym]): p.Function = {
    val discard    = p.Named(DiscardSym, p.Type.Bool1)
    val discardPtr = p.Named(s"${DiscardSym}_ptr", FlagPtr)
    val body       = passFlag(function.body, raising, discardPtr)
    if (body == function.body) function
    else
      function.copy(body =
        p.Stmt.Var(discard, Some(p.Expr.Alias(p.Term.Bool1Const(false))), isMutable = true) ::
          p.Stmt.Var(discardPtr, Some(flagRef(discard))) :: body
      )
  }

  private def lowerHostExits(input: p.Program, log: Log): (p.Program, Boolean) = {
    val program =
      input.copy(entry = input.entry.map(checkRemoteFailures), functions = input.functions.map(checkRemoteFailures))
    val flow = Flow(program.defs)
    val callables = program.metadata.collect {
      case p.MetaEntry(key, _) if key.startsWith(p.Conventions.LinkCallableMeta) =>
        key.stripPrefix(p.Conventions.LinkCallableMeta)
    }.toSet
    val candidates = (program.entry.toList ::: program.functions).filter(isHost)
    val asserting  = candidates.filter(f => f.body.exists(mayAssert) || flow.raised(f.body).nonEmpty).map(_.name).toSet
    val callees = candidates.map { f =>
      f.name -> f.collectWhere[p.Expr] { case p.Expr.Invoke(p.Type.FnRef(callee), _, _, _, _) => callee }.toSet
    }.toMap
    val entryName = program.entry.map(_.name)
    val boundaries = candidates.collect {
      case f
          if f.visibility == p.Function.Visibility.Exported || callables(f.name.fqcn) || entryName.contains(f.name) =>
        f.name
    }.toSet
    @annotation.tailrec
    def close(raising: Set[p.Sym]): Set[p.Sym] = {
      val next = callees.collect {
        case (f, called) if !boundaries(f) && (asserting(f) || called.exists(raising)) => f
      }.toSet
      if (next == raising) raising else close(next)
    }
    val raising  = close(Set.empty)
    val lowered  = callees.collect { case (f, called) if asserting(f) || called.exists(raising) => f }.toSet
    val hostFlow = Flow(program.defs, raising)
    if (lowered.isEmpty) program -> false
    else {
      def lower(f: p.Function): p.Function =
        if (!lowered(f.name)) discardRaised(f, raising)
        else
          lowerFunction(
            f.copy(body = passFlag(f.body, raising, assertedPtr)),
            hostFlow,
            Exit.Report(raising(f.name)),
            log
          )
      program.copy(entry = program.entry.map(lower(_)), functions = program.functions.map(lower(_))) ->
        program.entry.exists(f => lowered(f.name))
    }
  }

  override def apply(program: p.Program, log: Log): p.Program = {
    val guarded                  = guardAllocations(program)
    val flow                     = Flow(guarded.defs)
    val (host, hostEntryLowered) = lowerHostExits(guarded, log)
    val functions = host.functions.map { function =>
      val hasStructuredExit = function
        .collectFirst_[p.Stmt] { case s @ (_: p.Stmt.Raise | _: p.Stmt.Try) => s }
        .isDefined
      if (hasStructuredExit && !function.body.exists(flow.escapes)) lowerFunction(function, flow, Exit.Buffer, log)
      else function
    }
    val lowered = host.copy(functions = functions)
    if (hostEntryLowered) lowered else lowerEntry(lowered, log)
  }

  private[pass] def lowerHandledFunction(f: p.Function, defs: List[p.StructDef], log: Log): p.Function = {
    val lowered = lowerEntry(p.Program(Some(f), Nil, defs), log).entry.getOrElse(
      throw IllegalStateException(s"RecursionLower: missing lowered function ${f.name.repr}")
    )
    if (lowered.args != f.args)
      throw IllegalStateException(s"RecursionLower: an exception escapes recursive function ${f.name.repr}")
    lowered
  }

}
