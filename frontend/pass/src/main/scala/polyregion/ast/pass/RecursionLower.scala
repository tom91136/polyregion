package polyregion.ast.pass

import scala.annotation.tailrec
import scala.collection.mutable

import polyregion.ast.{Log, PolyAST as p, *}
import polyregion.ast.Traversal.*

// XXX keep this header when editing the pass: update it, do not remove it
// lowers self- and mutually-recursive offload functions to an iterative explicit-stack driver so they run on
// backends with no call stack (SPIR-V/OpenCL/Metal); must run before FnInline, which would otherwise try to
// flatten a self-Invoke that never converges. `f` keeps its signature - its body becomes a
// `while(sp>0 && sp<=maxDepth)` loop over a private fixed-depth `Frame[maxDepth + 1]` stack (the extra slot is an
// undispatched overflow sentinel). the body is already in ANF (each call is its own `Var(t, Invoke)`), so it splits
// into pc-numbered blocks at every recursive call; a var live across a block boundary (and every param) is promoted
// to a frame field, the rest stay loop-locals. each block ends in a branch (set pc), a recursive call (set resume
// pc, push a callee frame) or a return (write the return register, pop). a purely tail-recursive `f` skips the frame
// stack for a plain loop over mutable param locals; a mutually-recursive cluster is a strongly-connected component
// (SCC) of the call graph
// examples:
//   fib(n) = fib(n-1) + fib(n-2)  ->  Frame{pc,n,t0}; push(0,n); while(sp>0){ dispatch }; ret  // explicit stack
//   fact(n,a) = fact(n-1, a*n)    ->  while(more){ n,a := n-1, a*n }; ret a                     // tail, no frame
//   f called inside a for/while   ->  the loop is lowered into pc-blocks (header CondBr, body loops back)
//   is_even(n) / is_odd(n)        ->  merged into one tag-dispatched __scc(tag, ..); members -> thin wrappers
// edge cases:
//   stack would exceed maxDepth       ->  guard raises assert(RecursionLimit)
//   mutual recursion (call-graph SCC) ->  merged into __scc, then lowered as one self-recursive driver
//   mutual w/ mixed returns or sigs   ->  rejected: members must share one return type and parameter signature
//   overloads sharing a name          ->  told apart by signature, so a call between them is not recursion
//   self-call with captures           ->  captures never change across it, so only the arguments are replaced
//   mutual with captures              ->  rejected: a merged frame cannot carry per-member captures
//   try/catch in a recursive function ->  lowered by StructuredExit first; an exception that escapes is an error
case class RecursionLower(maxDepth: Int = 1024) extends ProgramPass derives PassArgCodec {

  private val i32                                                     = p.Type.IntS32
  private val bool                                                    = p.Type.Bool1
  private def fresh(prefix: String)(using supply: NameSupply): String = supply.numbered(prefix)

  private def i32c(v: Int): p.Term                = p.Term.IntS32Const(v)
  private def alias(t: p.Term): p.Expr            = p.Expr.Alias(t)
  private def add1(n: p.Named): p.Expr            = p.Expr.IntrOp(p.Intr.Add(sel(n), i32c(1), i32))
  private def sub1(n: p.Named): p.Expr            = p.Expr.IntrOp(p.Intr.Sub(sel(n), i32c(1), i32))
  private def assignVar(n: p.Named, e: p.Expr)    = p.Stmt.Var(n, Some(e), isMutable = true)
  private def setVar(n: p.Named, e: p.Expr)       = p.Stmt.Mut(sel(n), e)
  private def setSel(s: p.Term.Select, e: p.Expr) = p.Stmt.Mut(s, e)

  private enum Terminator {
    case Goto(target: Int)
    case CondBr(cond: p.Term, t: Int, f: Int)
    case Call(args: List[p.Term], resume: Int)
    case Ret(value: p.Expr)
    case Pop
  }
  private case class Block(stmts: List[p.Stmt], end: Terminator)

  override def apply(program: p.Program, log: Log): p.Program = {
    given NameSupply = NameSupply.seeded(program)
    val functions    = program.functions.map(f => f.signature -> f).toMap
    val overloads    = functions.toList.groupMap((key, _) => key.name)(_._2)
    def callee(ivk: p.Expr.Invoke): Option[p.Signature] = overloads.getOrElse(ivk.calleeName, Nil) match {
      case f :: Nil => Some(f.signature)
      case several  => Overloads.matching(ivk, several).headOption.map(_.signature)
    }
    val edges = functions.view
      .mapValues(_.body.collectWhere[p.Expr] { case i: p.Expr.Invoke => callee(i) }.flatten.distinct)
      .toMap
    // a recursive cluster is an SCC of size > 1 (mutual) or a singleton with a self-edge (direct self-call)
    val recComps = stronglyConnected(program.functions.map(_.signature), edges)
      .filter(c => c.sizeIs > 1 || edges.getOrElse(c.head, Nil).contains(c.head))
    if (recComps.isEmpty) program
    else {
      val lowered = functions ++ recComps.flatten.distinct.flatMap { key =>
        val f = functions(key)
        Option.when(f.collectFirst_[p.Stmt] { case p.Stmt.Try(_, _, _) => () }.isDefined)(
          key -> StructuredExit.lowerHandledFunction(f, program.defs, log)
        )
      }
      case class LoweredComponent(
          replacements: List[(p.Signature, p.Function)],
          merged: List[p.Function],
          frames: List[p.StructDef]
      )
      val components = recComps.map { comp =>
        if (comp.sizeIs == 1) {
          val (g, frame) = transform(lowered(comp.head), callee(_).contains(comp.head))
          LoweredComponent(List(comp.head -> g), Nil, frame.toList)
        } else {
          // mutual recursion: merge the cluster into one tag-dispatched self-recursive driver, then reuse the
          // single-function transform (TCO when the merge is tail, generic stack otherwise); members become
          // thin wrappers that seed the driver with their tag and arguments
          val members = comp.map(lowered)
          if (members.map(_.rtn).distinct.sizeIs != 1)
            sys.error(
              s"RecursionLower: mutual recursion with mixed return types (${comp.map(_.name.repr).mkString(", ")})"
            )
          if (members.map(_.args.map(_.named.tpe)).distinct.sizeIs != 1)
            sys.error(
              s"RecursionLower: mutual recursion with differing parameter signatures (${comp.map(_.name.repr).mkString(", ")})"
            )
          if (members.exists(m => m.receiver.nonEmpty || m.moduleCaptures.nonEmpty || m.termCaptures.nonEmpty))
            sys.error(s"RecursionLower: mutual recursion with captures (${comp.map(_.name.repr).mkString(", ")})")
          val (merged, wrappers) = buildMerged(members, callee(_))
          val (mergedT, frame)   = transform(merged, _.calleeName == merged.name)
          LoweredComponent(wrappers.map(w => w.signature -> w), List(mergedT), frame.toList)
        }
      }
      val replace = components.flatMap(_.replacements).toMap
      val extra   = components.flatMap(_.merged)
      val frames  = components.flatMap(_.frames)
      log.info(s"lowered ${recComps.size} recursive component(s)")
      program.copy(
        functions = program.functions.map(f => replace.getOrElse(f.signature, f)) ++ extra,
        defs = program.defs ++ frames
      )
    }
  }

  // Tarjan's SCCs of the call graph
  @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
  private def stronglyConnected(
      nodes: List[p.Signature],
      edges: Map[p.Signature, List[p.Signature]]
  ): List[List[p.Signature]] = {
    var counter = 0
    val index   = mutable.Map.empty[p.Signature, Int]
    val low     = mutable.Map.empty[p.Signature, Int]
    val onStack = mutable.Set.empty[p.Signature]
    val stack   = mutable.Stack.empty[p.Signature]
    val out     = mutable.ListBuffer.empty[List[p.Signature]]
    def connect(v: p.Signature): Unit = {
      index(v) = counter; low(v) = counter; counter += 1
      stack.push(v); onStack += v
      edges.getOrElse(v, Nil).foreach { w =>
        if (!index.contains(w)) { connect(w); low(v) = math.min(low(v), low(w)) }
        else if (onStack(w)) low(v) = math.min(low(v), index(w))
      }
      if (low(v) == index(v)) {
        val comp = mutable.ListBuffer.empty[p.Signature]
        var w    = stack.pop(); onStack -= w; comp += w
        while (w != v) { w = stack.pop(); onStack -= w; comp += w }
        out += comp.toList
      }
    }
    nodes.foreach(v => if (!index.contains(v)) connect(v))
    out.toList
  }

  // merge a mutually-recursive cluster into one self-recursive `__scc(tag, <all members' params>)` whose body
  // dispatches on tag to each member (params/locals alpha-renamed per member), with every intra-cluster call
  // rewritten to `__scc(callee-tag, args-in-callee-slot)`. each member becomes `m(args) = __scc(m-tag, args)`.
  private def buildMerged(members: List[p.Function], callee: p.Expr.Invoke => Option[p.Signature])(using
      NameSupply
  ): (p.Function, List[p.Function]) = {
    val sccName = p.Sym(List(fresh("_scc")))
    val idxOf   = members.zipWithIndex.map((m, i) => m.signature -> i).toMap
    val rtn     = members.head.rtn
    val tagN    = p.Named(fresh("_scc_tag"), i32)
    // members share one parameter signature (enforced in apply), so one shared param slot per position; the
    // tag selects which member's body runs. sharing keeps the driver small (tag + the common params)
    val sharedParams              = members.head.args.zipWithIndex.map((a, j) => p.Named(s"_scc_p$j", a.named.tpe))
    val mergedParams: List[p.Arg] = p.Arg(tagN) :: sharedParams.map(p.Arg(_))

    def mergedArgs(j: Int, callArgs: List[p.Term]): List[p.Term] = i32c(j) :: callArgs

    def memberBody(m: p.Function, i: Int): List[p.Stmt] = {
      val paramRename             = m.args.map(_.named.symbol).zip(sharedParams).toMap
      val prefix                  = s"_m${i}_"
      def rn(n: p.Named): p.Named = paramRename.getOrElse(n.symbol, p.Named(prefix + n.symbol, n.tpe))
      m.body
        .modifyAll[p.Term] { case p.Term.Select(r, s, t) => p.Term.Select(rn(r), s, t); case x => x }
        .modifyAll[p.Stmt] {
          case p.Stmt.Var(n, e, mut)               => p.Stmt.Var(rn(n), e, mut)
          case p.Stmt.ForRange(ind, lb, ub, st, b) => p.Stmt.ForRange(rn(ind), lb, ub, st, b)
          case x                                   => x
        }
        .modifyAll[p.Expr] {
          case ivk: p.Expr.Invoke =>
            callee(ivk)
              .flatMap(idxOf.get(_))
              .fold(ivk)(j => p.Expr.Invoke(p.Type.FnRef(sccName), Nil, None, mergedArgs(j, ivk.args), rtn))
          case x => x
        }
    }

    val lastIndex = members.size - 1
    val body = members.zipWithIndex.foldRight(List.empty[p.Stmt]) { case ((m, i), elseBr) =>
      if (i == lastIndex) memberBody(m, i)
      else {
        val isName = p.Named(fresh("_scc_is"), bool)
        List(
          assignVar(isName, p.Expr.IntrOp(p.Intr.LogicEq(sel(tagN), i32c(i)))),
          p.Stmt.Cond(sel(isName), memberBody(m, i), elseBr)
        )
      }
    }
    val merged = p.Function(
      p.FunctionDecl(sccName, Nil, None, mergedParams, Nil, Nil, rtn, p.Function.Affinity.Offload),
      body,
      p.Function.Visibility.Internal,
      p.Function.FpMode.Relaxed,
      convention = p.CallConvention.RegularCall
    )
    // bind every merged argument to a mutable temp before the call: if the driver is tail-recursive it
    // reassigns its params, and FnInline substitutes a param with the literal call argument - a constant
    // (tag, unused slots) would then become the target of a Mut. a temp is an lvalue, so the Mut is valid
    val wrappers = members.zipWithIndex.map { (m, i) =>
      val args  = mergedArgs(i, m.args.map(a => sel(a.named)))
      val temps = args.map(a => p.Named(fresh("_scc_w"), a.tpe))
      val binds = temps.zip(args).map((t, a) => p.Stmt.Var(t, Some(alias(a)), isMutable = true))
      m.copy(body = binds :+ p.Stmt.Return(p.Expr.Invoke(p.Type.FnRef(sccName), Nil, None, temps.map(sel(_)), rtn)))
    }
    (merged, wrappers)
  }

  private def containsSelfCall(stmts: List[p.Stmt], isSelf: p.Expr.Invoke => Boolean): Boolean =
    stmts.collectWhere[p.Expr] { case ivk: p.Expr.Invoke if isSelf(ivk) => () }.nonEmpty

  // a function is tail-recursive when every self-call is a direct `return f(...)` and no return sits inside
  // a loop (the simple loop rewrite escapes only via the maintained while-condition, not from a nested loop)
  private def isTailRecursive(f: p.Function, isSelf: p.Expr.Invoke => Boolean): Boolean = {
    val allSelf  = f.body.collectWhere[p.Expr] { case i: p.Expr.Invoke if isSelf(i) => i }
    val tailSelf = f.body.collectWhere[p.Stmt] { case p.Stmt.Return(i: p.Expr.Invoke) if isSelf(i) => i }
    allSelf.nonEmpty && allSelf.sizeIs == tailSelf.size && !returnInLoop(f.body)
  }

  private def returnInLoop(stmts: List[p.Stmt]): Boolean = stmts.exists {
    case p.Stmt.While(_, b)        => hasReturn(b)
    case p.Stmt.ForRange(body = b) => hasReturn(b)
    case p.Stmt.Cond(_, t, e)      => returnInLoop(t) || returnInLoop(e)
    case p.Stmt.Annotated(i, _, _) => returnInLoop(List(i))
    case _                         => false
  }
  private def hasReturn(stmts: List[p.Stmt]): Boolean = stmts.exists(ReturnUnwind.containsReturn(_))

  private def ownArgs(f: p.Function, ivk: p.Expr.Invoke): List[p.Term] =
    ivk.args.drop(f.moduleCaptures.size + f.termCaptures.size)

  private def transform(f: p.Function, isSelf: p.Expr.Invoke => Boolean)(using
      NameSupply
  ): (p.Function, Option[p.StructDef]) =
    if (isTailRecursive(f, isSelf)) (transformTail(f, isSelf), None)
    else { val (g, frame) = transformGeneric(f, isSelf); (g, Some(frame)) }

  // tail-recursive -> a plain loop: the params are copied into mutable locals once at the top (so the
  // incoming params are read exactly once, like the generic path - FnInline then substitutes those single
  // reads even when the caller is a synthesised wrapper passing constants); the loop mutates the locals.
  // every `return f(args)` snapshots its args and reassigns the locals; every other return stops the loop
  // with the result. no frame stack, no #pc dispatch - a test confirms TCO by the absence of a frame struct
  private def transformTail(f: p.Function, isSelf: p.Expr.Invoke => Boolean)(using NameSupply): p.Function = {
    val params  = f.args.map(_.named)
    val locals  = params.map(pp => p.Named(fresh("#tco_p"), pp.tpe))
    val toLocal = params.map(_.symbol).zip(locals).toMap
    val resultN = p.Named(fresh("#tco_result"), f.rtn)
    val contN   = p.Named(fresh("#tco_continue"), bool)

    val body = f.body.map(_.modifyAll[p.Term](StmtBinders.rerooted(toLocal)(_)))

    def repl(s: p.Stmt): List[p.Stmt] = s match {
      case p.Stmt.Return(i: p.Expr.Invoke) if isSelf(i) =>
        val next = ownArgs(f, i)
        require(next.sizeIs == locals.size, s"RecursionLower: tail arity mismatch in ${f.name.repr}")
        val temps = next.map(a => p.Named(fresh("#tco_arg"), a.tpe))
        temps.zip(next).map((t, a) => p.Stmt.Var(t, Some(alias(a)))) ++
          locals.zip(temps).map((l, t) => p.Stmt.Mut(sel(l), alias(sel(t))))
      case p.Stmt.Return(e) =>
        List(setVar(resultN, e), setVar(contN, alias(p.Term.Bool1Const(false))))
      case p.Stmt.Cond(c, t, e)       => List(p.Stmt.Cond(c, t.flatMap(repl(_)), e.flatMap(repl(_))))
      case p.Stmt.Annotated(i, p0, c) => repl(i).map(p.Stmt.Annotated(_, p0, c))
      case other                      => List(other)
    }

    val newBody =
      locals.zip(params).map((l, pp) => assignVar(l, alias(sel(pp)))) ++
        List(
          assignVar(resultN, defaultExpr(f.rtn)),
          assignVar(contN, alias(p.Term.Bool1Const(true))),
          p.Stmt.While(sel(contN), body.flatMap(repl(_))),
          p.Stmt.Return(alias(sel(resultN)))
        )
    f.copy(body = newBody)
  }

  private def transformGeneric(f: p.Function, isSelf: p.Expr.Invoke => Boolean)(using
      NameSupply
  ): (p.Function, p.StructDef) = {
    val retName                       = p.Named(fresh("#rec_ret"), f.rtn)
    val blocks                        = mutable.ArrayBuffer.empty[(Int, Block)]
    val blockIds                      = Iterator.from(0)
    def freshId(): Int                = blockIds.next()
    def emit(id: Int, b: Block): Unit = blocks += (id -> b)

    // pop sentinel: a frame that fell off the end (void fall-through) just pops
    val popId = freshId()

    // lower a statement list, continuing to `next` on fall-through; returns the entry block id
    def lower(stmts: List[p.Stmt], next: Int): Int = {
      val entry = freshId()
      @tailrec
      def go(rem: List[p.Stmt], acc: List[p.Stmt], curId: Int): Unit = rem match {
        case Nil                                   => emit(curId, Block(acc.reverse, Terminator.Goto(next)))
        case p.Stmt.Annotated(inner, _, _) :: rest => go(inner :: rest, acc, curId)
        case p.Stmt.Var(t, Some(ivk: p.Expr.Invoke), _) :: rest if isSelf(ivk) =>
          val resume = lower(p.Stmt.Var(t, Some(alias(sel(retName))), isMutable = true) :: rest, next)
          emit(curId, Block(acc.reverse, Terminator.Call(ownArgs(f, ivk), resume)))
        case p.Stmt.Mut(x, ivk: p.Expr.Invoke) :: rest if isSelf(ivk) =>
          val resume = lower(p.Stmt.Mut(x, alias(sel(retName))) :: rest, next)
          emit(curId, Block(acc.reverse, Terminator.Call(ownArgs(f, ivk), resume)))
        case p.Stmt.Return(ivk: p.Expr.Invoke) :: _ if isSelf(ivk) =>
          val t = p.Named(fresh("#rec_tail"), f.rtn)
          go(p.Stmt.Var(t, Some(ivk)) :: p.Stmt.Return(alias(sel(t))) :: Nil, acc, curId)
        case p.Stmt.Return(e) :: _ => emit(curId, Block(acc.reverse, Terminator.Ret(e)))
        case p.Stmt.Cond(c, tBr, fBr) :: rest =>
          val contId = if (rest.isEmpty) next else lower(rest, next)
          val tId    = lower(tBr, contId)
          val fId    = lower(fBr, contId)
          emit(curId, Block(acc.reverse, Terminator.CondBr(c, tId, fId)))
        // a loop with a recursive call inside: lower it into a header block (eval cond, branch to body or
        // exit) with the body looping back; the loop state crosses blocks so it is promoted to frame fields
        case p.Stmt.While(cond, body) :: rest if containsSelfCall(body, isSelf) =>
          val contId    = if (rest.isEmpty) next else lower(rest, next)
          val header    = freshId()
          val bodyEntry = lower(body, header)
          emit(header, Block(Nil, Terminator.CondBr(cond, bodyEntry, contId)))
          emit(curId, Block(acc.reverse, Terminator.Goto(header)))
        case p.Stmt.ForRange(ind, lb, ub, step, body) :: rest if containsSelfCall(body, isSelf) =>
          // desugar to a while: capture ub/step once, maintain the bound condition, increment after the body
          val ubV  = p.Named(fresh("#rec_ub"), ub.tpe)
          val stV  = p.Named(fresh("#rec_st"), step.tpe)
          val cmp  = p.Named(fresh("#rec_for"), bool)
          val cmpE = p.Expr.IntrOp(p.Intr.LogicLt(sel(ind), sel(ubV)))
          val desugared = List(
            p.Stmt.Var(ubV, Some(alias(ub))),
            p.Stmt.Var(stV, Some(alias(step))),
            p.Stmt.Var(ind, Some(alias(lb)), isMutable = true),
            assignVar(cmp, cmpE),
            p.Stmt.While(
              sel(cmp),
              body ++ List(
                p.Stmt.Mut(sel(ind), p.Expr.IntrOp(p.Intr.Add(sel(ind), sel(stV), ind.tpe))),
                setVar(cmp, cmpE)
              )
            )
          )
          go(desugared ::: rest, acc, curId)
        case s :: rest => go(rest, s :: acc, curId)
      }
      go(stmts, Nil, entry)
      entry
    }

    val bodyEntry = lower(f.body, popId)
    emit(popId, Block(Nil, Terminator.Pop))

    val ids = blocks.map(_._1).toList

    // promotion: a var touching more than one block (or any parameter) must live in the frame
    def selects[A](a: A)(using Traversal[A, p.Term]): List[String] =
      a.collectWhere[p.Term] { case s: p.Term.Select => s.root.symbol }
    def touchedSymbols(b: Block): List[String] =
      b.stmts.flatMap {
        case p.Stmt.Var(n, e, _) => n.symbol :: e.toList.flatMap(selects(_))
        case other               => selects(other)
      } ++ (b.end match {
        case Terminator.CondBr(c, _, _) => selects(c)
        case Terminator.Call(args, _)   => args.flatMap(selects(_))
        case Terminator.Ret(e)          => selects(e)
        case _                          => Nil
      })
    val blocksTouched = blocks
      .flatMap((id, b) => touchedSymbols(b).distinct.map(_ -> id))
      .groupMap(_._1)(_._2)

    val params    = f.args.map(_.named)
    val paramSyms = params.map(_.symbol).toSet
    // gather every declared/used Named so promoted ones carry their type
    val declared = blocks.flatMap(_._2.stmts.collect { case p.Stmt.Var(n, _, _) => n.symbol -> n }).toMap
    val namedOf  = declared ++ params.map(n => n.symbol -> n).toMap
    // params always live in the frame; everything else only if it crosses a block boundary
    val promotedSym = paramSyms ++ blocksTouched.collect { case (s, touchedIn) if touchedIn.sizeIs > 1 => s }
    // a frame field per promoted name; deriving pset from the resolved members keeps the rewrite and the
    // struct layout in lockstep and excludes synthetic driver vars (ret/sp/ci) that never resolve to a field
    val promoted = promotedSym.toList.flatMap(namedOf.get(_))
    val pset     = promoted.map(_.symbol).toSet

    val frameSym = p.Sym(List(fresh(s"#RecFrame_${f.name.fqn.mkString("_")}_")))
    val pcName   = "#pc"
    val members  = p.Named(pcName, i32) :: promoted.sortBy(_.symbol)
    val frameDef = p.StructDef(frameSym, Nil, members, Nil)
    val frameTpe = p.Type.Struct(frameSym, Nil)
    // Reserve one sentinel frame: a recursive push may advance past maxDepth,
    // then the driver stops before dispatching that frame and reports the
    // overflow from one top-level exit instead of from inside every pc case.
    val stackTpe = p.Type.Arr(frameTpe, maxDepth + 1, p.Type.Space.Private)

    val stackName = p.Named(fresh("#rec_stack"), stackTpe)
    val spName    = p.Named(fresh("#rec_sp"), i32)
    val ciName    = p.Named(fresh("#rec_ci"), i32)
    val pcLocal   = p.Named(fresh("#rec_pc"), i32)

    def frameField(idx: p.Named, name: String, tpe: p.Type): p.Term.Select =
      p.Term.Select(stackName, List(p.PathStep.IndexDyn(sel(idx)), p.PathStep.Field(name)), tpe)
    def curField(name: String, tpe: p.Type): p.Term.Select = frameField(ciName, name, tpe)
    def newField(name: String, tpe: p.Type): p.Term.Select = frameField(spName, name, tpe)

    // rewrite reads of promoted vars to the current frame slot
    def termRw(t: p.Term): p.Term = t match {
      case p.Term.Select(root, steps, tpe) if pset.contains(root.symbol) =>
        p.Term.Select(stackName, p.PathStep.IndexDyn(sel(ciName)) :: p.PathStep.Field(root.symbol) :: steps, tpe)
      case other => other
    }
    def exprRw(e: p.Expr): p.Expr = e.modifyAll[p.Term](termRw(_))
    def rewriteStmts(stmts: List[p.Stmt]): List[p.Stmt] =
      stmts
        .map {
          case p.Stmt.Var(n, Some(e), _) if pset.contains(n.symbol) => setSel(curField(n.symbol, n.tpe), e)
          case s                                                    => s
        }
        .map(_.modifyAll[p.Term](termRw(_)))

    def overflowGuard: List[p.Stmt] = {
      val g = p.Named(fresh("#rec_ovf"), bool)
      // StructuredExit lowers this `'assert` to the flag + error-buffer drain; the RecursionLimit code lets the
      // host tell a stack overflow apart from a user assert. This runs after the driver loop has stopped, so the
      // exit does not cross any of the dispatch cases.
      val trap = p.Stmt.Var(
        p.Named(fresh("#rec_trap"), p.Type.Unit0),
        Some(
          p.Expr.SpecOp(
            p.Spec.Assert(
              p.Term.IntU32Const(p.Enums.AssertCode.RecursionLimit.value),
              p.Term.StringConst(s"recursion depth exceeded $maxDepth")
            )
          )
        )
      )
      List(
        assignVar(g, p.Expr.IntrOp(p.Intr.LogicGt(sel(spName), i32c(maxDepth)))),
        p.Stmt.Cond(sel(g), List(trap), Nil)
      )
    }

    def pushFrame(args: List[p.Term]): List[p.Stmt] = {
      require(args.size == params.size, s"RecursionLower: arity mismatch in ${f.name.repr}")
      (setSel(newField(pcName, i32), alias(i32c(bodyEntry))) ::
        params.zip(args).map { case (pp, a) => setSel(newField(pp.symbol, pp.tpe), alias(termRw(a))) }) :+
        setVar(spName, add1(spName))
    }

    // initial push seeds the entry pc and copies the real incoming parameters into the first frame
    def pushFrameInitial(entryPc: Int): List[p.Stmt] =
      (setSel(newField(pcName, i32), alias(i32c(entryPc))) ::
        params.map(pp => setSel(newField(pp.symbol, pp.tpe), alias(sel(pp))))) :+
        setVar(spName, add1(spName))

    def setPc(idx: p.Named, target: Int): p.Stmt = setSel(frameField(idx, pcName, i32), alias(i32c(target)))

    def terminatorStmts(t: Terminator): List[p.Stmt] = t match {
      case Terminator.Goto(target)    => List(setPc(ciName, target))
      case Terminator.CondBr(c, a, b) =>
        // pc = b + int(c) * (a - b): keeping the state transition branchless avoids a conditional whose two
        // branches both leave the current dispatch case, a shape LLVM's SPIR-V structurizer cannot represent.
        val bit    = p.Named(fresh("#rec_cond"), i32)
        val offset = p.Named(fresh("#rec_offset"), i32)
        List(
          assignVar(bit, p.Expr.Cast(termRw(c), i32)),
          assignVar(offset, p.Expr.IntrOp(p.Intr.Mul(sel(bit), i32c(a - b), i32))),
          setSel(curField(pcName, i32), p.Expr.IntrOp(p.Intr.Add(i32c(b), sel(offset), i32)))
        )
      case Terminator.Call(args, resume) =>
        setPc(ciName, resume) :: pushFrame(args)
      case Terminator.Ret(value) => List(setVar(retName, exprRw(value)), setVar(spName, sub1(spName)))
      case Terminator.Pop        => List(setVar(spName, sub1(spName)))
    }

    // pcLocal is an immutable snapshot for this iteration, so independent guards are equivalent to an else-if
    // chain. Keeping every case as a sibling gives each one a local structured merge on SPIR-V instead of a
    // deeply nested construct whose exits all cross the enclosing cases.
    val byId = blocks.toMap
    val dispatch = ids.sorted.flatMap { id =>
      val b      = byId(id)
      val body   = rewriteStmts(b.stmts) ++ terminatorStmts(b.end)
      val isName = p.Named(fresh("#rec_is"), bool)
      List(
        assignVar(isName, p.Expr.IntrOp(p.Intr.LogicEq(sel(pcLocal), i32c(id)))),
        p.Stmt.Cond(sel(isName), body, Nil)
      )
    }

    // a maintained loop-condition var (recomputed at the end of each iteration) keeps the driver a plain
    // `while(cond)` instead of `while(true){ if(empty) break }`; a structured Break inside a Cond branch
    // double-terminates the block in the LLVM backend
    val moreName = p.Named(fresh("#rec_more"), bool)
    def updateMore(initial: Boolean): List[p.Stmt] = {
      val nonEmpty    = p.Named(fresh("#rec_nonempty"), bool)
      val withinLimit = p.Named(fresh("#rec_within"), bool)
      val value       = p.Expr.IntrOp(p.Intr.LogicAnd(sel(nonEmpty), sel(withinLimit)))
      List(
        assignVar(nonEmpty, p.Expr.IntrOp(p.Intr.LogicGt(sel(spName), i32c(0)))),
        assignVar(withinLimit, p.Expr.IntrOp(p.Intr.LogicLte(sel(spName), i32c(maxDepth)))),
        if (initial) assignVar(moreName, value) else setVar(moreName, value)
      )
    }
    val loopBody = List(
      assignVar(ciName, sub1(spName)),
      assignVar(pcLocal, alias(curField(pcName, i32)))
    ) ++ dispatch ++ updateMore(initial = false)

    val newBody =
      List(
        p.Stmt.Var(stackName, None, isMutable = true),
        assignVar(spName, alias(i32c(0))),
        assignVar(retName, defaultExpr(f.rtn))
      ) ++
        pushFrameInitial(bodyEntry) ++
        updateMore(initial = true) ++
        List(p.Stmt.While(sel(moreName), loopBody)) ++
        overflowGuard ++
        List(p.Stmt.Return(alias(sel(retName))))

    (f.copy(body = newBody), frameDef)
  }
}
