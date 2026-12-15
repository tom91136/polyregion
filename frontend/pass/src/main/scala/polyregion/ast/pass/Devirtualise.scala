package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *}
import polyregion.ast.Traversal.*

import scala.annotation.tailrec
import scala.collection.mutable

// XXX keep this header when editing the pass: update it, do not remove it
// turns a call on an abstract receiver into a compare chain over the `#tag` of each known implementation.
// `decorate` adds the tag to the StructDefs beforehand and pads an owner to hold its widest candidate
// examples:
//   y = s.area()  (Sq tag 1, Ci tag 2)  ->  t = s.#tag; if (t == 1) y = Sq.area((Sq)s)
//                                           else if (t == 2) y = Ci.area((Ci)s) else assert("no implementation")
//   var q: Sq                           ->  var q: Sq; q.#tag = 1            // objects made in the kernel carry a tag
//   ret s.area()                        ->  var r; <chain assigning r>; ret r
//   b = #is.Sq(s)  (Sq tag 1, Ci tag 2) ->  t = s.#tag; b = t == 1   // a type test is the same compare without a call
// edge cases:
//   tags start at 1                     ->  a zeroed receiver matches no class and raises
//   by-value receiver below a candidate ->  an error, the cast would drop the state that does not fit
//   inherited implementation            ->  cast to the candidate, then to the struct declaring it; no cast when that
//                                           struct is the receiver's own, a by-value detour would read past it
//   implementation writes its receiver  ->  the cast copy is stored back through a view of the receiver, so the write
//                                           reaches it: c = (Ci)s; Ci.grow(c); ((Ci*)&s)[0] = c
//   ... and Ci may hold a heap pointer  ->  stored back through a heap slot, which escape analysis follows:
//                                           h = alloc S[1]; h[0] = s; ((Ci*)h)[0] = c; s = h[0]
//   generic candidate                   ->  its type arguments come from the receiver's, through the Instance for the
//                                           receiver struct: s: Step[A], C[X] extends Step[X]  ->  (C[A])s; C.next<A>
//                                           a tag names the class only, so the frontend refuses what the receiver
//                                           does not fix; oversizedCasts rechecks sizes once type variables are bound
//   receiver read out of a cell slot    ->  bound to a pointer var first, see CellCanonicalise
//   callee outside the table            ->  the call stays
object Devirtualise {

  // the type arguments of a generic candidate and of the struct declaring its implementation, written over the type
  // variables of one receiver struct; `own` counts the trailing type arguments of the call that are not the receiver's
  case class Instance(vars: List[String], cls: List[p.Type], impl: List[p.Type], own: Int)

  case class DispatchTarget(
      cls: p.Sym,
      impl: p.Sym,
      args: Option[List[Int]] = None,
      implReceiver: Option[p.Sym] = None,
      instances: Map[p.Sym, Instance] = Map.empty
  )

  case class Candidate(
      receiver: p.Type.Struct,
      impl: p.Sym,
      tag: Int,
      args: Option[List[Int]] = None,
      implReceiver: Option[p.Type.Struct] = None,
      instances: Map[p.Sym, Instance] = Map.empty
  )

  case class TypeTest(classes: Map[p.Sym, Int], hits: List[Int])

  private val TypeTestRoot = "#is"

  def typeTest(cls: p.Sym): p.Sym = p.Sym(TypeTestRoot :: cls.fqn)

  def testedBy(callee: p.Sym): Option[p.Sym] = callee.fqn match {
    case TypeTestRoot :: cls => Some(p.Sym(cls))
    case _                   => None
  }

  def tagsOf(classes: Iterable[p.Sym]): Map[p.Sym, Int] =
    classes.toList.distinct.sortBy(_.fqcn).zipWithIndex.map((c, i) => c -> (i + 1)).toMap

  def candidatesOf(
      dispatch: Map[p.Sym, List[DispatchTarget]],
      tags: Map[p.Sym, Int]
  ): Map[p.Sym, List[Candidate]] =
    dispatch.map { (callee, targets) =>
      callee -> targets.map(t =>
        Candidate(
          p.Type.Struct(t.cls, Nil),
          t.impl,
          tags(t.cls),
          t.args,
          t.implReceiver.map(p.Type.Struct(_, Nil)),
          t.instances
        )
      )
    }

  private def word(n: Int): Int = (n + 7) / 8 * 8

  private class Sizes(defs: List[p.StructDef], candidates: Map[p.Sym, List[p.Sym]], tags: Map[p.Sym, Int]) {
    private val byName = defs.map(d => d.name -> d).toMap
    private val memo   = mutable.Map.empty[p.Sym, Int]

    def of(tpe: p.Type, path: Set[p.Sym] = Set.empty): Int = tpe match {
      case p.Type.Struct(name, _) =>
        memo.getOrElse(
          name, {
            if (path(name)) throw IllegalArgumentException(s"${name.repr} holds itself by value")
            val size = structSize(name, path + name)
            memo(name) = size
            size
          }
        )
      case p.Type.Arr(comp, n, _) => word(of(comp, path) * n)
      case p.Type.Ptr(_, _)       => 8
      case other                  => word(TypeOps.width(other).getOrElse(8))
    }

    def membersOf(name: p.Sym, path: Set[p.Sym] = Set.empty): Int =
      byName.get(name).fold(0)(_.members.map(m => of(m.tpe, path)).sum)

    def words(owner: p.Sym, path: Set[p.Sym] = Set.empty): Int =
      candidates(owner).filter(_ != owner).map(membersOf(_, path)).maxOption.getOrElse(0) / 8

    private def structSize(name: p.Sym, path: Set[p.Sym]): Int =
      (candidates.contains(name), tags.contains(name)) match {
        case (true, false) => 8 + 8 * words(name, path)
        case (true, true)  => 8 + math.max(word(membersOf(name, path)), 8 * words(name, path))
        case (false, true) => word(membersOf(name, path) + 8)
        case _             => word(membersOf(name, path))
      }
  }

  def decorate(
      defs: List[p.StructDef],
      candidates: Map[p.Sym, List[p.Sym]],
      tags: Map[p.Sym, Int]
  ): List[p.StructDef] = {
    val tag             = p.Named(p.Conventions.DispatchTag, p.Type.IntS32)
    val slack           = p.Named("#slack", p.Type.IntS32)
    val sizes           = Sizes(defs, candidates, tags)
    def pad(words: Int) = Option.when(words > 0)(p.Named("#pad", p.Type.Arr(p.Type.IntS64, words, p.Type.Space.Global)))
    defs.map {
      case d if d.members.contains(tag) => d
      case d if tags.contains(d.name) && candidates.contains(d.name) =>
        val spare = (sizes.words(d.name) * 8 - word(sizes.membersOf(d.name))) / 8
        d.copy(members = tag :: d.members ::: pad(spare).toList)
      case d if tags.contains(d.name)       => d.copy(members = tag :: d.members)
      case d if candidates.contains(d.name) => d.copy(members = tag :: slack :: pad(sizes.words(d.name)).toList)
      case d                                => d
    }
  }

  def sizeOf(defs: List[p.StructDef], tpe: p.Type): Int = Sizes(defs, Map.empty, Map.empty).of(tpe)

  def hostMembers(sdef: p.StructDef): List[p.Named] = sdef.members.filterNot(_.symbol.startsWith("#"))

  // escape analysis loses a pointer stored through a stack view but follows one stored into a heap slot, so a struct
  // that may hold a heap pointer is copied through a heap slot
  def holdsHeapPointer(members: List[p.Named]): Boolean = members.exists(_.tpe match {
    case p.Type.Ptr(_, p.Type.Space.Global) | p.Type.Var(_, _) => true
    case _                                                     => false
  })

  def noImplementation(callee: p.Sym): String =
    s"receiver has no implementation of ${callee.repr}: its class was not a known candidate"

  private def instantiated(
      c: Candidate,
      recv: p.Type,
      tpeArgs: List[p.Type]
  ): (p.Type.Struct, Option[p.Type.Struct], List[p.Type]) = {
    val held = recv match {
      case p.Type.Ptr(s: p.Type.Struct, _) => Some(s)
      case s: p.Type.Struct                => Some(s)
      case _                               => None
    }
    held.flatMap(s => c.instances.get(s.name).map(_ -> s.args)) match {
      case None => (c.receiver, c.implReceiver, tpeArgs)
      case Some((instance, args)) =>
        val env  = instance.vars.zip(args).toMap
        val cls  = c.receiver.copy(args = instance.cls.map(Binders.instantiate(_, env)))
        val impl = c.implReceiver.map(_.copy(args = instance.impl.map(Binders.instantiate(_, env))))
        (cls, impl, impl.getOrElse(cls).args ::: tpeArgs.takeRight(instance.own))
    }
  }

  // padding is sized before specialisation, where a type variable held by value counts as one word
  def oversizedCasts(program: p.Program): List[String] =
    (program.entry.toList ::: program.functions)
      .flatMap(_.collectWhere[p.Expr] {
        case p.Expr.Cast(from, to: p.Type.Struct)
            if from.tpe.isStruct && sizeOf(program.defs, to) > sizeOf(program.defs, from.tpe) =>
          s"${to.name.repr} is larger than the ${from.tpe.repr} it is cast from by value, so the copy would drop its state"
      })
      .distinct

  private def receiverSelect(ivk: p.Expr.Invoke): Option[p.Term.Select] = ivk.receiver.collect {
    case s: p.Term.Select =>
      s
  }
}

class Devirtualise(
    candidates: Map[p.Sym, List[Devirtualise.Candidate]],
    tests: Map[p.Sym, Devirtualise.TypeTest] = Map.empty
) extends ProgramPass {
  import Devirtualise.*

  override def apply(program: p.Program, log: Log): p.Program = {
    val canonical = CellCanonicalise.receivers(program)
    if (candidates.isEmpty && tests.isEmpty) canonical
    else {
      val writers = receiverWriters(canonical.functions)
      canonical.copy(
        entry = canonical.entry.map(rewrite(_, canonical.defs, writers)),
        functions = canonical.functions.map(rewrite(_, canonical.defs, writers))
      )
    }
  }

  private def receiverWriters(functions: List[p.Function]): Set[p.Sym] = {
    def onReceiver(f: p.Function)(t: p.Term): Boolean = (f.receiver, t) match {
      case (Some(r), p.Term.Select(root, _, _)) => root.symbol == r.named.symbol
      case _                                    => false
    }
    val direct = functions.filter { f =>
      f.collectWhere[p.Stmt] {
        case p.Stmt.Mut(lhs, _) if onReceiver(f)(lhs)       => ()
        case p.Stmt.Update(lhs, _, _) if onReceiver(f)(lhs) => ()
      }.nonEmpty
    }
    val callees = functions.map { f =>
      f.name -> f
        .collectWhere[p.Expr] {
          case ivk: p.Expr.Invoke if ivk.receiver.exists(onReceiver(f)) => ivk.calleeSym.toList
        }
        .flatten
    }
    def writes(found: Set[p.Sym])(callee: p.Sym) =
      found(callee) || candidates.get(callee).exists(_.exists(c => found(c.impl)))
    doUntilNotEq(direct.map(_.name).toSet)((_, found) =>
      found ++ callees.collect { case (name, cs) if cs.exists(writes(found)) => name }
    )._2
  }

  private val tagged: Map[p.Sym, Int] =
    candidates.values.flatten.map(c => c.receiver.name -> c.tag).toMap ++ tests.values.flatMap(_.classes)

  private object Tagged {
    def unapply(name: p.Named): Option[Int] = name.tpe match {
      case p.Type.Struct(cls, _) => tagged.get(cls)
      case _                     => None
    }
  }

  private def dispatchable(e: p.Expr): Option[(p.Expr.Invoke, p.Term.Select, List[Candidate])] = e match {
    case ivk: p.Expr.Invoke =>
      for {
        callee <- ivk.calleeSym
        cs     <- candidates.get(callee)
        recv   <- receiverSelect(ivk)
      } yield (ivk, recv, cs)
    case _ => None
  }

  private def tested(e: p.Expr): Option[(p.Term.Select, TypeTest)] = e match {
    case ivk: p.Expr.Invoke =>
      for {
        callee <- ivk.calleeSym
        test   <- tests.get(callee)
        recv   <- receiverSelect(ivk)
      } yield (recv, test)
    case _ => None
  }

  private def tagOf(recv: p.Term.Select, fresh: p.Type => p.Named): (p.Stmt, p.Term.Select) = {
    val through = recv.tpe match {
      case p.Type.Ptr(p.Type.Struct(_, _), _) => recv.steps :+ p.PathStep.Deref
      case _                                  => recv.steps
    }
    val tag = fresh(p.Type.IntS32)
    (
      p.Stmt.Var(
        tag,
        Some(p.Expr.Alias(p.Term.Select(recv.root, through :+ p.PathStep.Field(p.Conventions.DispatchTag), tag.tpe)))
      ),
      p.Term.Select(tag, Nil, tag.tpe)
    )
  }

  private def typeTest(
      name: p.Named,
      isMutable: Boolean,
      recv: p.Term.Select,
      test: TypeTest,
      fresh: p.Type => p.Named
  ) = {
    val (read, tag) = tagOf(recv, fresh)
    val hits = test.hits.map { t =>
      val hit = fresh(p.Type.Bool1)
      hit -> p.Stmt.Var(hit, Some(p.Expr.IntrOp(p.Intr.LogicEq(tag, p.Term.IntS32Const(t)))))
    }
    val (any, ors) = hits.map(_._1).foldLeft((Option.empty[p.Term], List.empty[p.Stmt])) {
      case ((None, acc), hit) => (Some(p.Term.Select(hit, Nil, hit.tpe)), acc)
      case ((Some(prev), acc), hit) =>
        val or = fresh(p.Type.Bool1)
        (
          Some(p.Term.Select(or, Nil, or.tpe)),
          acc :+ p.Stmt.Var(or, Some(p.Expr.IntrOp(p.Intr.LogicOr(prev, p.Term.Select(hit, Nil, hit.tpe)))))
        )
    }
    val result = p.Stmt.Var(name, Some(p.Expr.Alias(any.getOrElse(p.Term.Bool1Const(false)))), isMutable)
    (read :: hits.map(_._2)) ::: (ors :+ result)
  }

  private def rewrite(f: p.Function, defs: List[p.StructDef], writers: Set[p.Sym]): p.Function = {
    val fresh = StmtBinders.freshNamer(f, "_devirt_")
    val body = StmtBinders.mapStmts(f.body) {
      case v @ p.Stmt.Var(name @ Tagged(tag), None, _) =>
        val select: p.Term.Select =
          p.Term.Select(name, List(p.PathStep.Field(p.Conventions.DispatchTag)), p.Type.IntS32)
        List(v, p.Stmt.Mut(select, p.Expr.Alias(p.Term.IntS32Const(tag))))
      case p.Stmt.Var(name, Some(e), isMutable) if tested(e).isDefined =>
        val (recv, test) = tested(e).get
        typeTest(name, isMutable, recv, test, fresh)
      case p.Stmt.Var(name, Some(e), isMutable) if dispatchable(e).isDefined =>
        val (ivk, recv, cs) = dispatchable(e).get
        if (ivk.rtn == p.Type.Unit0)
          p.Stmt.Var(name, Some(p.Expr.Alias(p.Term.Unit0Const)), isMutable) ::
            dispatch(ivk, recv, cs, fresh, None, defs, writers)
        else {
          val result: p.Term.Select = p.Term.Select(name, Nil, name.tpe)
          p.Stmt.Var(name, None, isMutable = true) :: dispatch(ivk, recv, cs, fresh, Some(result), defs, writers)
        }
      case p.Stmt.Mut(target, e) if dispatchable(e).isDefined =>
        val (ivk, recv, cs) = dispatchable(e).get
        dispatch(ivk, recv, cs, fresh, Some(target), defs, writers)
      case p.Stmt.Return(e) if dispatchable(e).isDefined =>
        val (ivk, recv, cs) = dispatchable(e).get
        if (ivk.rtn == p.Type.Unit0)
          dispatch(ivk, recv, cs, fresh, None, defs, writers) :+ p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
        else {
          val result                = fresh(ivk.rtn)
          val select: p.Term.Select = p.Term.Select(result, Nil, result.tpe)
          p.Stmt.Var(result, None, isMutable = true) ::
            dispatch(ivk, recv, cs, fresh, Some(select), defs, writers) ::: List(p.Stmt.Return(p.Expr.Alias(select)))
        }
      case other => List(other)
    }
    val storedBack = f
      .collectWhere[p.Expr] {
        case e if dispatchable(e).exists((_, recv, cs) => recv.tpe.isStruct && cs.exists(c => writers(c.impl))) =>
          dispatchable(e).get._2.root
      }
      .toSet
    f.copy(body = StmtBinders.mapStmts(body) {
      case p.Stmt.Var(name, value, _) if storedBack(name) => List(p.Stmt.Var(name, value, isMutable = true))
      case other                                          => List(other)
    })
  }

  @SuppressWarnings(Array("bonsai:linear-in-loop"))
  private def dispatch(
      ivk: p.Expr.Invoke,
      recv: p.Term.Select,
      cs: List[Candidate],
      fresh: p.Type => p.Named,
      into: Option[p.Term.Select],
      defs: List[p.StructDef],
      writers: Set[p.Sym]
  ): List[p.Stmt] = {
    val (read, tagSelect) = tagOf(recv, fresh)

    def branch(c: Candidate): List[p.Stmt] = {
      val (cls, implCls, tpeArgs) = instantiated(c, recv.tpe, ivk.tpeArgs)
      recv.tpe match {
        case held: p.Type.Struct if sizeOf(defs, cls) > sizeOf(defs, held) =>
          throw IllegalStateException(
            s"cannot dispatch ${ivk.calleeName.repr} on a ${held.name.repr} held by value: " +
              s"${cls.name.repr} is larger, so copying it into the receiver would drop its state"
          )
        case _ =>
      }
      def viewAs(struct: p.Type.Struct): p.Type = recv.tpe match {
        case p.Type.Ptr(_, space) => p.Type.Ptr(struct, space)
        case _                    => struct
      }
      val views = (cls :: implCls.filter(_ != cls).toList).map(viewAs(_))
      val (cast, target) = (if (views.last == recv.tpe) Nil else views)
        .foldLeft((List.empty[p.Stmt], recv)) {
          case (acc @ (_, from), as) if as == from.tpe => acc
          case ((stmts, from), as) =>
            val n = fresh(as)
            (stmts :+ p.Stmt.Var(n, Some(p.Expr.Cast(from, as))), p.Term.Select(n, Nil, as))
        }
      val call =
        p.Expr.Invoke(p.Type.FnRef(c.impl), tpeArgs, Some(target), c.args.fold(ivk.args)(_.map(ivk.args)), ivk.rtn)
      val storeBack = (recv.tpe, target) match {
        case (held: p.Type.Struct, copied: p.Term.Select) if cast.size > 1 && writers(c.impl) =>
          throw IllegalStateException(
            s"cannot dispatch ${ivk.calleeName.repr} on a ${held.name.repr} held by value: " +
              s"${c.impl.repr} writes its receiver through an inherited implementation"
          )
        case (held: p.Type.Struct, copied: p.Term.Select)
            if copied != recv && writers(c.impl) &&
              defs.find(_.name == cls.name).exists(d => holdsHeapPointer(d.members)) =>
          val slot = fresh(p.Type.Ptr(held, p.Type.Space.Global))
          val view = fresh(p.Type.Ptr(copied.tpe, p.Type.Space.Global))
          List(
            p.Stmt.Var(slot, Some(p.Expr.Alloc(held, p.Term.IntS32Const(1), p.Type.Space.Global, p.Region.Opaque))),
            p.Stmt.Update(p.Term.Select(slot, Nil, slot.tpe), p.Term.IntS32Const(0), recv),
            p.Stmt.Var(view, Some(p.Expr.Cast(p.Term.Select(slot, Nil, slot.tpe), view.tpe))),
            p.Stmt.Update(p.Term.Select(view, Nil, view.tpe), p.Term.IntS32Const(0), copied),
            p.Stmt.Mut(recv, p.Expr.Index(p.Term.Select(slot, Nil, slot.tpe), p.Term.IntS32Const(0), held))
          )
        case (held: p.Type.Struct, copied: p.Term.Select) if copied != recv && writers(c.impl) =>
          val ref  = fresh(p.Type.Ptr(held, p.Type.Space.Private))
          val view = fresh(p.Type.Ptr(copied.tpe, p.Type.Space.Private))
          List(
            p.Stmt.Var(ref, Some(p.Expr.RefTo(recv, None, held, p.Type.Space.Private, p.Region.Rooted(recv.root)))),
            p.Stmt.Var(view, Some(p.Expr.Cast(p.Term.Select(ref, Nil, ref.tpe), view.tpe))),
            p.Stmt.Update(p.Term.Select(view, Nil, view.tpe), p.Term.IntS32Const(0), copied)
          )
        case _ => Nil
      }
      cast ::: into.fold(p.Stmt.Var(fresh(ivk.rtn), Some(call)))(p.Stmt.Mut(_, call)) :: storeBack
    }

    val raise = p.Stmt.Var(
      fresh(p.Type.Unit0),
      Some(
        p.Expr.SpecOp(
          p.Spec.Assert(
            p.Term.IntU32Const(p.Enums.AssertCode.Error.value),
            p.Term.StringConst(noImplementation(ivk.calleeName))
          )
        )
      )
    )

    @tailrec def chain(remaining: List[Candidate], tail: List[p.Stmt]): List[p.Stmt] = remaining match {
      case Nil => tail
      case c :: rest =>
        val hit = fresh(p.Type.Bool1)
        chain(
          rest,
          List(
            p.Stmt.Var(hit, Some(p.Expr.IntrOp(p.Intr.LogicEq(tagSelect, p.Term.IntS32Const(c.tag))))),
            p.Stmt.Cond(p.Term.Select(hit, Nil, hit.tpe), branch(c), tail)
          )
        )
    }

    read :: chain(cs.reverse, List(raise))
  }
}
