package polyregion.ast.pass

import polyregion.ast.{CellPointer, PolyAST as p, *}
import polyregion.ast.Traversal.*

import scala.collection.mutable

// XXX keep this header when editing the pass: update it, do not remove it
// gives objects held by a collection reference semantics: a collection of writable objects becomes a slot array of
// pointers, and every value read out of a slot stays a pointer to the same object wherever it flows
// examples:
//   Seq{ length_, P* data }           ->  Seq{ length_, P** data }          // P has a writable field
//   x = xs.data[i]; x.n = 1           ->  x = &*xs.data[i]; (*x).n = 1      // the write reaches the collection
//   pick(xs){ ret xs.data[0] }        ->  pick returns P*                   // the reference crosses calls
//   ys.data[j] = x  (x read from xs)  ->  ys.data[j] = (P*)x                // both slots share one object
//   a = alloc P[n]; a[0] = x          ->  a = alloc P*[n]; a[0] = (P*)x     // a varargs buffer shares x
// edge cases:
//   elements with no writable field            ->  collection keeps its by-value layout
//   subclass of an element with a writable one ->  the element type counts as writable too
//   entry params                               ->  keep their layout, the host has already laid them out
//   new object stored into a slot              ->  overwrites the object the slot points at, or gets a cell of its
//                                                  own when the slots were allocated in the kernel
//   array allocated in the kernel              ->  becomes slots once it holds a shared object or flows into slots
//   value that may be new or shared            ->  refused as a store, a return or a binding in a loop: a new object
//                                                  has no storage that the collection can share
//   shared object into any other new array or a host-laid by-value field  ->  refused: it would become a copy
object CellReferences {

  private val StoreRefusal =
    "unsupported store into a mutable-element collection: only an object read from a collection can be stored, " +
      "a new or copied object has no storage that the collection can share"

  private enum Node {
    case Local(fn: Int, name: String)
    case Result(fn: Int)
    case Field(owner: p.Sym, name: String)
  }

  private enum Source {
    case Of(node: Node, copy: Boolean)
    case Read(array: Node)
    case Member(root: Node, field: Node)
    case Allocated
    case Value
  }

  private case class Flow(fn: Int, from: Source, to: Node, argument: Boolean, inLoop: Boolean)
  private case class Store(array: Node, value: Option[Node])

  private val SequenceFields = Set("length_", "data")

  def isCollection(d: p.StructDef): Boolean = d.members.map(_.symbol).toSet == SequenceFields

  def sharedElements(defs: List[p.StructDef]): Set[p.Sym] = defs.view
    .filter(isCollection(_))
    .flatMap(_.members)
    .collect { case p.Named("data", p.Type.Ptr(p.Type.Ptr(p.Type.Struct(name, _), _), _), _) => name }
    .toSet

  def apply(program: p.Program, writable: Set[p.Sym]): Either[String, p.Program] = {
    val defs = program.defs.map(d => d.name -> d).toMap
    @scala.annotation.tailrec
    def withSubclasses(known: Set[p.Sym]): Set[p.Sym] = {
      val next = known ++ program.defs.collect { case d if d.parents.exists(parent => known(parent.name)) => d.name }
      if (next == known) known else withSubclasses(next)
    }
    val mutable = program.defs.view
      .filter(d => writable(d.name))
      .flatMap(d => CellEligibility.fieldsOf(d.name, d.members, Set.empty))
      .toSet
    val eligible = program.defs.view
      .map(_.name)
      .filter(n => CellEligibility.needsCells(p.Type.Struct(n, Nil), defs, mutable))
      .toSet
    val elements = program.defs.view
      .filter(isCollection(_))
      .flatMap { d =>
        d.members.collect {
          case p.Named("data", p.Type.Ptr(p.Type.Struct(name, _), _), _)
              if withSubclasses(Set(name)).exists(eligible) =>
            d.name -> name
        }
      }
      .toList
    if (elements.isEmpty) Right(program)
    else {
      val cells            = withSubclasses(eligible ++ elements.map(_._2))
      val seeds: Set[Node] = elements.map((owner, _) => Node.Field(owner, "data")).toSet
      Rewrite(program, defs, cells, seeds).run
    }
  }

  private class Rewrite(program: p.Program, defs: Map[p.Sym, p.StructDef], cells: Set[p.Sym], seeds: Set[Node]) {

    private val functions = (program.entry.toList ::: program.functions).toVector
    private val entries   = program.entry.size

    private val locals: Vector[Map[String, p.Named]] = functions.map { f =>
      (GroupVocabulary.params(f) ++ f.collectAll[p.Stmt].collect { case p.Stmt.Var(n, _, _) => n })
        .map(n => n.symbol -> n)
        .toMap
    }
    private val params: Vector[Set[String]] = functions.map(_.decl.flatParams.map(_.named.symbol).toSet)
    private val byName: Map[(p.Sym, Int), Vector[Int]] =
      functions.indices.toVector.groupBy(i => (functions(i).name, functions(i).args.size))

    private def isElement(t: p.Type): Boolean = t match {
      case p.Type.Struct(n, _) => cells(n)
      case _                   => false
    }
    private def isArray(t: p.Type): Boolean = t match {
      case p.Type.Ptr(c, _) => isElement(c)
      case _                => false
    }
    private def tracked(t: p.Type): Boolean = isElement(t) || isArray(t)

    private def pointee(t: p.Type): p.Type = t match {
      case p.Type.Ptr(c, _)    => c
      case p.Type.Arr(c, _, _) => c
      case other               => other
    }
    private def ownerOf(t: p.Type): Option[p.Sym] = pointee(t) match {
      case p.Type.Struct(n, _) => Some(n)
      case _                   => None
    }
    private def member(owner: p.Sym, name: String): Option[p.Type] =
      TypeOps.memberType(defs, owner, name)

    private def stepType(t: p.Type, s: p.PathStep): p.Type = s match {
      case CellPointer.Marker     => t
      case p.PathStep.Field(n)    => ownerOf(t).flatMap(member(_, n)).getOrElse(p.Type.Nothing)
      case p.PathStep.Deref       => pointee(t)
      case p.PathStep.Index(_)    => pointee(t)
      case p.PathStep.IndexDyn(_) => pointee(t)
    }

    private def nodeOf(fn: Int, t: p.Term): Option[Node] = t match {
      case p.Term.Select(root, Nil, _) => Some(Node.Local(fn, root.symbol))
      case p.Term.Select(root, steps, _) =>
        steps.last match {
          case p.PathStep.Field(name) =>
            ownerOf(steps.init.foldLeft(root.tpe)(stepType(_, _))).map(Node.Field(_, name))
          case _ => None
        }
      case _ => None
    }

    private def targetsOf(ivk: p.Expr.Invoke): Vector[Int] = ivk.callee match {
      case p.Type.FnRef(name) =>
        val named = byName.getOrElse((name, ivk.args.size), Vector.empty).filter { i =>
          functions(i).receiver.size == ivk.receiver.size
        }
        val argTypes      = ivk.args.map(_.tpe)
        val receiverTypes = ivk.receiver.map(_.tpe)
        val exact = named.filter { i =>
          val f = functions(i)
          f.args.map(_.named.tpe) == argTypes && f.receiver.map(_.named.tpe) == receiverTypes
        }
        if (exact.nonEmpty) exact else named
      case _ => Vector.empty
    }

    private lazy val flows: List[Flow] =
      functions.indices.toList.flatMap(i => collect(i, functions(i).body, inLoop = false))

    private lazy val stores: List[Store] = functions.indices.toList.flatMap { i =>
      functions(i).body
        .collectWhere[p.Stmt] {
          case p.Stmt.Update(lhs, _, v) if tracked(v.tpe) =>
            nodeOf(i, lhs).map(a => Store(a, nodeOf(i, v)))
        }
        .flatten
    }

    private def source(fn: Int, e: p.Expr, to: Node): List[Source] = e match {
      case p.Expr.Alloc(comp, _, _, _) if isElement(comp) => List(Source.Allocated)
      case p.Expr.Alias(t @ p.Term.Select(root, steps @ (_ :+ p.PathStep.Field(_)), _)) if isElement(t.tpe) =>
        List(nodeOf(fn, t).fold(Source.Value)(Source.Member(Node.Local(fn, root.symbol), _)))
      case p.Expr.Alias(t)                       => List(nodeOf(fn, t).fold(Source.Value)(copyOf(_, to)))
      case p.Expr.Cast(t, p.Type.Struct(_, _))   => List(nodeOf(fn, t).fold(Source.Value)(copyOf(_, to)))
      case p.Expr.Index(a, _, c) if isElement(c) => List(nodeOf(fn, a).fold(Source.Value)(Source.Read(_)))
      case ivk: p.Expr.Invoke =>
        val targets = targetsOf(ivk)
        if (targets.isEmpty) List(Source.Value) else targets.toList.map(i => Source.Of(Node.Result(i), false))
      case _ => List(Source.Value)
    }

    private def copyOf(from: Node, to: Node): Source = (from, to) match {
      case (Node.Local(_, _), Node.Local(_, _)) => Source.Of(from, copy = true)
      case _                                    => Source.Of(from, copy = false)
    }

    private def collect(fn: Int, stmts: List[p.Stmt], inLoop: Boolean): List[Flow] = stmts.flatMap { s =>
      def into(to: Node, tpe: p.Type, e: p.Expr): List[Flow] =
        if (tracked(tpe)) source(fn, e, to).map(from => Flow(fn, from, to, argument = false, inLoop)) else Nil
      def calls(e: p.Expr): List[Flow] = e match {
        case ivk: p.Expr.Invoke =>
          targetsOf(ivk).flatMap { i =>
            val callee = functions(i)
            val passed = callee.receiver.zip(ivk.receiver).toList ::: callee.args.zip(ivk.args)
            passed.flatMap { (param, arg) =>
              if (tracked(param.named.tpe)) {
                val from = nodeOf(fn, arg).fold(Source.Value)(Source.Of(_, copy = false))
                List(Flow(fn, from, Node.Local(i, param.named.symbol), true, inLoop))
              } else Nil
            } ::: (callee.moduleCaptures ::: callee.termCaptures).flatMap { capture =>
              val name = capture.named.symbol
              if (tracked(capture.named.tpe) && locals(fn).contains(name))
                List(Flow(fn, Source.Of(Node.Local(fn, name), false), Node.Local(i, name), true, inLoop))
              else Nil
            }
          }.toList
        case _ => Nil
      }
      s match {
        case p.Stmt.Var(n, Some(e), _)     => calls(e) ::: into(Node.Local(fn, n.symbol), n.tpe, e)
        case p.Stmt.Mut(lhs, e)            => calls(e) ::: nodeOf(fn, lhs).toList.flatMap(into(_, lhs.tpe, e))
        case p.Stmt.Return(e)              => calls(e) ::: into(Node.Result(fn), functions(fn).rtn, e)
        case p.Stmt.While(_, body)         => collect(fn, body, inLoop = true)
        case p.Stmt.ForRange(body = body)  => collect(fn, body, inLoop = true)
        case p.Stmt.Cond(_, a, b)          => collect(fn, a, inLoop) ::: collect(fn, b, inLoop)
        case p.Stmt.Annotated(inner, _, _) => collect(fn, List(inner), inLoop)
        case p.Stmt.Try(body, handlers, fin) =>
          collect(fn, body, inLoop) ::: handlers.flatMap(h => collect(fn, h.body, inLoop)) ::: collect(fn, fin, inLoop)
        case p.Stmt.Raise(_, _, cleanup) => collect(fn, cleanup, inLoop)
        case _                           => Nil
      }
    }

    // the entry's parameters are what the host staged, so they keep their layout
    private def pinned(n: Node): Boolean = n match {
      case Node.Local(fn, name) => fn < entries && params(fn)(name)
      case _                    => false
    }

    private def closure(start: Set[Node])(step: Set[Node] => Iterable[Node]): Set[Node] = {
      @scala.annotation.tailrec
      def loop(known: Set[Node]): Set[Node] = {
        val next = known ++ step(known).filterNot(pinned(_))
        if (next.size == known.size) known else loop(next)
      }
      loop(start)
    }

    // locals that only ever hold arrays allocated in the kernel, whose layout is free to become slots
    private lazy val allocations: Set[Node] = {
      val incoming = flows.groupMap(_.to)(_.from)
      @scala.annotation.tailrec
      def loop(known: Set[Node]): Set[Node] = {
        val next: Set[Node] = incoming.collect {
          case (n: Node.Local, sources) if !pinned(n) && sources.forall {
                case Source.Allocated   => true
                case Source.Of(from, _) => known(from)
                case _                  => false
              } =>
            n
        }.toSet
        if (next == known) known else loop(next)
      }
      loop(Set.empty)
    }

    private lazy val marked: Set[Node] = closure(seeds) { known =>
      flows.flatMap {
        case Flow(_, Source.Of(from, copy), to, _, _) =>
          (if (known(from)) List(to) else Nil) :::
            (if ((copy || allocations(from)) && known(to)) List(from) else Nil)
        case Flow(_, Source.Read(array), to, _, _)         => if (known(array)) List(to) else Nil
        case Flow(_, Source.Member(root, field), to, _, _) => if (known(root) || known(field)) List(to) else Nil
        case _                                             => Nil
      } ::: stores.collect { case Store(array, Some(value)) if allocations(array) && known(value) => array }
    }

    private def converts(f: Flow): Boolean = marked(f.to) && (f.from match {
      case Source.Of(from, _)     => !marked(from)
      case Source.Read(array)     => !marked(array)
      case Source.Member(_, from) => !marked(from)
      case Source.Allocated       => false
      case Source.Value           => true
    })

    private def interior(f: Flow): Boolean = f.from match {
      case Source.Member(root, field) => marked(root) && !marked(field)
      case _                          => false
    }

    private def reachedFrom(start: Iterable[Flow]): Set[Node] = closure(start.map(_.to).toSet) { known =>
      flows.collect {
        case Flow(_, Source.Of(from, _), to, _, _) if known(from) && marked(to)     => to
        case Flow(_, Source.Member(_, from), to, _, _) if known(from) && marked(to) => to
      }
    }

    private lazy val outsideCell: Set[Node] = reachedFrom(flows.filter(converts(_)))
    private lazy val temporary: Set[Node]   = reachedFrom(flows.filter(f => converts(f) && !interior(f)))

    private lazy val hostLaid: Set[p.Sym] = {
      def reach(t: p.Type, seen: Set[p.Sym]): Set[p.Sym] = t match {
        case p.Type.Struct(n, _) if !seen(n) =>
          defs.get(n).fold(seen + n)(_.members.foldLeft(seen + n)((acc, m) => reach(m.tpe, acc)))
        case p.Type.Ptr(c, _)    => reach(c, seen)
        case p.Type.Arr(c, _, _) => reach(c, seen)
        case _                   => seen
      }
      functions.take(entries).flatMap(_.decl.flatParams).foldLeft(Set.empty[p.Sym])((acc, a) => reach(a.named.tpe, acc))
    }

    private def check: List[String] = {
      val stored = stores.collect {
        case Store(array, Some(value)) if marked(array) && marked(value) && outsideCell(value) => StoreRefusal
        case Store(array, value) if !marked(array) && value.exists(marked) =>
          "unsupported store of a shared object into a new array, which would hold a copy of it"
      }
      val fields = marked.toList.collect {
        case n @ Node.Field(owner, name) if !seeds(n) && hostLaid(owner) =>
          s"unsupported store of a shared object into `${owner.repr}.$name`, whose host layout holds it by value"
      }
      val flowed = flows.flatMap {
        case f @ Flow(to = _: Node.Result) if converts(f) && !interior(f) =>
          Some("unsupported return of a new object where a shared object may be returned")
        case f @ Flow(argument = false, inLoop = true) if converts(f) && !interior(f) =>
          Some("unsupported binding of a new object to a shared reference inside a loop")
        case Flow(_, Source.Of(from, _), Node.Field(_, _), _, _) if outsideCell(from) =>
          Some("unsupported store of a new object into a field which may hold a shared object")
        case Flow(fn, Source.Of(from @ Node.Local(_, name), _), Node.Result(_), _, _)
            if temporary(from) && !params(fn)(name) =>
          Some("unsupported return of a reference which may point at a new object")
        case _ => None
      }
      val allocated = flows.collect {
        case Flow(from = Source.Value, to = to) if marked(to) && arrayNode(to) =>
          "unsupported use of a new array where a collection of shared objects is expected"
      }
      (stored ::: fields ::: allocated ::: flowed).distinct
    }

    private def arrayNode(n: Node): Boolean = n match {
      case Node.Local(fn, name)    => locals(fn).get(name).exists(v => isArray(v.tpe))
      case Node.Result(fn)         => isArray(functions(fn).rtn)
      case Node.Field(owner, name) => member(owner, name).exists(isArray(_))
    }

    private def shared(t: p.Type): p.Type = t match {
      case p.Type.Struct(_, _) if isElement(t)  => p.Type.Ptr(t, p.Type.Space.Private)
      case p.Type.Ptr(c, space) if isElement(c) => p.Type.Ptr(p.Type.Ptr(c, p.Type.Space.Global), space)
      case other                                => other
    }

    private def retype(n: Node, t: p.Type): p.Type = if (marked(n)) shared(t) else t

    private lazy val retypedDefs = program.defs.map(d =>
      d.copy(members = d.members.map(m => m.copy(tpe = retype(Node.Field(d.name, m.symbol), m.tpe))))
    )

    private def isReference(old: p.Type, now: p.Type): Boolean = isElement(old) && (now match {
      case p.Type.Ptr(c, _) => c == old
      case _                => false
    })
    private def isSlots(old: p.Type, now: p.Type): Boolean = isArray(old) && (now match {
      case p.Type.Ptr(p.Type.Ptr(_, _), _) => true
      case _                               => false
    })

    private class Body(fn: Int) {
      private val f     = functions(fn)
      private val env   = locals(fn).map((name, n) => name -> p.Named(name, retype(Node.Local(fn, name), n.tpe)))
      private val fresh = StmtBinders.freshNamer(f, "_ref_")
      private val pre   = mutable.ListBuffer.empty[p.Stmt]

      private def sel(n: p.Named): p.Term.Select = p.Term.Select(n, Nil, n.tpe)
      private def bind(tpe: p.Type, e: p.Expr): p.Term.Select = {
        val n = fresh(tpe)
        pre += p.Stmt.Var(n, Some(e))
        sel(n)
      }

      private def path(root: p.Named, steps: List[p.PathStep], tpe: p.Type): (p.Term.Select, p.Type) = {
        val named = env.getOrElse(root.symbol, root)
        val (old, now, out) =
          steps.foldLeft((root.tpe, named.tpe, List.empty[p.PathStep])) { case ((old, now, out), step) =>
            val (from, through) =
              if (isReference(old, now) && step != p.PathStep.Deref) (old, p.PathStep.Deref :: out)
              else (now, out)
            val next = stepType(old, step)
            step match {
              case p.PathStep.Field(name) if step != CellPointer.Marker =>
                val retyped = ownerOf(old).fold(next)(o => retype(Node.Field(o, name), next))
                (next, retyped, step :: through)
              case p.PathStep.Index(_) | p.PathStep.IndexDyn(_) if isSlots(old, from) =>
                (next, p.Type.Ptr(next, p.Type.Space.Global), CellPointer.Marker :: index(step) :: through)
              case p.PathStep.Index(_) | p.PathStep.IndexDyn(_) => (next, pointee(from), index(step) :: through)
              case p.PathStep.Deref if isReference(old, now)    => (old, old, step :: through)
              case _                                            => (next, stepType(from, step), step :: through)
            }
          }
        val result = if (isReference(old, now) || isSlots(old, now)) now else tpe
        (p.Term.Select(named, out.reverse, result), old)
      }

      private def index(step: p.PathStep): p.PathStep = step match {
        case p.PathStep.IndexDyn(i) => p.PathStep.IndexDyn(value(i))
        case other                  => other
      }

      private def value(t: p.Term): p.Term = t match {
        case p.Term.Select(root, steps, tpe) =>
          val (s, old) = path(root, steps, tpe)
          if (isReference(old, s.tpe)) p.Term.Select(s.root, s.steps :+ p.PathStep.Deref, old)
          else s
        case other => other
      }

      private def addressOf(t: p.Term.Select, comp: p.Type): p.Term.Select =
        bind(
          p.Type.Ptr(comp, p.Type.Space.Private),
          p.Expr.RefTo(t, None, comp, p.Type.Space.Private, p.Region.Rooted(t.root))
        )

      private def reference(t: p.Term): p.Term = t match {
        case p.Term.Select(root, steps, tpe) =>
          val (s, old) = path(root, steps, tpe)
          s.tpe match {
            case p.Type.Ptr(c, p.Type.Space.Global) if isReference(old, s.tpe) =>
              val slot = bind(s.tpe, p.Expr.Alias(s))
              addressOf(p.Term.Select(slot.root, List(p.PathStep.Deref), c), c)
            case _ if isReference(old, s.tpe) => s
            case _                            => addressOf(s, s.tpe)
          }
        case other => addressOf(bind(other.tpe, p.Expr.Alias(other)), other.tpe)
      }

      private def invoke(ivk: p.Expr.Invoke): (p.Expr.Invoke, Boolean) = {
        val targets = targetsOf(ivk)
        inline def wanted(inline param: Int => Option[p.Arg]): Boolean =
          targets.exists(i => param(i).exists(a => marked(Node.Local(i, a.named.symbol))))
        def pass(t: p.Term, ref: Boolean): p.Term = if (ref) reference(t) else value(t)
        val receiver                              = ivk.receiver.map(pass(_, wanted(functions(_).receiver)))
        val args      = ivk.args.zipWithIndex.map((a, k) => pass(a, wanted(functions(_).args.lift(k))))
        val returning = targets.exists(i => marked(Node.Result(i)))
        val rtn       = if (returning) shared(ivk.rtn) else ivk.rtn
        (ivk.copy(receiver = receiver, args = args, rtn = rtn), returning)
      }

      private def expr(e: p.Expr, want: Boolean): p.Expr = e match {
        case p.Expr.Alias(t) =>
          p.Expr.Alias(t match {
            case s: p.Term.Select if want && isArray(s.tpe) => path(s.root, s.steps, s.tpe)._1
            case _ if want                                  => reference(t)
            case _                                          => value(t)
          })
        case p.Expr.Alloc(comp, size, space, region) if want && isElement(comp) =>
          p.Expr.Alloc(p.Type.Ptr(comp, p.Type.Space.Global), value(size), space, region)
        case p.Expr.Cast(t, as: p.Type.Struct) if want =>
          p.Expr.Cast(reference(t), p.Type.Ptr(as, p.Type.Space.Private))
        case p.Expr.Index(p.Term.Select(root, steps, tpe), i, comp) if isElement(comp) =>
          val (array, old) = path(root, steps, tpe)
          if (isSlots(old, array.tpe)) {
            val slot = bind(p.Type.Ptr(comp, p.Type.Space.Global), p.Expr.Alias(CellPointer(array, value(i), comp)))
            val at: p.Term.Select = p.Term.Select(slot.root, List(p.PathStep.Deref), comp)
            if (want) p.Expr.Alias(addressOf(at, comp)) else p.Expr.Alias(at)
          } else if (want) p.Expr.Alias(addressOf(bind(comp, p.Expr.Index(array, value(i), comp)), comp))
          else p.Expr.Index(array, value(i), comp)
        case ivk: p.Expr.Invoke =>
          val (call, returning) = invoke(ivk)
          if (returning == want) call
          else if (returning) {
            val ref = bind(call.rtn, call)
            p.Expr.Alias(p.Term.Select(ref.root, List(p.PathStep.Deref), ivk.rtn))
          } else p.Expr.Alias(addressOf(bind(call.rtn, call), ivk.rtn))
        case other =>
          val rewritten = other.modifyAll[p.Term](value(_))
          if (want) p.Expr.Alias(addressOf(bind(rewritten.tpe, rewritten), rewritten.tpe)) else rewritten
      }

      private def stmt(s: p.Stmt): p.Stmt = s match {
        case p.Stmt.Var(n, e, mutable) =>
          p.Stmt.Var(env(n.symbol), e.map(expr(_, marked(Node.Local(fn, n.symbol)))), mutable)
        case p.Stmt.Mut(lhs, e) =>
          val want   = nodeOf(fn, lhs).exists(marked)
          val rhs    = expr(e, want)
          val (s, _) = path(lhs.root, lhs.steps, lhs.tpe)
          p.Stmt.Mut(if (want) s else TypeOps.selection(value(lhs)), rhs)
        case p.Stmt.Update(lhs, i, v) =>
          val (array, old) = path(lhs.root, lhs.steps, lhs.tpe)
          if (isSlots(old, array.tpe)) {
            val comp   = pointee(old)
            val slot   = p.Type.Ptr(comp, p.Type.Space.Global)
            val shared = nodeOf(fn, v).exists(n => marked(n) && !outsideCell(n))
            if (shared) p.Stmt.Update(array, value(i), bind(slot, p.Expr.Cast(reference(v), slot)))
            else if (nodeOf(fn, lhs).exists(allocations)) {
              val cell = bind(slot, p.Expr.Alloc(comp, p.Term.IntS32Const(1), p.Type.Space.Global, p.Region.Opaque))
              pre += p.Stmt.Update(cell, p.Term.IntS32Const(0), value(v))
              p.Stmt.Update(array, value(i), cell)
            } else {
              val cell = bind(slot, p.Expr.Alias(CellPointer(array, value(i), comp)))
              p.Stmt.Mut(p.Term.Select(cell.root, List(p.PathStep.Deref), comp), p.Expr.Alias(value(v)))
            }
          } else p.Stmt.Update(array, value(i), value(v))
        case p.Stmt.Return(e)                  => p.Stmt.Return(expr(e, marked(Node.Result(fn))))
        case p.Stmt.Cond(c, a, b)              => p.Stmt.Cond(value(c), a, b)
        case p.Stmt.While(c, body)             => p.Stmt.While(value(c), body)
        case p.Stmt.ForRange(i, lb, ub, by, b) => p.Stmt.ForRange(i, value(lb), value(ub), value(by), b)
        case p.Stmt.Raise(v, k, cleanup)       => p.Stmt.Raise(value(v), k, cleanup)
        case other                             => other
      }

      def rewrite: p.Function = {
        val body = StmtBinders.mapStmts(f.body) { s =>
          pre.clear()
          val out = stmt(s)
          pre.toList :+ out
        }
        def arg(a: p.Arg): p.Arg = a.copy(named = env(a.named.symbol))
        f.copy(
          decl = f.decl.copy(
            receiver = f.receiver.map(arg(_)),
            args = f.args.map(arg(_)),
            moduleCaptures = f.moduleCaptures.map(arg(_)),
            termCaptures = f.termCaptures.map(arg(_)),
            rtn = retype(Node.Result(fn), f.rtn)
          ),
          body = body
        )
      }
    }

    def run: Either[String, p.Program] = check match {
      case Nil =>
        val rewritten = functions.indices.toList.map(Body(_).rewrite)
        Right(
          program.copy(
            entry = program.entry.map(_ => rewritten.head),
            functions = rewritten.drop(entries),
            defs = retypedDefs
          )
        )
      case errors => Left(errors.mkString("; "))
    }
  }
}
