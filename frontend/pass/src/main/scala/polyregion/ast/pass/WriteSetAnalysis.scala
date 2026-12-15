package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *}

import scala.annotation.tailrec
import scala.collection.mutable

// XXX keep this header when editing the pass: update it, do not remove it
// finds the pointer members of capture structs that no kernel code writes through and lists them in
// `StructDef.readOnlyMembers`, so the host does not read them back
// examples:
//   C{ Int* in; Int* out }; cap.out[i] = cap.in[i]  ->  C readOnly { in }
//   q = cap.out; q[i] = 1                           ->  out stays writable   // locals keep their provenance
//   f(x){ x[0] = 1 }; f(cap.out)                    ->  out stays writable   // through the summary of f
// edge cases:
//   write through a pointer of unknown origin  ->  every pointer member of the capture structs counts as written
//   argument of a foreign or unknown call      ->  counts as written, and so do the pointer members it points at
//   two pointers stored into one place         ->  aliases: a write through one marks both
//   atomics and volatile stores                ->  count as writes
//   pointer to a struct or to a pointer        ->  never listed, only pointers to plain data are
//   pointer to a type variable                 ->  never listed, it may become either of those
// the result errs towards written: a wrong read-only mark would lose a device write
object WriteSetAnalysis {

  @SuppressWarnings(Array("bonsai:identical-cases"))
  private enum Loc {
    case Member(struct: p.Sym, name: String)
    case Param(function: p.Sym, index: Int)
    case Local(function: p.Sym, name: String)
    case Unknown
  }

  private case class Ref(ids: Set[Loc] = Set.empty, via: Set[Loc] = Set.empty) {
    def all: Set[Loc]      = ids ++ via
    def isEmpty: Boolean   = ids.isEmpty && via.isEmpty
    def size: Int          = ids.size + via.size
    def ++(that: Ref): Ref = Ref(ids ++ that.ids, via ++ that.via)
  }

  private case class Summary(
      writes: Set[Int] = Set.empty,
      result: Ref = Ref(),
      links: Set[(Loc, Loc)] = Set.empty,
      unknown: Boolean = false
  )

  private def closure(graph: collection.Map[Loc, collection.Set[Loc]], from: Iterable[Loc]): Set[Loc] =
    Closure.reachable(from)(graph.getOrElse(_, Set.empty[Loc]))

  private class Frame(val function: p.Function) {
    val name: p.Sym = function.decl.name
    val params      = function.decl.invokeParams.map(_.named).toVector
    val locals      = mutable.Map.from(params.zipWithIndex.map((n, i) => n.symbol -> Ref(Set(Loc.Param(name, i)))))
    val aliases     = mutable.Map.empty[Loc, mutable.Set[Loc]]
    val written     = mutable.Set.empty[Loc]
    val returned    = mutable.Set.empty[Ref]

    def size: Int = locals.values.map(_.size).sum + aliases.values.map(_.size).sum + written.size + returned.size

    def summary: Summary = {
      def external(locs: Set[Loc]) = closure(aliases, locs).filter {
        case Loc.Local(_, _) => false
        case _               => true
      }
      val result = returned.foldLeft(Ref())(_ ++ _)
      Summary(
        closure(aliases, written).collect { case Loc.Param(_, i) => i },
        Ref(external(result.ids), external(result.via)),
        aliases.keySet.toSet.flatMap {
          case from: Loc.Param => external(Set(from)).filterNot(_ == from).map(from -> _)
          case _               => Set.empty[(Loc, Loc)]
        },
        written.contains(Loc.Unknown)
      )
    }
  }

  private class Analysis(program: p.Program) {

    private val frames     = (program.entry.toList ++ program.functions).map(Frame(_))
    private val overloads  = frames.groupBy(_.name)
    private val structDefs = program.defs.map(d => d.name -> d).toMap
    private val summaries  = mutable.Map.empty[Frame, Summary]
    private val called     = mutable.Set.empty[p.Sym]

    private def isCaptureRoot(n: p.Named): Boolean =
      n.symbol == p.Conventions.ThisReceiver || n.symbol == p.Conventions.CaptureArg ||
        n.symbol == p.Conventions.EnvCapture

    private def captureStructs(f: p.Function): Set[p.Sym] =
      (f.receiver.toList ++ f.args ++ f.termCaptures ++ f.moduleCaptures).view
        .map(_.named)
        .filter(isCaptureRoot(_))
        .collect {
          case p.Named(_, p.Type.Ptr(p.Type.Struct(s, _), _), _) => s
          case p.Named(_, p.Type.Struct(s, _), _)                => s
        }
        .toSet

    private def isPointer(tpe: p.Type): Boolean = tpe match {
      case p.Type.Ptr(_, _) => true
      case _                => false
    }

    private def memberType(struct: p.Sym, member: String): p.Type =
      TypeOps.memberType(structDefs, struct, member).getOrElse(p.Type.Nothing)

    private def holdsAddress(tpe: p.Type, seen: Set[p.Sym] = Set.empty): Boolean = tpe match {
      case p.Type.Float16 | p.Type.Float32 | p.Type.Float64 | p.Type.Bool1 | p.Type.Unit0 => false
      case p.Type.IntU16 | p.Type.IntU32 | p.Type.IntS16 | p.Type.IntS32                  => false
      case p.Type.Struct(s, _) =>
        !seen(s) && structDefs.get(s).forall(_.members.exists(m => holdsAddress(m.tpe, seen + s)))
      case _ => true
    }

    private def pointerFields(tpe: p.Type, seen: Set[p.Sym] = Set.empty): Set[Loc] = tpe match {
      case p.Type.Struct(s, _) if !seen(s) =>
        structDefs.get(s).toSet.flatMap { d =>
          d.members.flatMap { m =>
            m.tpe match {
              case p.Type.Ptr(_, _)      => Set(Loc.Member(s, m.symbol))
              case nested: p.Type.Struct => pointerFields(nested, seen + s)
              case _                     => Set.empty[Loc]
            }
          }
        }
      case _ => Set.empty
    }

    private class Walk(frame: Frame, settled: Boolean) {

      private def mark(locs: Set[Loc]): Unit = frame.written ++= locs

      private def alias(a: Set[Loc], b: Set[Loc]): Unit =
        for {
          x <- a
          y <- b if x != y
        } {
          frame.aliases.getOrElseUpdate(x, mutable.Set.empty) += y
          frame.aliases.getOrElseUpdate(y, mutable.Set.empty) += x
        }

      private def bind(name: String, ref: Ref): Unit =
        frame.locals(name) = frame.locals.getOrElse(name, Ref()) ++ ref

      def unknownWrite(): Unit = {
        mark(Set(Loc.Unknown))
        mark(captureStructs(frame.function).flatMap { s =>
          structDefs
            .get(s)
            .toSet
            .flatMap(_.members.collect {
              case m if isPointer(m.tpe) => Loc.Member(s, m.symbol)
            })
        })
      }

      private def members(locs: Set[Loc]): Set[Loc] = locs.filter {
        case Loc.Member(_, _) => true
        case _                => false
      }

      private def markOver(t: p.Term, ref: Ref): Unit = {
        t.tpe match {
          case p.Type.Ptr(pointee, _) => mark(pointerFields(pointee))
          case _                      => ()
        }
        if (!ref.isEmpty) mark(ref.all)
        else if (settled) t.tpe match {
          case p.Type.Ptr(_, _) | p.Type.Struct(_, _) => unknownWrite()
          case _                                      => ()
        }
      }

      private def path(t: p.Term.Select): (Ref, Option[Ref]) = {
        val base = frame.locals.getOrElse(t.root.symbol, Ref())
        val (_, keys, crossed) =
          t.steps.foldLeft((t.root.tpe, List.empty[Loc], Option.empty[List[Loc]])) {
            case ((tpe, keys, crossed), p.PathStep.Field(name)) =>
              val (owner, through) = tpe match {
                case p.Type.Ptr(comp, _) => comp   -> Some(keys)
                case direct              => direct -> crossed
              }
              owner match {
                case p.Type.Struct(s, _) => (memberType(s, name), Loc.Member(s, name) :: keys, through)
                case _                   => (p.Type.Nothing, keys, through)
              }
            case ((tpe, keys, crossed), p.PathStep.Deref | p.PathStep.Index(_) | p.PathStep.IndexDyn(_)) =>
              tpe match {
                case p.Type.Arr(comp, _, _) => (comp, keys, crossed)
                case p.Type.Ptr(comp, _)    => (comp, keys, Some(keys))
                case other                  => (other, keys, Some(keys))
              }
          }
        val ref = keys match {
          case Nil          => base
          case last :: rest => Ref(Set(last), base.all ++ rest)
        }
        ref -> crossed.map(through => Ref(via = base.all ++ through))
      }

      private def stray(n: p.Named): Boolean =
        isPointer(n.tpe) && frame.locals.get(n.symbol).forall(_.isEmpty)

      private def address(t: p.Term): Ref = t match {
        case s: p.Term.Select => path(s)._1
        case _                => Ref()
      }

      private def read(t: p.Term): Ref = t match {
        case s: p.Term.Select if s.steps.isEmpty || holdsAddress(s.tpe) => path(s)._1
        case _                                                          => Ref()
      }

      private def derived(rtn: p.Type, terms: List[p.Term]): Ref =
        if (holdsAddress(rtn)) terms.foldLeft(Ref())(_ ++ read(_)) else Ref()

      private def opaque(rtn: p.Type, terms: List[p.Term]): Ref = {
        terms.foreach(t => markOver(t, read(t)))
        derived(rtn, terms)
      }

      private def applied(callee: Frame, rtn: p.Type, actuals: Seq[p.Term]): Ref = {
        val summary = summaries.getOrElse(callee, Summary())
        val passed  = actuals.toVector.map(t => t -> read(t))
        def actual(loc: Loc): Ref = loc match {
          case Loc.Param(_, i) => passed(i)._2
          case other           => Ref(Set(other))
        }
        summary.writes.foreach(i => markOver.tupled(passed(i)))
        summary.links.foreach { (from, to) =>
          alias(actual(from).ids, actual(to).ids)
          List(from, to).foreach {
            case Loc.Param(_, i) =>
              val (term, ref) = passed(i)
              term match {
                case p.Term.NullPtrConst(_, _, _) => ()
                case _                            => if (ref.isEmpty && isPointer(term.tpe)) markOver(term, ref)
              }
            case _ => ()
          }
        }
        if (summary.unknown) { mark(Set(Loc.Unknown)); passed.foreach(markOver.tupled) }
        if (holdsAddress(rtn))
          Ref(
            summary.result.ids.flatMap(actual(_).ids),
            summary.result.ids.flatMap(actual(_).via) ++ summary.result.via.flatMap(actual(_).all)
          )
        else Ref()
      }

      private def invoke(name: p.Sym, rtn: p.Type, actuals: List[p.Term]): Ref = {
        called += name
        overloads.getOrElse(name, Nil).filter(_.params.sizeCompare(actuals) == 0) match {
          case Nil        => opaque(rtn, actuals)
          case candidates => candidates.foldLeft(Ref())(_ ++ applied(_, rtn, actuals))
        }
      }

      private def launch(kernel: p.Type, args: List[p.Term]): Unit = {
        val bound = kernel match {
          case p.Type.FnRef(name) =>
            overloads.getOrElse(name, Nil).flatMap { callee =>
              val runtime = callee.function.decl.runtimeParams().map(_.named.symbol)
              val passed  = runtime.zip(args).toMap
              Option.when(runtime.sizeCompare(args) == 0)(
                callee -> callee.params.map(n => passed.getOrElse(n.symbol, p.Term.Unit0Const))
              )
            }
          case _ => Nil
        }
        if (bound.isEmpty) args.foreach(t => markOver(t, read(t)))
        bound.foreach { (callee, actuals) =>
          called += callee.name
          applied(callee, p.Type.Unit0, actuals)
        }
      }

      private def value(e: p.Expr): Ref = e match {
        case p.Expr.Alias(t)          => read(t)
        case p.Expr.Cast(t, _)        => read(t)
        case p.Expr.BitCast(t, _)     => read(t)
        case p.Expr.Index(t, _, comp) => if (holdsAddress(comp)) address(t) else Ref()
        case p.Expr.RefTo(lhs = t)    => address(t)
        case p.Expr.IntrOp(op)        => derived(e.tpe, op.terms)
        case p.Expr.MathOp(op)        => derived(e.tpe, op.terms)
        case p.Expr.SpecOp(op) =>
          op match {
            case p.Spec.GpuAtomicRMW(_, _, _, _, _, _) | p.Spec.GpuAtomicCAS(_, _, _, _, _, _) |
                p.Spec.GpuVolatileStore(_, _) =>
              op.terms.foreach(t => markOver(t, read(t)))
            case p.Spec.RemoteMemcpy(dst = dst)                    => markOver(dst, address(dst))
            case p.Spec.RemoteLaunch(kernel = kernel, args = args) => launch(kernel.tpe, args)
            case _                                                 => ()
          }
          derived(e.tpe, op.terms)
        case p.Expr.Invoke(p.Type.FnRef(callee), _, recv, args, rtn) => invoke(callee, rtn, recv.toList ++ args)
        case p.Expr.Invoke(_, _, recv, args, rtn)                    => opaque(rtn, recv.toList ++ args)
        case p.Expr.ForeignCall(_, args, rtn)                        => opaque(rtn, args)
        case _                                                       => Ref()
      }

      private def store(into: Ref, source: Ref): Unit =
        if (into.ids.nonEmpty) alias(into.ids, source.ids)
        else if (settled) mark(source.all)

      def stmt(s: p.Stmt): Unit = s match {
        case p.Stmt.Var(n, expr, _) =>
          (n.tpe, expr) match {
            case (p.Type.Struct(_, _) | p.Type.Arr(_, _, _), _) | (_, Some(p.Expr.Alloc(_, _, _, _))) =>
              bind(n.symbol, Ref(Set(Loc.Local(frame.name, n.symbol))))
            case _ => ()
          }
          expr.foreach { e =>
            val source = value(e)
            val opaqueInit = e match {
              case p.Expr.Alloc(_, _, _, _)             => false
              case p.Expr.Alias(p.Term.Select(_, _, _)) => true
              case p.Expr.Alias(_)                      => false
              case _                                    => true
            }
            if (settled && opaqueInit && source.isEmpty && isPointer(n.tpe) && !stray(n)) unknownWrite()
            bind(n.symbol, source)
          }
        case p.Stmt.Mut(target, expr) =>
          val source          = value(expr)
          val (into, through) = path(target)
          through.foreach { ref =>
            if (settled && stray(target.root)) unknownWrite()
            mark(ref.all)
          }
          val direct = target.steps.forall {
            case p.PathStep.Field(_) => true
            case _                   => false
          }
          if (!direct) mark(members(into.all))
          if (settled && source.isEmpty) target.tpe match {
            case p.Type.Ptr(_, _) =>
              if (direct || into.ids.isEmpty) unknownWrite()
              if (target.steps.nonEmpty) mark(into.all)
            case p.Type.Struct(_, _) => mark(into.all ++ pointerFields(target.tpe))
            case _                   => ()
          }
          if (target.steps.isEmpty) bind(target.root.symbol, source)
          else store(into, source)
        case p.Stmt.Update(target, _, v) =>
          val source          = read(v)
          val (into, through) = path(target)
          if (settled && stray(target.root)) unknownWrite()
          target.tpe match {
            case p.Type.Arr(_, _, _) => through.foreach(ref => mark(ref.all)); mark(members(into.all))
            case _                   => mark(into.all)
          }
          store(into, source)
        case p.Stmt.Cond(_, t, f)          => t.foreach(stmt(_)); f.foreach(stmt(_))
        case p.Stmt.While(_, body)         => body.foreach(stmt(_))
        case p.Stmt.ForRange(body = body)  => body.foreach(stmt(_))
        case p.Stmt.Annotated(inner, _, _) => stmt(inner)
        case p.Stmt.Try(body, hs, fin) =>
          body.foreach(stmt(_)); hs.foreach(_.body.foreach(stmt(_))); fin.foreach(stmt(_))
        case p.Stmt.Return(e)            => frame.returned += value(e)
        case p.Stmt.Raise(v, _, cleanup) => cleanup.foreach(stmt(_)); mark(read(v).all)
        case _                           => ()
      }
    }

    @tailrec
    private def fixpoint(settled: Boolean): Unit = {
      val before = frames.map(_.size).sum
      frames.foreach { frame =>
        val walk = Walk(frame, settled)
        frame.function.body.foreach(walk.stmt(_))
        summaries(frame) = frame.summary
      }
      if (frames.map(_.size).sum != before) fixpoint(settled)
    }

    def result: Map[p.Sym, Set[String]] = {
      fixpoint(settled = false)
      fixpoint(settled = true)
      frames.filterNot(f => called(f.name)).foreach { frame =>
        val escapes = frame.summary.writes.map(frame.params(_)).exists { n =>
          isPointer(n.tpe) && !isCaptureRoot(n)
        }
        if (escapes) Walk(frame, settled = true).unknownWrite()
      }
      val aliases = frames.flatMap(_.aliases).groupMap(_._1)(_._2).view.mapValues(_.flatten.toSet).toMap
      val members = closure(aliases, frames.flatMap(_.written))
        .collect { case Loc.Member(s, n) => s -> n }
        .groupMap(_._1)(_._2)
      frames.flatMap(f => captureStructs(f.function).map(_ -> Set.empty[String])).toMap ++ members
    }
  }

  def written(program: p.Program): Map[p.Sym, Set[String]] = Analysis(program).result
}

case class WriteSetAnalysis() extends ProgramPass derives PassArgCodec {

  def apply(program: p.Program, log: Log): p.Program = {
    val written = WriteSetAnalysis.written(program)
    program.copy(defs = program.defs.map { d =>
      written.get(d.name) match {
        case Some(ws) =>
          val ptrMembers = d.members.flatMap { m =>
            m.tpe match {
              case p.Type.Ptr(p.Type.Struct(_, _) | p.Type.Ptr(_, _) | p.Type.Var(_, _), _) => None
              case p.Type.Ptr(_, _)                                                         => Some(m.symbol)
              case _                                                                        => None
            }
          }.toSet
          d.copy(readOnlyMembers = d.readOnlyMembers.toSet.union(ptrMembers.diff(ws)).toList.sorted)
        case None => d
      }
    })
  }
}
