package polyregion.ast.pass

import scala.annotation.tailrec

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*

// XXX keep this header when editing the pass: update it, do not remove it
// lowers a barrier kernel whose barriers every lane reaches together to plain lane loops (loop fission): each barrier-free
// stretch runs as one lane loop and a construct that holds a barrier runs once per group, outside the lane loops.
// a construct is lowered this way only if its condition or bounds agree across lanes, so no lane can be anywhere else than
// its siblings; kernels with a lane-varying condition, return, break or continue around a barrier keep the region machine
// (GroupRegions), which carries a resume point per lane
// a value agrees across lanes if every definition of it reads only values that agree, group constants and literals,
// under conditions that agree
// examples:
//   t[lid] = a; barrier(); b = t[n - lid]       ->  for lid { t[lid] = a }  for lid { b = t[n - lid] }
//   while (s > 0) { f(lid, s); barrier(); s /= 2 }  ->  while (s[0] > 0) { for lid { f(lid, s[lid]) } for lid { s[lid] /= 2 } }
//   if (lid < 4) barrier()                       ->  declined, the condition varies
// edge cases:
//   break or continue of a construct holding a barrier  ->  declined
//   return before the end of the kernel                 ->  declined
//   kernel not ending in a plain return                 ->  declined
//   range loop that writes its own induction variable   ->  declined
//   a loop with lane-varying exits                      ->  nothing assigned in it agrees
private object GroupUniform {
  import Barriers.{hasBarrier, isBarrier}
  import GroupVocabulary.{Lanes, Lid, escapes, u32}
  import GroupState.*

  private type Note = (Option[p.SourcePosition], Option[String])

  private enum Segment {
    case Run(stmts: List[p.Stmt])
    case If(cond: p.Term, t: List[Segment], f: List[Segment], notes: List[Note])
    case Loop(cond: p.Term, body: List[Segment], notes: List[Note])
    case Range(i: p.Named, lb: p.Term, ub: p.Term, step: p.Term, body: List[Segment], notes: List[Note])
  }

  private def writes(i: p.Named, body: List[p.Stmt]): Boolean =
    body.exists(_.collectFirst_[p.Stmt] { case p.Stmt.Mut(p.Term.Select(root, _, _), _) if root == i => () }.isDefined)

  // symbols of the variables whose value is the same in every lane at every point
  private def agreeing(prepared: GroupVocabulary.Prepared, defs: List[p.StructDef]): p.Term => Boolean = {
    val defMap  = defs.map(d => d.name -> d).toMap
    val fix     = fixed(prepared)
    val body    = prepared.body
    val aliased = addressed(body)
    val declared = body
      .flatMap(_.collectWhere[p.Stmt] {
        case p.Stmt.Var(n, _, _)            => n
        case p.Stmt.ForRange(induction = i) => i
      })
      .distinctBy(_.symbol)

    def term(agree: Set[String])(t: p.Term): Boolean = stableTerm(defMap, fix, agree)(t)
    def expr(agree: Set[String])(e: p.Expr): Boolean = GroupVocabulary.uniformExpr(term(agree)(_))(e)
    def divergentExit(agree: Set[String])(stmts: List[p.Stmt], varying: Boolean): Boolean = stmts.exists {
      case p.Stmt.Break | p.Stmt.Cont => varying
      case p.Stmt.Cond(c, t, f) =>
        val next = varying || !term(agree)(c)
        divergentExit(agree)(t, next) || divergentExit(agree)(f, next)
      case p.Stmt.Annotated(inner, _, _) => divergentExit(agree)(List(inner), varying)
      case _                             => false
    }
    def walk(stmts: List[p.Stmt], ctrl: Boolean, agree: Set[String]): Set[String] = stmts.foldLeft(agree) {
      case (uniform, p.Stmt.Var(n, Some(e), _)) if !(ctrl && expr(uniform)(e)) => uniform - n.symbol
      case (uniform, p.Stmt.Mut(p.Term.Select(root, steps, _), e)) if GroupVocabulary.ownStorage(root, steps) =>
        if (ctrl && expr(uniform)(e)) uniform else uniform - root.symbol
      case (uniform, p.Stmt.Cond(c, t, f)) =>
        val next = ctrl && term(uniform)(c)
        walk(f, next, walk(t, next, uniform))
      case (uniform, p.Stmt.While(c, b)) =>
        walk(b, ctrl && term(uniform)(c) && !divergentExit(uniform)(b, varying = false), uniform)
      case (uniform, p.Stmt.ForRange(i, lb, ub, st, b)) =>
        val next =
          ctrl && term(uniform)(lb) && term(uniform)(ub) && term(uniform)(st) &&
            !divergentExit(uniform)(b, varying = false)
        walk(b, next, if (next) uniform else uniform - i.symbol)
      case (uniform, p.Stmt.Annotated(inner, _, _)) => walk(List(inner), ctrl, uniform)
      case (uniform, _)                             => uniform
    }
    @tailrec
    def close(agree: Set[String]): Set[String] = {
      val next = walk(body, ctrl = true, agree)
      if (next == agree) agree else close(next)
    }
    term(close(declared.collect { case n if scalar(n.tpe) && !aliased(n.symbol) => n.symbol }.toSet))
  }

  private def peel(s: p.Stmt): (List[Note], p.Stmt) = s match {
    case p.Stmt.Annotated(inner, pos, comment) =>
      val (notes, base) = peel(inner)
      ((pos, comment) :: notes, base)
    case other => (Nil, other)
  }

  @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
  private def splitAtBarriers(stmts: List[p.Stmt], agrees: p.Term => Boolean): Option[List[Segment]] = {
    val out  = List.newBuilder[Segment]
    val run  = List.newBuilder[p.Stmt]
    var open = false
    var ok   = true
    def flush(): Unit = if (open) {
      out += Segment.Run(run.result())
      run.clear()
      open = false
    }
    def nested(body: List[p.Stmt]): List[Segment] = splitAtBarriers(body, agrees) match {
      case Some(segments) => segments
      case None =>
        ok = false
        Nil
    }
    stmts.foreach { s =>
      if (ok) {
        val (notes, base) = peel(s)
        base match {
          case p.Stmt.Var(_, Some(p.Expr.SpecOp(op)), _) if isBarrier(op) => flush()
          case _ if !hasBarrier(base) =>
            if (escapes(base) || ReturnUnwind.containsReturn(base)) ok = false
            else {
              run += s
              open = true
            }
          case p.Stmt.Cond(c, t, f) if agrees(c) =>
            flush()
            val (tp, fp) = (nested(t), nested(f))
            out += Segment.If(c, tp, fp, notes)
          case p.Stmt.While(c, b) if agrees(c) =>
            flush()
            out += Segment.Loop(c, nested(b), notes)
          case p.Stmt.ForRange(i, lb, ub, st, b) if agrees(lb) && agrees(ub) && agrees(st) && !writes(i, b) =>
            flush()
            out += Segment.Range(i, lb, ub, st, nested(b), notes)
          case _ => ok = false
        }
      }
    }
    flush()
    Option.when(ok)(out.result())
  }

  private def units(segments: List[Segment]): List[List[p.Stmt]] = segments.flatMap {
    case Segment.Run(stmts) => List(stmts)
    case Segment.If(c, t, f, _) =>
      List(p.Stmt.Cond(c, Nil, Nil)) :: units(t) ::: units(f)
    case Segment.Loop(c, body, _) => List(p.Stmt.While(c, Nil)) :: units(body)
    case Segment.Range(i, lb, ub, st, body, _) =>
      List(p.Stmt.ForRange(i, lb, ub, st, Nil)) :: units(body)
  }

  private def runs(segments: List[Segment]): Int = segments.map {
    case Segment.Run(_)           => 1
    case Segment.If(_, t, f, _)   => runs(t) + runs(f)
    case Segment.Loop(_, body, _) => runs(body)
    case Segment.Range(body = b)  => runs(b)
  }.sum

  def apply(prepared: GroupVocabulary.Prepared, defs: List[p.StructDef]): Either[String, GroupRegions.Lowered] = {
    val body = prepared.body match {
      case init :+ p.Stmt.Return(p.Expr.Alias(_)) => Right(init)
      case _                                      => Left("the kernel does not end in a plain return")
    }
    for {
      stmts <- body
      segments <- splitAtBarriers(stmts, agreeing(prepared, defs)).toRight(
        "a barrier sits under a lane-varying construct"
      )
      classes <- classify(prepared, defs, units(segments).toVector, pinned(prepared.body))
    } yield {
      val access = Access(prepared, classes)
      def annotate(s: p.Stmt, notes: List[Note]): p.Stmt = notes.foldRight(s) { case ((pos, comment), inner) =>
        p.Stmt.Annotated(inner, pos, comment)
      }
      def emit(segments: List[Segment]): List[p.Stmt] = segments.map {
        case Segment.Run(runStmts) =>
          val scope = access.scope(runStmts)
          p.Stmt.ForRange(
            Lid,
            u32(0),
            sel(Lanes),
            u32(1),
            scope.prelude ::: access.slots(scope) ::: runStmts.flatMap(access.statement(_, scope))
          )
        case Segment.If(c, t, f, notes) => annotate(p.Stmt.Cond(access.control(c), emit(t), emit(f)), notes)
        case Segment.Loop(c, b, notes)  => annotate(p.Stmt.While(access.control(c), emit(b)), notes)
        case Segment.Range(i, lb, ub, st, b, notes) =>
          annotate(p.Stmt.ForRange(i, access.control(lb), access.control(ub), access.control(st), emit(b)), notes)
      }
      val setup = access.shared ::: (if (access.perLane.isEmpty) Nil else access.state(Nil)._1)
      GroupRegions.Lowered(
        prepared.prologue,
        setup ::: emit(segments) ::: List(p.Stmt.Return(alias(p.Term.Unit0Const))),
        classes.wrappers,
        runs(segments)
      )
    }
  }
}
