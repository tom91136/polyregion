package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *, given}

import scala.collection.mutable

final case class WriteSetAnalysis() extends ProgramPass derives PassArgCodec {

  override def phase: p.Pass.Phase = p.Pass.Phase.PostMono

  def apply(program: p.Program, log: Log): p.Program = {
    val written = WriteSetAnalysis.written(program)
    program.copy(defs = program.defs.map { d =>
      written.get(d.name) match {
        case Some(ws) =>
          val ptrMembers = d.members.collect { case m if m.tpe.isInstanceOf[p.Type.Ptr] => m.symbol }.toSet
          d.copy(readOnlyMembers = d.readOnlyMembers.toSet.union(ptrMembers.diff(ws)).toList.sorted)
        case None => d
      }
    })
  }
}

object WriteSetAnalysis {

  private final class Analysis(program: p.Program) {

    private val functions = (program.entry.toList ++ program.functions).map(f => f.decl.name -> f).toMap
    private val entryCaptures =
      program.entry.toList.flatMap(f => f.args ++ f.termCaptures ++ f.moduleCaptures).map(_.named).toSet

    private val thisStructs: Set[p.Sym] = (program.entry.toList ++ program.functions).flatMap { f =>
      (f.receiver.toList ++ f.args ++ f.termCaptures ++ f.moduleCaptures).flatMap { a =>
        a.named.tpe match {
          case p.Type.Ptr(p.Type.Struct(s, _), _)
              if a.named.symbol == p.Conventions.ThisReceiver || a.named.symbol == p.Conventions.CaptureArg =>
            List(s)
          case s: p.Type.Struct
              if a.named.symbol == p.Conventions.ThisReceiver || a.named.symbol == p.Conventions.CaptureArg =>
            List(s.name)
          case _ => Nil
        }
      }
    }.toSet

    private val structOf: Map[String, p.Sym] = entryCaptures.flatMap { n =>
      n.tpe match {
        case p.Type.Ptr(p.Type.Struct(s, _), _) => Some(n.symbol -> s)
        case s: p.Type.Struct                   => Some(n.symbol -> s.name)
        case _                                  => None
      }
    }.toMap ++ thisStructs.map(s => p.Conventions.ThisReceiver -> s)

    private val written = mutable.Map.empty[p.Sym, mutable.Set[String]]
    private val aliases = mutable.Map.empty[(p.Sym, String), mutable.Set[(p.Sym, String)]]
    private val locals  = mutable.Map.empty[(String, String), mutable.Set[(p.Sym, String)]]

    private val summaries = mutable.Map.empty[p.Sym, Set[Int]]

    private def rootNames(t: p.Term): Set[String] = t match {
      case p.Term.Select(root, steps, _) =>
        steps.headOption.collect { case p.PathStep.Field(name) => name }.toSet + root.symbol
      case _ => Set.empty
    }

    private def exprRoots(e: p.Expr): Set[String] = e match {
      case p.Expr.Alias(t)                    => rootNames(t)
      case p.Expr.Cast(t, _)                  => rootNames(t)
      case p.Expr.BitCast(t, _)               => rootNames(t)
      case p.Expr.Index(t, _, _)              => rootNames(t)
      case p.Expr.RefTo(t, _, _, _, _)        => rootNames(t)
      case p.Expr.IntrOp(op)                  => op.terms.flatMap(rootNames).toSet
      case p.Expr.MathOp(op)                  => op.terms.flatMap(rootNames).toSet
      case p.Expr.SpecOp(op)                  => op.terms.flatMap(rootNames).toSet
      case p.Expr.Invoke(_, _, recv, args, _) => recv.toList.flatMap(rootNames).toSet ++ args.flatMap(rootNames).toSet
      case p.Expr.ForeignCall(_, args, _)     => args.flatMap(rootNames).toSet
      case _                                  => Set.empty
    }

    private def functionSummary(name: p.Sym, visiting: Set[p.Sym]): Set[Int] = summaries.getOrElseUpdate(
      name,
      if (visiting(name)) Set.empty
      else
        functions.get(name) match {
          case None => Set.empty
          case Some(f) =>
            val params                           = f.args.zipWithIndex.map { case (a, i) => a.named.symbol -> i }.toMap
            val out                              = mutable.Set.empty[Int]
            def markNames(ns: Set[String]): Unit = ns.foreach(n => params.get(n).foreach(out += _))
            def walk(s: p.Stmt): Unit = s match {
              case p.Stmt.Var(n, expr, _) =>
                expr.foreach(e =>
                  e match {
                    case p.Expr.Invoke(p.Type.FnRef(callee), _, recv, args, _) =>
                      recv.foreach(r => if (rootNames(r).exists(params.contains)) out += 0)
                      args.zipWithIndex.foreach { case (a, i) =>
                        if (rootNames(a).exists(params.contains))
                          functionSummary(callee, visiting + name).foreach(idx => out += (idx + i))
                      }
                    case _ => ()
                  }
                )
              case p.Stmt.Mut(t, v)                  => markNames(rootNames(t) ++ exprRoots(v))
              case p.Stmt.Update(t, i, v)            => markNames(rootNames(t) ++ rootNames(i) ++ rootNames(v))
              case p.Stmt.Cond(_, t, f)              => t.foreach(walk); f.foreach(walk)
              case p.Stmt.While(_, body)             => body.foreach(walk)
              case p.Stmt.ForRange(_, _, _, _, body) => body.foreach(walk)
              case p.Stmt.Annotated(inner, _, _)     => walk(inner)
              case p.Stmt.Try(body, hs, fin) => body.foreach(walk); hs.foreach(_.body.foreach(walk)); fin.foreach(walk)
              case p.Stmt.Return(_)          => ()
              case _                         => ()
            }
            f.body.foreach(walk)
            out.toSet
        }
    )

    private def roots(t: p.Term): Set[(p.Sym, String)] = t match {
      case p.Term.Select(root, steps, _) =>
        val base = locals.getOrElse(("entry", root.symbol), Set.empty[(p.Sym, String)])
        val direct = structOf
          .get(root.symbol)
          .flatMap { s =>
            steps.headOption.collect { case p.PathStep.Field(name) => (s, name) }
          }
          .toSet
        if (base.nonEmpty) base.toSet else direct
      case _ => Set.empty
    }

    private def rootsOf(e: p.Expr): Set[(p.Sym, String)] = e match {
      case p.Expr.Alias(t)                    => roots(t)
      case p.Expr.Cast(t, _)                  => roots(t)
      case p.Expr.BitCast(t, _)               => roots(t)
      case p.Expr.Index(t, _, _)              => roots(t)
      case p.Expr.RefTo(t, _, _, _, _)        => roots(t)
      case p.Expr.IntrOp(op)                  => op.terms.flatMap(roots).toSet
      case p.Expr.MathOp(op)                  => op.terms.flatMap(roots).toSet
      case p.Expr.SpecOp(op)                  => op.terms.flatMap(roots).toSet
      case p.Expr.Invoke(_, _, recv, args, _) => recv.toList.flatMap(roots).toSet ++ args.flatMap(roots).toSet
      case p.Expr.ForeignCall(_, args, _)     => args.flatMap(roots).toSet
      case _                                  => Set.empty
    }

    private def mark(rs: Set[(p.Sym, String)], why: String = "write"): Unit = rs.foreach { key =>
      val closure = aliases.getOrElse(key, mutable.Set.empty[(p.Sym, String)]).toSet + key
      closure.foreach { case (s, m) => written.getOrElseUpdate(s, mutable.Set.empty) += m }
    }

    private def alias(a: Set[(p.Sym, String)], b: Set[(p.Sym, String)]): Unit =
      for {
        x <- a
        y <- b
      } {
        aliases.getOrElseUpdate(x, mutable.Set.empty) += y
        aliases.getOrElseUpdate(y, mutable.Set.empty) += x
      }

    private def opaqueWrite(e: p.Expr): Unit = e match {
      case p.Expr.Invoke(p.Type.FnRef(callee), _, recv, args, _) =>
        if (!functions.contains(callee)) mark(recv.toList.flatMap(roots).toSet ++ args.flatMap(roots).toSet, "opaque")
        else {
          val indices = functionSummary(callee, Set.empty)
          if (indices.contains(0)) recv.foreach(r => mark(roots(r), "callee"))
          args.zipWithIndex.foreach { case (a, i) => if (indices.contains(i + 1)) mark(roots(a), "callee") }
        }
      case p.Expr.Invoke(_, _, recv, args, _) =>
        mark(recv.toList.flatMap(roots).toSet ++ args.flatMap(roots).toSet, "opaque")
      case p.Expr.ForeignCall(_, args, _) => mark(args.flatMap(roots).toSet, "foreign")
      case p.Expr.SpecOp(op) =>
        op match {
          case _: p.Spec.GpuAtomicRMW | _: p.Spec.GpuAtomicCAS | _: p.Spec.GpuVolatileStore =>
            mark(op.terms.flatMap(roots).toSet, "atomic")
          case p.Spec.RemoteMemcpy(_, dst, _, _, _) => mark(roots(dst), "memcpy")
          case _                                    => ()
        }
      case _ => ()
    }

    private def stmt(s: p.Stmt): Unit = s match {
      case p.Stmt.Var(n, expr, _) =>
        expr.foreach(opaqueWrite)
        locals(("entry", n.symbol)) = mutable.Set.empty[(p.Sym, String)] ++ expr.toList.flatMap(rootsOf)
      case p.Stmt.Mut(target, value) =>
        opaqueWrite(value)
        val through = target.steps.exists {
          case p.PathStep.Deref | p.PathStep.Index(_) | p.PathStep.IndexDyn(_) => true
          case _                                                               => false
        }
        if (through) mark(roots(target), "mut")
        alias(roots(target), rootsOf(value))
      case p.Stmt.Update(lhs, idx, value) =>
        mark(roots(lhs) ++ roots(idx) ++ roots(value), "update")
        alias(roots(lhs), roots(value))
      case p.Stmt.Cond(_, t, f)              => t.foreach(stmt); f.foreach(stmt)
      case p.Stmt.While(_, body)             => body.foreach(stmt)
      case p.Stmt.ForRange(_, _, _, _, body) => body.foreach(stmt)
      case p.Stmt.Annotated(inner, _, _)     => stmt(inner)
      case p.Stmt.Try(body, hs, fin)         => body.foreach(stmt); hs.foreach(_.body.foreach(stmt)); fin.foreach(stmt)
      case p.Stmt.Return(value)              => opaqueWrite(value)
      case p.Stmt.Raise(value, _, cleanup)   => cleanup.foreach(stmt); mark(roots(value), "raise")
      case _                                 => ()
    }

    def result: Map[p.Sym, Set[String]] = {
      functions.values.toList.foreach(f => f.body.foreach(stmt))
      thisStructs.foreach(s => written.getOrElseUpdate(s, mutable.Set.empty))
      written.view.mapValues(_.toSet).toMap
    }
  }

  def written(program: p.Program): Map[p.Sym, Set[String]] = new Analysis(program).result
}
