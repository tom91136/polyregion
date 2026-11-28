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
          val ptrMembers = d.members.collect {
            case m if m.tpe.isInstanceOf[p.Type.Ptr] && {
                  val c = m.tpe.asInstanceOf[p.Type.Ptr].comp
                  !c.isInstanceOf[p.Type.Struct] && !c.isInstanceOf[p.Type.Ptr]
                } =>
              m.symbol
          }.toSet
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

    private def captureStructs(f: p.Function): Set[p.Sym] =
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
      }.toSet

    private val thisStructs: Set[p.Sym] = (program.entry.toList ++ program.functions).flatMap(captureStructs).toSet

    private val structOf: Map[String, p.Sym] = entryCaptures.flatMap { n =>
      n.tpe match {
        case p.Type.Ptr(p.Type.Struct(s, _), _) => Some(n.symbol -> s)
        case s: p.Type.Struct                   => Some(n.symbol -> s.name)
        case _                                  => None
      }
    }.toMap

    private var currentStructs: Set[p.Sym] = Set.empty

    private val written = mutable.Map.empty[p.Sym, mutable.Set[String]]
    private val aliases = mutable.Map.empty[(p.Sym, String), mutable.Set[(p.Sym, String)]]
    private val locals  = mutable.Map.empty[(p.Sym, String), mutable.Set[(p.Sym, String)]]

    private val summaries              = mutable.Map.empty[p.Sym, Set[Int]]
    private val ReceiverIndex          = -1
    private var currentFunction: p.Sym = p.Sym(List(p.Conventions.EntryName))

    private def paramIndex(name: String, params: Map[String, Int]): Option[Int] =
      if name == p.Conventions.ThisReceiver || name == p.Conventions.CaptureArg then Some(ReceiverIndex)
      else params.get(name)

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
            def markNames(ns: Set[String]): Unit = ns.foreach(n => paramIndex(n, params).foreach(out += _))
            def walk(s: p.Stmt): Unit = s match {
              case p.Stmt.Var(n, expr, _) =>
                expr.foreach(e =>
                  e match {
                    case p.Expr.Invoke(p.Type.FnRef(callee), _, recv, args, _) =>
                      val calleeWrites = functionSummary(callee, visiting + name)
                      if calleeWrites.contains(ReceiverIndex) then
                        recv.foreach(r =>
                          if (rootNames(r).exists(paramIndex(_, params).contains(ReceiverIndex))) out += ReceiverIndex
                        )
                      args.zipWithIndex.foreach { case (a, i) =>
                        if calleeWrites.contains(i) then rootNames(a).flatMap(paramIndex(_, params)).foreach(out += _)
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

    private def ownerOf(tpe: p.Type): Set[p.Sym] = tpe match {
      case p.Type.Struct(s, _)                   => Set(s)
      case p.Type.Ptr(p.Type.Struct(s, _), _)    => Set(s)
      case p.Type.Arr(p.Type.Struct(s, _), _, _) => Set(s)
      case _                                     => Set.empty
    }

    private def pathRoots(owners: Set[p.Sym], steps: List[p.PathStep]): Set[(p.Sym, String)] = {
      var current = owners
      var result  = Set.empty[(p.Sym, String)]
      steps.foreach {
        case p.PathStep.Field(name) =>
          result ++= current.map(s => s -> name)
          current = current.flatMap { s =>
            structDefs.get(s).toSet.flatMap(_.members.find(_.symbol == name)).flatMap(m => ownerOf(m.tpe))
          }
        case p.PathStep.Deref | p.PathStep.Index(_) | p.PathStep.IndexDyn(_) => ()
      }
      result
    }

    private def roots(t: p.Term): Set[(p.Sym, String)] = t match {
      case p.Term.Select(root, steps, _) =>
        val base: Set[(p.Sym, String)] = locals.getOrElse((currentFunction, root.symbol), mutable.Set.empty).toSet
        if (base.nonEmpty) {
          if (steps.isEmpty) base
          else {
            val owners: Set[p.Sym] = base.flatMap { case (s, f) =>
              structDefs.get(s).toSet.flatMap(_.members.find(_.symbol == f)).flatMap(m => ownerOf(m.tpe))
            }.toSet
            base ++ pathRoots(owners, steps)
          }
        } else {
          val owners =
            if root.symbol == p.Conventions.ThisReceiver || root.symbol == p.Conventions.CaptureArg then currentStructs
            else structOf.get(root.symbol).toSet
          pathRoots(owners, steps)
        }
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

    private def mark(rs: Set[(p.Sym, String)], why: String = "write"): Unit = {
      val pending = mutable.Queue.from(rs)
      val seen    = mutable.Set.empty[(p.Sym, String)]
      while (pending.nonEmpty) {
        val key = pending.dequeue()
        if (seen.add(key)) {
          written.getOrElseUpdate(key._1, mutable.Set.empty) += key._2
          pending.enqueueAll(aliases.getOrElse(key, mutable.Set.empty))
        }
      }
    }

    private def alias(a: Set[(p.Sym, String)], b: Set[(p.Sym, String)]): Unit =
      for {
        x <- a
        y <- b
      } {
        aliases.getOrElseUpdate(x, mutable.Set.empty) += y
        aliases.getOrElseUpdate(y, mutable.Set.empty) += x
      }

    private val structDefs = program.defs.map(d => d.name -> d).toMap

    private def markUnknownPointers(): Unit =
      mark(currentStructs.flatMap { s =>
        structDefs.get(s).toSet.flatMap(_.members.collect { case m if m.tpe.isInstanceOf[p.Type.Ptr] => (s, m.symbol) })
      })

    private def pointerFields(tpe: p.Type, seen: Set[p.Sym] = Set.empty): Set[(p.Sym, String)] = tpe match {
      case p.Type.Struct(s, _) if !seen(s) =>
        structDefs.get(s).toSet.flatMap { d =>
          d.members.flatMap { m =>
            m.tpe match {
              case _: p.Type.Ptr         => Set(s -> m.symbol)
              case nested: p.Type.Struct => pointerFields(nested, seen + s)
              case _                     => Set.empty
            }
          }
        }
      case _ => Set.empty
    }

    private def markOver(e: p.Term, rs: Set[(p.Sym, String)]): Unit =
      if rs.isEmpty && (e.tpe.isInstanceOf[p.Type.Ptr] || e.tpe.isInstanceOf[p.Type.Struct]) then markUnknownPointers()
      else mark(rs)

    private def hasWrite(s: p.Stmt): Boolean = s match {
      case _: p.Stmt.Mut | _: p.Stmt.Update => true
      case p.Stmt.Cond(_, t, f)             => (t ++ f).exists(hasWrite)
      case p.Stmt.While(_, b)               => b.exists(hasWrite)
      case p.Stmt.ForRange(_, _, _, _, b)   => b.exists(hasWrite)
      case p.Stmt.Annotated(inner, _, _)    => hasWrite(inner)
      case p.Stmt.Try(b, hs, fin) => b.exists(hasWrite) || hs.exists(_.body.exists(hasWrite)) || fin.exists(hasWrite)
      case _                      => false
    }

    private def opaqueWrite(e: p.Expr): Unit = e match {
      case p.Expr.Invoke(p.Type.FnRef(callee), _, recv, args, _) =>
        if (!functions.contains(callee)) (recv ++ args).foreach(a => markOver(a, roots(a)))
        else if (functions(callee).body.exists(hasWrite)) (recv ++ args).foreach(a => markOver(a, roots(a)))
        else {
          val indices = functionSummary(callee, Set.empty)
          if (indices.contains(ReceiverIndex)) recv.foreach(r => markOver(r, roots(r)))
          args.zipWithIndex.foreach { case (a, i) => if (indices.contains(i)) markOver(a, roots(a)) }
        }
      case p.Expr.Invoke(_, _, recv, args, _) =>
        (recv ++ args).foreach(a => markOver(a, roots(a)))
      case p.Expr.ForeignCall(_, args, _) => args.foreach(a => markOver(a, roots(a)))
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
        locals((currentFunction, n.symbol)) = mutable.Set.empty[(p.Sym, String)] ++ expr.toList.flatMap(rootsOf)
      case p.Stmt.Mut(target, value) =>
        opaqueWrite(value)
        val through = target.steps.exists {
          case p.PathStep.Deref | p.PathStep.Index(_) | p.PathStep.IndexDyn(_) => true
          case _                                                               => false
        }
        val rs = roots(target)
        val vs = rootsOf(value)
        if (rs.isEmpty && target.root.tpe.isInstanceOf[p.Type.Ptr]) markUnknownPointers()
        if (through) mark(rs, "mut")
        else if (target.tpe.isInstanceOf[p.Type.Ptr] && vs.isEmpty) markUnknownPointers()
        else if (target.tpe.isInstanceOf[p.Type.Struct] && vs.isEmpty) mark(rs ++ pointerFields(target.tpe))
        if (
          target.steps.isEmpty && target.root.symbol != p.Conventions.ThisReceiver && target.root.symbol != p.Conventions.CaptureArg
        )
          locals((currentFunction, target.root.symbol)) = mutable.Set.from(vs)
        alias(rs, vs)
      case p.Stmt.Update(lhs, idx, value) =>
        val rs = roots(lhs) ++ roots(idx) ++ roots(value)
        if (rs.isEmpty && lhs.root.tpe.isInstanceOf[p.Type.Ptr]) markUnknownPointers()
        mark(rs, "update")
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
      functions.values.toList.foreach { f =>
        currentFunction = f.decl.name
        currentStructs = captureStructs(f)
        f.body.foreach(stmt)
      }
      thisStructs.foreach(s => written.getOrElseUpdate(s, mutable.Set.empty))
      written.view.mapValues(_.toSet).toMap
    }
  }

  def written(program: p.Program): Map[p.Sym, Set[String]] = new Analysis(program).result
}
