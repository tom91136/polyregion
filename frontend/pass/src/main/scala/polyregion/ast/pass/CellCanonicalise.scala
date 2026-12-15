package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}

// XXX keep this header when editing the pass: update it, do not remove it
// binds a receiver read through a cell slot to a pointer var, so later passes see a plain rooted pointer
// examples:
//   y = xs.data[i].#cell.f(a)  ->  c = xs.data[i].#cell; y = c.f(a)
// edge cases:
//   receiver without a trailing `#cell` step  ->  left alone
//   slot passed as an argument                ->  left alone, only receivers are rewritten
object CellCanonicalise {

  def receivers(program: p.Program): p.Program =
    program.copy(entry = program.entry.map(receivers(_)), functions = program.functions.map(receivers(_)))

  private def receivers(f: p.Function): p.Function = {
    val fresh = StmtBinders.freshNamer(f, "_cell_")
    val body = StmtBinders.mapStmts(f.body) {
      case p.Stmt.Var(name, Some(e), mutable) =>
        val (pre, e1) = invoke(e, fresh)
        pre ::: List(p.Stmt.Var(name, Some(e1), mutable))
      case p.Stmt.Mut(lhs, e) =>
        val (pre, e1) = invoke(e, fresh)
        pre ::: List(p.Stmt.Mut(lhs, e1))
      case p.Stmt.Return(e) =>
        val (pre, e1) = invoke(e, fresh)
        pre ::: List(p.Stmt.Return(e1))
      case other => List(other)
    }
    f.copy(body = body)
  }

  private def invoke(e: p.Expr, fresh: p.Type => p.Named): (List[p.Stmt], p.Expr) = e match {
    case ivk: p.Expr.Invoke =>
      ivk.receiver match {
        case Some(sel @ p.Term.Select(_, steps, tpe)) if steps.lastOption.contains(CellPointer.Marker) && tpe.isPtr =>
          val ptr = fresh(tpe)
          val pre = p.Stmt.Var(ptr, Some(p.Expr.Alias(sel))) :: Nil
          (pre, ivk.copy(receiver = Some(p.Term.Select(ptr, Nil, tpe))))
        case _ => (Nil, e)
      }
    case _ => (Nil, e)
  }
}
