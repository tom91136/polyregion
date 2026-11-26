package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}

object CellCanonicalise {

  private def isCell(s: p.PathStep): Boolean = s match {
    case p.PathStep.Field(name) => name == CellPointer.SlotField
    case _                      => false
  }

  def receivers(program: p.Program): p.Program =
    program.copy(entry = program.entry.map(receivers), functions = program.functions.map(receivers))

  private def receivers(f: p.Function): p.Function = {
    val fresh = Binders.freshNamer(f, "_cell_")
    val body = Binders.mapStmts(f.body) {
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
        case Some(sel @ p.Term.Select(_, steps, tpe))
            if steps.lastOption.exists(isCell) && tpe.isInstanceOf[p.Type.Ptr] =>
          val ptr = fresh(tpe)
          val pre = p.Stmt.Var(ptr, Some(p.Expr.Alias(sel)), false) :: Nil
          (pre, ivk.copy(receiver = Some(p.Term.Select(ptr, Nil, tpe))))
        case _ => (Nil, e)
      }
    case _ => (Nil, e)
  }
}
