package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*

private object Barriers {

  def isBarrier(op: p.Spec): Boolean = op match {
    case p.Spec.GpuBarrierGlobal | p.Spec.GpuBarrierLocal | p.Spec.GpuBarrierAll => true
    case _                                                                       => false
  }

  def hasBarrier(s: p.Stmt): Boolean =
    s.collectFirst_[p.Expr] { case p.Expr.SpecOp(op) if isBarrier(op) => op }.isDefined
}
