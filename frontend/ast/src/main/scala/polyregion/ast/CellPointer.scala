package polyregion.ast

import polyregion.ast.PolyAST as p

object CellPointer {

  inline val SlotField = "#cell"

  def apply(root: p.Named, index: p.Term, comp: p.Type, space: p.Type.Space = p.Type.Space.Global): p.Term.Select =
    p.Term.Select(root, List(p.PathStep.IndexDyn(index), p.PathStep.Field(SlotField)), p.Type.Ptr(comp, space))

  def unapply(term: p.Term.Select): Option[(p.Named, p.Term, p.Type)] = term match {
    case p.Term.Select(root, List(p.PathStep.IndexDyn(index), p.PathStep.Field(SlotField)), p.Type.Ptr(comp, _)) =>
      Some(root, index, comp)
    case _ => None
  }
}
