package polyregion.ast

import polyregion.ast.PolyAST as p

object CellPointer {

  val Marker: p.PathStep = p.PathStep.Field(p.Conventions.CellSlotField)

  def apply(
      slots: p.Term.Select,
      index: p.Term,
      comp: p.Type
  ): p.Term.Select =
    p.Term.Select(
      slots.root,
      slots.steps ::: List(p.PathStep.IndexDyn(index), Marker),
      p.Type.Ptr(comp, p.Type.Space.Global)
    )
}
