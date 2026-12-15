package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}

private object TypeShape {

  @SuppressWarnings(Array("scalafix:BannedSyntax.no-iterator"))
  private def leaves(t: p.Type, struct: p.Type.Struct => Option[List[p.Type]], seen: Set[p.Sym]): Iterator[p.Type] =
    t match {
      case ptr: p.Type.Ptr     => Iterator.single(ptr)
      case p.Type.Arr(c, _, _) => leaves(c, struct, seen)
      case s: p.Type.Struct =>
        if (seen(s.name)) Iterator.empty
        else struct(s).iterator.flatten.flatMap(leaves(_, struct, seen + s.name))
      case other => Iterator.single(other)
    }

  def hasPointer(t: p.Type, struct: p.Type.Struct => Option[List[p.Type]], seen: Set[p.Sym]): Boolean =
    leaves(t, struct, seen).exists(_.isPtr)

  def pointerLeaves(
      t: p.Type,
      struct: p.Type.Struct => Option[List[p.Type]],
      seen: Set[p.Sym]
  ): List[p.Type.Ptr] = leaves(t, struct, seen).collect { case ptr: p.Type.Ptr => ptr }.toList
}
