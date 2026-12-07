package polyregion.ast

import polyregion.ast.PolyAST as p

private object LinkRewrites {
  private def shiftSize(size: p.Arg.SizeExpr, by: Int): p.Arg.SizeExpr = size match {
    case p.Arg.SizeExpr.Param(index)  => p.Arg.SizeExpr.Param(index + by)
    case value: p.Arg.SizeExpr.Const  => value
    case p.Arg.SizeExpr.Add(lhs, rhs) => p.Arg.SizeExpr.Add(shiftSize(lhs, by), shiftSize(rhs, by))
    case p.Arg.SizeExpr.Mul(lhs, rhs) => p.Arg.SizeExpr.Mul(shiftSize(lhs, by), shiftSize(rhs, by))
    case p.Arg.SizeExpr.Min(lhs, rhs) => p.Arg.SizeExpr.Min(shiftSize(lhs, by), shiftSize(rhs, by))
    case p.Arg.SizeExpr.Result(bound) => p.Arg.SizeExpr.Result(shiftSize(bound, by))
  }

  def shiftBoundary(boundary: Option[p.Arg.Boundary], by: Int): Option[p.Arg.Boundary] =
    boundary.map { value =>
      val extent = value.extent match {
        case p.Arg.Extent.Elements(size) => p.Arg.Extent.Elements(shiftSize(size, by))
        case p.Arg.Extent.Bytes(size)    => p.Arg.Extent.Bytes(shiftSize(size, by))
      }
      value.copy(extent = extent)
    }

  def renameTypes(
      functionNames: Map[p.Sym, p.Sym],
      definitionNames: Map[p.Sym, p.Sym]
  ): p.Type => p.Type = {
    case value @ p.Type.FnRef(name)        => functionNames.get(name).fold(value)(p.Type.FnRef(_))
    case value @ p.Type.Struct(name, args) => definitionNames.get(name).fold(value)(p.Type.Struct(_, args))
    case value                             => value
  }

  def renameFunction(names: Map[p.Sym, p.Sym], function: p.Function): p.Function =
    names.get(function.name).fold(function)(name => function.copy(decl = function.decl.copy(name = name)))

  def renameDefinition(names: Map[p.Sym, p.Sym], definition: p.StructDef): p.StructDef =
    names.get(definition.name).fold(definition)(name => definition.copy(name = name))
}
