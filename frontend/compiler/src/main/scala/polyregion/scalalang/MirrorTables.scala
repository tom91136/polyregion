package polyregion.scalalang

import polyregion.ast.PolyAST as p

case class MirrorTables(
    functions: Map[p.Signature, (p.Function, Set[p.StructDef])],
    structDefs: Map[p.Sym, p.StructDef]
)
