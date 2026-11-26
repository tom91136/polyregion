package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}

object CellEligibility {

  def fieldsOf(owner: p.Sym, fields: List[p.Named], readOnly: Set[String]): Set[(p.Sym, String)] =
    fields.filterNot(f => readOnly(f.symbol)).map(f => owner -> f.symbol).toSet

  def needsCells(tpe: p.Type, defs: Map[p.Sym, p.StructDef], mutable: Set[(p.Sym, String)]): Boolean = {
    def loop(t: p.Type, seen: Set[p.Sym]): Boolean = t match {
      case p.Type.Struct(name, _) if !seen(name) =>
        val members = defs.get(name).fold(List.empty[p.Named])(_.members)
        members.exists(m => mutable(name -> m.symbol) || loop(m.tpe, seen + name))
      case p.Type.Arr(comp, _, _) => loop(comp, seen)
      case _                      => false
    }
    loop(tpe, Set.empty)
  }
}
