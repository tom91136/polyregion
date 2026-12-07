package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}

private object IntLiteral {
  def isZero(t: p.Term): Option[Boolean] = t match {
    case p.Term.IntU8Const(v)  => Some(v == 0)
    case p.Term.IntU16Const(v) => Some(v == 0)
    case p.Term.IntU32Const(v) => Some(v == 0)
    case p.Term.IntU64Const(v) => Some(v == 0)
    case p.Term.IntS8Const(v)  => Some(v == 0)
    case p.Term.IntS16Const(v) => Some(v == 0)
    case p.Term.IntS32Const(v) => Some(v == 0)
    case p.Term.IntS64Const(v) => Some(v == 0)
    case _                     => None
  }
}
