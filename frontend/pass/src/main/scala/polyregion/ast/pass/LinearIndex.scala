package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}

private object LinearIndex {
  private val U32: p.Type = p.Type.IntU32

  private def mul(a: p.Term, b: p.Term): p.Expr = p.Expr.IntrOp(p.Intr.Mul(a, b, U32))
  private def add(a: p.Term, b: p.Term): p.Expr = p.Expr.IntrOp(p.Intr.Add(a, b, U32))

  def flatten(declare: (String, p.Expr) => p.Named)(
      x: p.Named,
      y: p.Named,
      z: p.Named,
      sx: p.Named,
      sy: p.Named
  ): p.Expr = {
    val syz  = declare("syz", mul(sel(sy), sel(z)))
    val yz   = declare("yz", add(sel(y), sel(syz)))
    val sxyz = declare("sxyz", mul(sel(sx), sel(yz)))
    add(sel(x), sel(sxyz))
  }

  def size(declare: (String, p.Expr) => p.Named)(sx: p.Named, sy: p.Named, sz: p.Named): p.Expr = {
    val sxsy = declare("sxsy", mul(sel(sx), sel(sy)))
    mul(sel(sxsy), sel(sz))
  }
}
