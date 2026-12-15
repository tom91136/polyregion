package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}
import PassTest.*
import PluginEntry.NoopLog

class AddressAliasStabilitySuite extends munit.FunSuite {

  private val i32                  = p.Type.IntS32
  private val global               = p.Type.Space.Global
  private val priv                 = p.Type.Space.Private
  private val point                = p.Type.Struct(sym("Point"), Nil)
  private val i                    = named("i", i32)
  private def iTerm: p.Term.Select = selectT(i)

  private def canonical(body: List[p.Stmt]): List[p.Stmt] =
    PartialEval(canonicaliseAddresses = true)(PassTest.program(entry(body = body)), NoopLog).entry.required.body

  private def declares(name: p.Named, stmts: List[p.Stmt]): Boolean =
    stmts.exists { case p.Stmt.Var(n, _, _) => n == name; case _ => false }

  test("field alias keeps its address when the index term is reassigned (java object element shape)") {
    val pts  = named("pts", p.Type.Ptr(point, global))
    val ref  = named("ref", p.Type.Ptr(point, priv))
    val path = p.Term.Select(pts, List(p.PathStep.IndexDyn(iTerm)), point)
    val body = List(
      p.Stmt.Var(ref, Some(p.Expr.RefTo(path, None, point, priv, p.Region.Rooted(pts)))),
      p.Stmt.Mut(iTerm, p.Expr.Alias(p.Term.IntS32Const(1))),
      p.Stmt.Return(p.Expr.Alias(p.Term.Select(ref, List(p.PathStep.Deref, p.PathStep.Field("x")), i32)))
    )
    val out = canonical(body)
    assert(declares(ref, out), out.map(_.repr).mkString("\n"))
    out.collectFirst { case p.Stmt.Return(p.Expr.Alias(t)) => t } match {
      case Some(p.Term.Select(_, _, _)) => ()
      case _                            => fail(out.map(_.repr).mkString("\n"))
    }
  }

  test("array-field alias keeps its address when the index term is reassigned (cpp &s.arr[i] shape)") {
    val s   = named("s", p.Type.Struct(sym("S"), Nil))
    val arr = p.Type.Arr(i32, 8, global)
    val ref = named("ref", p.Type.Ptr(i32, priv))
    val body = List(
      p.Stmt.Var(
        ref,
        Some(
          p.Expr.RefTo(p.Term.Select(s, List(p.PathStep.Field("arr")), arr), Some(iTerm), i32, priv, p.Region.Opaque)
        )
      ),
      p.Stmt.Mut(iTerm, p.Expr.Alias(p.Term.IntS32Const(3))),
      p.Stmt.Return(p.Expr.Index(selectT(ref), p.Term.IntS64Const(0), i32))
    )
    val out = canonical(body)
    assert(declares(ref, out), out.map(_.repr).mkString("\n"))
  }
}
