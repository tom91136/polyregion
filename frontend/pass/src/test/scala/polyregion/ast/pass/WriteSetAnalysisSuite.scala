package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}
import PassTest.*

class WriteSetAnalysisSuite extends munit.FunSuite {

  private val i32 = p.Type.IntS32
  private val g   = p.Type.Space.Global
  private val pi  = p.Type.Ptr(i32, g)

  private val capSym = sym("Cap")
  private val capT   = p.Type.Struct(capSym, Nil)
  private val capDef = p.StructDef(
    capSym,
    Nil,
    List(
      named("stored", pi),
      named("readonly", pi),
      named("alias", pi),
      named("aliasSource", pi),
      named("escaping", pi),
      named("value", i32)
    ),
    Nil
  )

  private val cap                                                = arg("cap", p.Type.Ptr(capT, g))
  private def field(name: String, t: p.Type = pi): p.Term.Select = fieldOf(cap.named)(name, t)
  private def int(v: Int): p.Term                                = p.Term.IntS32Const(v)
  private def read(t: p.Term): p.Expr                            = p.Expr.Alias(t)

  private val body: List[p.Stmt] = List(
    p.Stmt.Update(field("stored"), int(0), int(7)),
    p.Stmt.Var(named("r", pi), Some(read(field("readonly")))),
    p.Stmt.Mut(field("alias"), read(field("aliasSource"))),
    p.Stmt.Update(field("alias"), int(0), int(9)),
    p.Stmt.Var(named("e", p.Type.Unit0), Some(p.Expr.ForeignCall("opaque", List(field("escaping")), p.Type.Unit0))),
    p.Stmt.Var(named("v", i32), Some(read(field("value", i32)))),
    p.Stmt.Return(p.Expr.Alias(int(0)))
  )

  private val input = program(entry(args = List(cap), body = body), Nil, List(capDef))

  test("write set marks stored, aliased and escaping fields written") {
    val written = WriteSetAnalysis.written(input)
    assertEquals(written.getOrElse(capSym, Set.empty), Set("stored", "alias", "aliasSource", "escaping"))
  }

  test("pass marks never-stored fields read-only in the capture struct") {
    val out  = WriteSetAnalysis()(input, NoopLog)
    val defn = out.defs.find(_.name == capSym).get
    assertEquals(defn.readOnlyMembers.toSet, Set("readonly"))
  }

  test("a pointer copied into a local keeps its provenance") {
    val local = named("aliasLocal", pi)
    val withLocal = input.copy(entry = input.entry.map { f =>
      f.copy(body =
        p.Stmt.Var(local, Some(read(field("readonly")))) ::
          p.Stmt.Update(p.Term.Select(local, Nil, pi), int(0), int(3)) :: f.body
      )
    })
    val written = WriteSetAnalysis.written(withLocal)
    assertEquals(written.getOrElse(capSym, Set.empty).contains("readonly"), true)
  }

  test("a struct member holding a written pointer stays writeable") {
    val outerSym  = sym("Outer")
    val nestedSym = sym("Nested")
    val outerDef  = p.StructDef(outerSym, Nil, List(named("nested", p.Type.Struct(nestedSym, Nil))), Nil)
    val nestedDef = p.StructDef(nestedSym, Nil, List(named("data", pi)), Nil)
    val outerCap  = arg("outer", p.Type.Ptr(p.Type.Struct(outerSym, Nil), g))
    val nested: p.Term.Select =
      p.Term.Select(outerCap.named, List(p.PathStep.Field("nested"), p.PathStep.Field("data")), pi)
    val in = program(
      entry(args = List(outerCap), body = List(p.Stmt.Update(nested, int(0), int(1)))),
      Nil,
      List(outerDef, nestedDef)
    )
    val out = WriteSetAnalysis()(in, NoopLog)
    assertEquals(out.defs.find(_.name == outerSym).get.readOnlyMembers, Nil)
  }
}
