package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}
import PassTest.*

class CellEligibilitySuite extends munit.FunSuite {

  private val i32                             = p.Type.IntS32
  private def st(name: String): p.Type.Struct = p.Type.Struct(sym(name), Nil)

  private val mutable   = st("Mutable")
  private val immutable = st("Immutable")
  private val inner     = st("Inner")
  private val outer     = st("Outer")

  private val defs = List(
    p.StructDef(mutable.name, Nil, List(named("x", i32)), Nil),
    p.StructDef(immutable.name, Nil, List(named("y", i32)), Nil),
    p.StructDef(inner.name, Nil, List(named("z", i32)), Nil),
    p.StructDef(outer.name, Nil, List(named("inner", inner), named("tag", i32)), Nil)
  ).map(d => d.name -> d).toMap

  private val mutableFields =
    CellEligibility.fieldsOf(mutable.name, defs(mutable.name).members, Set.empty) ++
      CellEligibility.fieldsOf(inner.name, defs(inner.name).members, Set.empty) ++
      CellEligibility.fieldsOf(outer.name, defs(outer.name).members, Set("tag"))

  test("a struct with a non-final field needs cells") {
    assertEquals(CellEligibility.needsCells(mutable, defs, mutableFields), true)
  }

  test("an all-final struct stays packed by value") {
    val fields = CellEligibility.fieldsOf(immutable.name, defs(immutable.name).members, Set("y"))
    assertEquals(CellEligibility.needsCells(immutable, defs, fields ++ mutableFields), false)
  }

  test("a by-value nested mutable field makes the outer element need cells") {
    assertEquals(CellEligibility.needsCells(outer, defs, mutableFields), true)
  }
}
