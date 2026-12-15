package polyregion.ast.pass

import polyregion.ast.PolyAST as p

class BindersSuite extends munit.FunSuite {

  private val i32           = p.Type.IntS32
  private val x: p.Type.Var = p.Type.Var("x")
  private val shadowed      = p.Type.Exec(List(x), List[p.Type](x), x)

  test("instantiate leaves a variable bound by an enclosing Exec") {
    assertEquals(Binders.instantiate(shadowed, Map("x" -> i32)), shadowed)
  }

  test("instantiate substitutes a free variable inside Exec arguments") {
    val tpe = p.Type.Exec(List(x), List(p.Type.Var("y")), x)
    assertEquals(Binders.instantiate(tpe, Map("y" -> i32)), p.Type.Exec(List(x), List(i32), x))
  }

  test("resolve keeps a bound variable, rejects cycles and unresolved variables") {
    assertEquals(Binders.resolve(shadowed, Map("x" -> i32)), Right(shadowed))
    assertEquals(
      Binders.resolve(p.Type.Var("x"), Map("x" -> p.Type.Var("y"), "y" -> p.Type.Var("x"))),
      Left("cyclic reference to `x`")
    )
    assertEquals(Binders.resolve(p.Type.Var("z"), Map.empty), Left("unresolved type variable `z`"))
  }

  private def ptr(t: p.Type): p.Type.Ptr = p.Type.Ptr(t, p.Type.Space.Global)

  test("instantiateIn replaces each variable once") {
    val t = ptr(p.Type.Var("T"))
    assertEquals(Binders.instantiateIn[p.Type](t, Map("T" -> ptr(p.Type.Var("T")))), ptr(ptr(p.Type.Var("T"))))
  }

  test("instantiateIn substitutes simultaneously") {
    val t = p.Type.Struct(p.Sym("S"), List(ptr(p.Type.Var("A")), p.Type.Var("B")))
    assertEquals(
      Binders.instantiateIn[p.Type](t, Map("A" -> p.Type.Var("B"), "B" -> p.Type.Var("A"))),
      p.Type.Struct(p.Sym("S"), List(ptr(p.Type.Var("B")), p.Type.Var("A")))
    )
  }

  test("instantiateIn replaces free variables once through an Exec") {
    val t = p.Type.Exec(
      List(p.Type.Var("X")),
      List(ptr(p.Type.Var("T")), p.Type.Var("X")),
      ptr(p.Type.Var("T"))
    )
    assertEquals(
      Binders.instantiateIn[p.Type](t, Map("T" -> ptr(p.Type.Var("T")))),
      p.Type.Exec(
        List(p.Type.Var("X")),
        List(ptr(ptr(p.Type.Var("T"))), p.Type.Var("X")),
        ptr(ptr(p.Type.Var("T")))
      )
    )
  }

  test("substitute keeps an unresolved variable") {
    assertEquals(Binders.substitute(p.Type.Var("z"), Map.empty), p.Type.Var("z"))
  }
}
