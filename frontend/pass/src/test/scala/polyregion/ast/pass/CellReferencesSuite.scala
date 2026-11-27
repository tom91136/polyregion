package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *, given}
import PassTest.*

class CellReferencesSuite extends munit.FunSuite {

  private val i32                   = p.Type.IntS32
  private val global                = p.Type.Space.Global
  private val elem: p.Type.Struct   = p.Type.Struct(sym("Elem"), Nil)
  private val bag: p.Type.Struct    = p.Type.Struct(sym("Bag"), Nil)
  private val holder: p.Type.Struct = p.Type.Struct(sym("Holder"), Nil)
  private val array                 = p.Type.Ptr(elem, global)
  private val elemPtr               = p.Type.Ptr(elem, global)
  private val zero                  = p.Term.IntS32Const(0)
  private val writable              = Set(elem.name)

  private val defs = List(
    p.StructDef(elem.name, Nil, List(named("x", i32)), Nil),
    p.StructDef(bag.name, Nil, List(named("length_", i32), named("data", array)), Nil),
    p.StructDef(holder.name, Nil, List(named("c", elem)), Nil)
  )

  private val bagArg    = arg("bag", p.Type.Ptr(bag, global))
  private val holderArg = arg("holder", p.Type.Ptr(holder, global))
  private val done      = p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
  private val t         = named("t", elemPtr)
  private val r         = named("r", elem)

  private def data: p.Term.Select = p.Term.Select(bagArg.named, List(p.PathStep.Field("data")), array)
  private def read: p.Expr.Index  = p.Expr.Index(data, zero, elem)
  private def fresh: p.Expr.Invoke =
    p.Expr.Invoke(p.Type.FnRef(sym("fresh")), Nil, None, Nil, elem)
  private def newArray: p.Expr.Invoke =
    p.Expr.Invoke(p.Type.FnRef(sym("newArray")), Nil, None, Nil, array)
  private def holderField: p.Term.Select =
    p.Term.Select(holderArg.named, List(p.PathStep.Field("c")), elem)

  private def refusal(body: List[p.Stmt], functions: List[p.Function] = Nil): String =
    CellReferences.apply(
      PassTest.program(entry(args = List(bagArg, holderArg), body = body), functions, defs),
      writable
    ) match {
      case Left(error) => error
      case Right(_)    => fail("expected a CellReferences refusal")
    }

  private def outsideCell: List[p.Stmt] = List(
    p.Stmt.Var(t, Some(read)),
    p.Stmt.Var(r, Some(fresh)),
    p.Stmt.Var(t, Some(p.Expr.Alias(selectT(r))))
  )

  test("a fresh value that may become shared cannot be stored into a slot") {
    val error = refusal(outsideCell :+ p.Stmt.Update(data, zero, selectT(r)) :+ done)
    assert(
      error.contains("unsupported store into a mutable-element collection"),
      error
    )
  }

  test("a shared object cannot be stored into a new array") {
    val arr = named("arr", array)
    val error = refusal(
      List(
        p.Stmt.Var(t, Some(read)),
        p.Stmt.Var(arr, Some(newArray)),
        p.Stmt.Update(selectT(arr), zero, selectT(t)),
        done
      )
    )
    assert(error.contains("unsupported store of a shared object into a new array"), error)
  }

  test("a shared object cannot be stored into a host-laid field") {
    val error = refusal(List(p.Stmt.Var(t, Some(read)), p.Stmt.Mut(holderField, p.Expr.Alias(selectT(t))), done))
    assert(error.contains("whose host layout holds it by value"), error)
  }

  test("a fresh object cannot flow into a result that may hold a shared object") {
    val param = arg("c", elem)
    val pick = fn(
      "pick",
      args = List(param),
      rtn = elem,
      body = List(
        p.Stmt.Cond(
          p.Term.IntS32Const(1),
          List(p.Stmt.Return(p.Expr.Alias(selectT(param.named)))),
          List(p.Stmt.Return(fresh))
        )
      )
    )
    val call  = p.Expr.Invoke(p.Type.FnRef(pick.decl.name), Nil, None, List(selectT(t)), elem)
    val error = refusal(List(p.Stmt.Var(t, Some(read)), p.Stmt.Var(r, Some(call)), done), List(pick))
    assert(error.contains("unsupported return of a new object where a shared object may be returned"), error)
  }

  test("a fresh object cannot be bound to a shared reference in a loop") {
    val v = named("v", elem)
    val error = refusal(
      List(
        p.Stmt.Var(v, Some(read)),
        p.Stmt.While(p.Term.IntS32Const(1), List(p.Stmt.Mut(selectT(v), fresh))),
        done
      )
    )
    assert(error.contains("unsupported binding of a new object to a shared reference inside a loop"), error)
  }

  test("a fresh object cannot be stored into a field that may hold a shared object") {
    val error = refusal(outsideCell :+ p.Stmt.Mut(holderField, p.Expr.Alias(selectT(r))) :+ done)
    assert(error.contains("unsupported store of a new object into a field which may hold a shared object"), error)
  }

  test("a reference which may point at a fresh object cannot be returned") {
    val param = arg("c", elem)
    val q     = named("q", elem)
    val pick = fn(
      "pick",
      args = List(param),
      rtn = elem,
      body = List(
        p.Stmt.Var(q, Some(p.Expr.Alias(selectT(param.named)))),
        p.Stmt.Mut(selectT(q), fresh),
        p.Stmt.Return(p.Expr.Alias(selectT(q)))
      )
    )
    val call  = p.Expr.Invoke(p.Type.FnRef(pick.decl.name), Nil, None, List(selectT(t)), elem)
    val error = refusal(List(p.Stmt.Var(t, Some(read)), p.Stmt.Var(named("x", elem), Some(call)), done), List(pick))
    assert(error.contains("unsupported return of a reference which may point at a new object"), error)
  }

  test("a new array cannot stand in for a collection of shared objects") {
    val error = refusal(List(p.Stmt.Var(t, Some(read)), p.Stmt.Var(t, Some(newArray)), done))
    assert(error.contains("unsupported use of a new array where a collection of shared objects is expected"), error)
  }
}
