package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *, given}
import polyregion.ast.Traversal.*
import PassTest.*

class CellCanonicaliseSuite extends munit.FunSuite {

  private val i32                  = p.Type.IntS32
  private val global               = p.Type.Space.Global
  private val shape: p.Type.Struct = p.Type.Struct(sym("Shape"), Nil)

  private val slots = named("slots", p.Type.Ptr(p.Type.Ptr(shape, global), global))
  private val idx   = p.Term.IntS64Const(0)

  private def cellPtr: p.Term.Select = CellPointer(selectT(slots), idx, shape, global)

  private def invoke(recv: p.Term): p.Expr.Invoke =
    p.Expr.Invoke(p.Type.FnRef(sym("Shape", "area")), Nil, Some(recv), Nil, i32)

  private def fn(body: List[p.Stmt]): p.Function =
    entry(args = List(p.Arg(slots)), body = body)

  private val defs = List(p.StructDef(shape.name, Nil, List(named(p.Conventions.DispatchTag)), Nil))

  test("cell-pointer receiver becomes a pointer temp before devirtualisation") {
    val recv    = named("recv", p.Type.Ptr(shape, global))
    val before  = fn(List(p.Stmt.Var(recv, Some(invoke(cellPtr)), false)))
    val after   = CellCanonicalise.receivers(PassTest.program(before, Nil, defs)).entry.required.body
    val prelude = after.collectFirst { case p.Stmt.Var(n, Some(p.Expr.Alias(t: p.Term.Select)), false) => n -> t }
    assertEquals(
      prelude.map((n, t) => (n.tpe, t.steps)),
      Some(p.Type.Ptr(shape, global) -> List(p.PathStep.IndexDyn(idx), p.PathStep.Field(p.Conventions.CellSlotField)))
    )
    val expected: Option[Option[p.Term]] = Some(Some(p.Term.Select(prelude.get._1, Nil, p.Type.Ptr(shape, global))))
    assertEquals(
      after.collectFirst { case p.Stmt.Var(_, Some(ivk: p.Expr.Invoke), _) => ivk.receiver },
      expected
    )
  }

  test("devirtualisation reads the dispatch tag through the canonical cell pointer") {
    val recv = named("recv", p.Type.Ptr(shape, global))
    val candidates = Map(
      sym("Shape", "area") -> List(Devirtualise.Candidate(shape, sym("Shape", "areaImpl"), 1))
    )
    val input = PassTest.program(fn(List(p.Stmt.Var(recv, Some(invoke(cellPtr)), false))), Nil, defs)
    val out   = Devirtualise(candidates)(input, NoopLog).entry.required.body
    assert(out.exists {
      case p.Stmt.Var(n, Some(p.Expr.Alias(p.Term.Select(_, steps, _))), _) =>
        n.tpe == i32 && steps.lastOption.contains(p.PathStep.Field(p.Conventions.DispatchTag))
      case _ => false
    })
  }

  test("a receiver without a cell step is left alone") {
    val recv  = named("recv", p.Type.Ptr(shape, global))
    val plain = p.Term.Select(slots, List(p.PathStep.IndexDyn(idx)), p.Type.Ptr(shape, global))
    val body  = List(p.Stmt.Var(recv, Some(invoke(plain)), false))
    assertEquals(CellCanonicalise.receivers(PassTest.program(fn(body), Nil, defs)).entry.required.body, body)
  }

  private def pe(body: List[p.Stmt]): List[p.Stmt] =
    PartialEval(canonicaliseAddresses = true)(PassTest.program(fn(body), Nil, defs), NoopLog).entry.required.body

  test("cell-pointer alias gains a second rooted hop for field access") {
    val q = named("q", p.Type.Ptr(shape, global))
    val v = named("v", i32)
    val out = pe(
      List(
        p.Stmt.Var(q, Some(p.Expr.Alias(cellPtr)), false),
        p.Stmt.Var(v, Some(p.Expr.Alias(p.Term.Select(q, List(p.PathStep.Deref, p.PathStep.Field("x")), i32))), false),
        p.Stmt.Return(p.Expr.Alias(p.Term.Select(v, Nil, i32)))
      )
    )
    val expected: Option[p.Term] = Some(
      p.Term.Select(
        slots,
        List(
          p.PathStep.IndexDyn(idx),
          p.PathStep.Field(p.Conventions.CellSlotField),
          p.PathStep.Deref,
          p.PathStep.Field("x")
        ),
        i32
      )
    )
    assertEquals(
      out.collectFirst { case p.Stmt.Var(n, Some(p.Expr.Alias(t: p.Term.Select)), _) if n == v => t },
      expected
    )
    assert(!out.exists { case p.Stmt.Var(n, _, _) => n == q; case _ => false })
  }

  test("cell-pointer alias keeps the deref of a whole-value read") {
    val q = named("q", p.Type.Ptr(shape, global))
    val v = named("v", shape)
    val out = pe(
      List(
        p.Stmt.Var(q, Some(p.Expr.Alias(cellPtr)), false),
        p.Stmt.Var(v, Some(p.Expr.Alias(p.Term.Select(q, List(p.PathStep.Deref), shape))), false),
        p.Stmt.Return(p.Expr.Alias(selectT(v)))
      )
    )
    val expected = p.Term.Select(slots, cellPtr.steps :+ p.PathStep.Deref, shape)
    assert(
      fn(out).collectAll[p.Term].contains(expected),
      out.map(_.repr).mkString("\n")
    )
  }

  test("cell alias is kept when its index term is reassigned") {
    val i     = named("i", i32)
    val q     = named("q", p.Type.Ptr(shape, global))
    val v     = named("v", i32)
    val alias = CellPointer(selectT(slots), selectT(i), shape, global)
    val out = pe(
      List(
        p.Stmt.Var(q, Some(p.Expr.Alias(alias)), false),
        p.Stmt.Mut(selectT(i), p.Expr.Alias(p.Term.IntS32Const(1))),
        p.Stmt.Var(v, Some(p.Expr.Alias(p.Term.Select(q, List(p.PathStep.Deref, p.PathStep.Field("x")), i32))), false),
        p.Stmt.Return(p.Expr.Alias(selectT(v)))
      )
    )
    assert(
      out.exists { case p.Stmt.Var(n, Some(p.Expr.Alias(t)), _) => n == q && t == alias; case _ => false },
      out.map(_.repr).mkString("\n")
    )
    assert(
      out.exists {
        case p.Stmt.Var(n, Some(p.Expr.Alias(p.Term.Select(root, _, _))), _) => n == v && root == q
        case _                                                               => false
      },
      out.map(_.repr).mkString("\n")
    )
  }

  test("cell alias is kept when its root slot receives an Update") {
    val q                   = named("q", p.Type.Ptr(shape, global))
    val v                   = named("v", i32)
    val alias               = cellPtr
    val slot: p.Term.Select = p.Term.Select(slots, List(p.PathStep.IndexDyn(idx)), p.Type.Ptr(shape, global))
    val write = p.Stmt.Update(slot, p.Term.IntS64Const(0), p.Term.NullPtrConst(shape, global, p.Region.Opaque))
    val out = pe(
      List(
        p.Stmt.Var(q, Some(p.Expr.Alias(alias)), false),
        write,
        p.Stmt.Var(v, Some(p.Expr.Alias(p.Term.Select(q, List(p.PathStep.Deref, p.PathStep.Field("x")), i32))), false),
        p.Stmt.Return(p.Expr.Alias(selectT(v)))
      )
    )
    assert(
      out.exists { case p.Stmt.Var(n, Some(p.Expr.Alias(t)), _) => n == q && t == alias; case _ => false },
      out.map(_.repr).mkString("\n")
    )
  }
}
