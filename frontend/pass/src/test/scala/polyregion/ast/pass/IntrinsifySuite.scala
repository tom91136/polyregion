package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*
import PassTest.*
import PluginEntry.NoopLog

class IntrinsifySuite extends munit.FunSuite {

  private val intrinsicsTpe  = p.Type.Struct(sym("polyregion", "scalalang", "intrinsics$"), Nil)
  private val intrinsicsRecv = selectT(named("intrinsics$", intrinsicsTpe))

  private def call(op: String, args: List[p.Term], rtn: p.Type): p.Expr.Invoke =
    p.Expr.Invoke(p.Type.FnRef(sym("polyregion", "scalalang", "intrinsics$", op)), Nil, Some(intrinsicsRecv), args, rtn)

  test("Array.ofDim without a type argument is reported as an unsupported input") {
    val ofDim = p.Expr.Invoke(
      p.Type.FnRef(sym("scala", "Array$", "ofDim")),
      Nil,
      Some(selectT(named("Array$", p.Type.Struct(sym("scala", "Array$"), Nil)))),
      List(p.Term.IntS32Const(4)),
      p.Type.Ptr(p.Type.IntS32, p.Type.Space.Global)
    )
    val e  = entry(body = List(p.Stmt.Var(named("a", ofDim.tpe), Some(ofDim))))
    val ex = intercept[IllegalStateException](Intrinsify(program(e), NoopLog))
    assert(ex.getMessage.contains("Array.ofDim"), ex.getMessage)
  }

  test("intrinsics.sin(x) lowers to a MathOp(Sin)") {
    val xArg = arg("x", p.Type.Float32)
    val e = entry(
      args = List(xArg),
      body = List(p.Stmt.Var(named("r", p.Type.Float32), Some(call("sin", List(selectT(xArg.named)), p.Type.Float32))))
    )
    val out     = Intrinsify(program(e), NoopLog)
    val invokes = out.entry.body.flatMap(_.collectWhere[p.Expr] { case i: p.Expr.Invoke => i })
    assert(invokes.isEmpty, s"sin call should be lowered, got: ${invokes.map(_.repr)}")
    val maths = out.entry.body.flatMap(_.collectWhere[p.Expr] { case m: p.Expr.MathOp => m })
    assert(
      maths.map(_.op).collectFirst { case p.Math.Sin(x, _) => x }.nonEmpty,
      s"expected Math.Sin, got: ${maths.map(_.repr)}"
    )
  }

  test("intrinsics.gpuBarrierGlobal() lowers to a SpecOp") {
    val e = entry(body = List(p.Stmt.Var(named("u", p.Type.Unit0), Some(call("gpuBarrierGlobal", Nil, p.Type.Unit0)))))
    val out     = Intrinsify(program(e), NoopLog)
    val invokes = out.entry.body.flatMap(_.collectWhere[p.Expr] { case i: p.Expr.Invoke => i })
    assert(invokes.isEmpty, s"gpuBarrierGlobal should be lowered, got: ${invokes.map(_.repr)}")
    val specs = out.entry.body.flatMap(_.collectWhere[p.Expr] { case s: p.Expr.SpecOp => s })
    assert(specs.nonEmpty, "expected a SpecOp from gpuBarrierGlobal")
  }

  test("intrinsics.raiseNamed(e, m) lowers to a JvmException Assert carrying both strings") {
    val e = entry(
      body = List(
        p.Stmt.Var(
          named("u", p.Type.Unit0),
          Some(
            call(
              "raiseNamed",
              List(p.Term.StringConst("java.lang.IllegalArgumentException"), p.Term.StringConst("step cannot be 0.")),
              p.Type.Unit0
            )
          )
        )
      )
    )
    val out     = Intrinsify(program(e), NoopLog)
    val invokes = out.entry.body.flatMap(_.collectWhere[p.Expr] { case i: p.Expr.Invoke => i })
    assert(invokes.isEmpty, s"raiseNamed should be lowered, got: ${invokes.map(_.repr)}")
    val asserts = out.entry.body.flatMap(_.collectWhere[p.Expr] { case p.Expr.SpecOp(a: p.Spec.Assert) => a })
    assertEquals(
      asserts,
      List(
        p.Spec.Assert(
          p.Term.IntU32Const(p.Enums.AssertCode.JvmException.value),
          p.Term.StringConst("java.lang.IllegalArgumentException: step cannot be 0.")
        )
      )
    )
  }

  test("intrinsics.zero[T] lowers to a cast of zero to T") {
    val e   = entry(body = List(p.Stmt.Var(named("z", p.Type.Float64), Some(call("zero", Nil, p.Type.Float64)))))
    val out = Intrinsify(program(e), NoopLog)
    assertEquals(
      out.entry.body,
      List(p.Stmt.Var(named("z", p.Type.Float64), Some(p.Expr.Cast(p.Term.IntS32Const(0), p.Type.Float64))))
    )
  }

  test("intrinsics.add[T](x, y) lowers to Intr.Add") {
    val x = arg("x", p.Type.IntS64)
    val y = arg("y", p.Type.IntS64)
    val e = entry(
      args = List(x, y),
      body = List(
        p.Stmt
          .Var(named("r", p.Type.IntS64), Some(call("add", List(selectT(x.named), selectT(y.named)), p.Type.IntS64)))
      )
    )
    val out  = Intrinsify(program(e), NoopLog)
    val adds = out.entry.body.flatMap(_.collectWhere[p.Expr] { case p.Expr.IntrOp(a: p.Intr.Add) => a })
    assertEquals(adds, List(p.Intr.Add(selectT(x.named), selectT(y.named), p.Type.IntS64)))
  }

  for (rtn <- List(p.Type.IntS32, p.Type.Bool1))
    test(s"an unknown numeric operator returning ${rtn.repr} is kept as a call and rejected by Verify") {
      val x = arg("x")
      val y = arg("y")
      val unknown = p.Expr.Invoke(
        p.Type.FnRef(sym("scala", "Int", "unknown")),
        Nil,
        Some(selectT(x.named)),
        List(selectT(y.named)),
        rtn
      )
      val body   = List(p.Stmt.Var(named("r", rtn), Some(unknown)), p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const)))
      val out    = Intrinsify(program(entry(args = List(x, y), body = body)), NoopLog)
      val errors = Verify(out, NoopLog, verifyFunction = true).flatMap(_._2)
      assertEquals(out.entry.body, body)
      assert(errors.exists(_.contains("undefined function")), errors.mkString("\n"))
    }

  test("promotion statements produced inside try remain inside the try") {
    val x   = arg("x", p.Type.IntS8)
    val y   = arg("y", p.Type.IntS8)
    val sum = named("sum")
    val invoke = p.Expr.Invoke(
      p.Type.FnRef(sym("scala", "Byte", "+")),
      Nil,
      Some(selectT(x.named)),
      List(selectT(y.named)),
      p.Type.IntS32
    )
    val e = entry(
      args = List(x, y),
      body = List(p.Stmt.Try(List(p.Stmt.Var(sum, Some(invoke))), Nil, Nil))
    )

    val out = Intrinsify(program(e), NoopLog)
    assertEquals(out.entry.body.size, 1)
    val body = out.entry.body.head match {
      case t: p.Stmt.Try => t.body
      case other         => fail(s"expected a try, got ${other.repr}")
    }
    assert(body.size > 1, s"expected promotion temporaries in the try body, got ${body.map(_.repr)}")
    assert(body.flatMap(_.collectWhere[p.Expr] { case i: p.Expr.Invoke => i }).isEmpty)
  }

  test("promotion temporaries are unique across try blocks") {
    val x = arg("x", p.Type.IntS8)
    val y = arg("y", p.Type.IntS8)
    def sum(name: String) = p.Stmt.Var(
      named(name),
      Some(
        p.Expr.Invoke(
          p.Type.FnRef(sym("scala", "Byte", "+")),
          Nil,
          Some(selectT(x.named)),
          List(selectT(y.named)),
          p.Type.IntS32
        )
      )
    )
    val e = entry(
      args = List(x, y),
      body = List(
        p.Stmt.Try(
          List(sum("bodySum")),
          List(handler(None, None, List(sum("handlerSum")), None)),
          List(sum("finallySum"))
        ),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )
    val out    = Intrinsify(program(e), NoopLog)
    val errors = Verify(out, NoopLog, verifyFunction = true).flatMap(_._2)
    assert(!errors.exists(_.startsWith("Variable intr_")), errors.mkString("\n"))
  }

  test("promotion statements produced in raise cleanup remain in cleanup") {
    val x = arg("x", p.Type.IntS8)
    val y = arg("y", p.Type.IntS8)
    val invoke = p.Expr.Invoke(
      p.Type.FnRef(sym("scala", "Byte", "+")),
      Nil,
      Some(selectT(x.named)),
      List(selectT(y.named)),
      p.Type.IntS32
    )
    val cleanup = p.Stmt.Var(named("sum"), Some(invoke))
    val e       = entry(args = List(x, y), body = List(raise(p.Term.IntS32Const(1), "int", List(cleanup))))

    val out = Intrinsify(program(e), NoopLog).entry.body
    assertEquals(out.size, 1)
    val lowered = out.head match {
      case r: p.Stmt.Raise => r.cleanup
      case other           => fail(s"expected a raise, got ${other.repr}")
    }
    assert(lowered.size > 1, s"expected promotion temporaries in cleanup, got ${lowered.map(_.repr)}")
    assert(lowered.flatMap(_.collectWhere[p.Expr] { case i: p.Expr.Invoke => i }).isEmpty)
  }
}
