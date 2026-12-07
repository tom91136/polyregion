package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*
import polyregion.ast.Interpreter
import polyregion.ast.Interpreter.V
import PassTest.*

class StructuredExitSuite extends munit.FunSuite {

  private val i32    = p.Type.IntS32
  private val g      = p.Type.Space.Global
  private val errT   = p.Type.Ptr(p.Type.IntS8, g)
  private val limit  = p.Conventions.assertMessageLimit
  private val outArg = named("out", p.Type.Ptr(i32, g))

  private def assertStmt(code: Int = p.Enums.AssertCode.Assert.value, msg: String = "x"): p.Stmt =
    p.Stmt.Var(
      named("_a", p.Type.Unit0),
      Some(p.Expr.SpecOp(p.Spec.Assert(p.Term.IntU32Const(code), p.Term.StringConst(msg))))
    )

  private def ret = p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))

  private def lower(args: List[p.Arg], body: List[p.Stmt]): p.Program =
    StructuredExit(program(entry(args = args, body = body)), NoopLog)

  private def byteAt(vm: Interpreter.Vm, addr: Long): Int = vm.load(addr, p.Type.IntU8) match {
    case V.I(v) => (v & 0xff).toInt
    case _      => 0
  }
  private def i32At(vm: Interpreter.Vm, addr: Long): Long = vm.load(addr, i32) match {
    case V.I(v) => v
    case _      => 0
  }

  private def decode(vm: Interpreter.Vm, err: Long): (Int, String) = {
    val code = i32At(vm, err).toInt
    val bytes = Iterator
      .from(4)
      .take(limit)
      .map(o => byteAt(vm, err + o))
      .takeWhile(_ != 0)
      .map(_.toByte)
      .toArray
    val msg = String(bytes, java.nio.charset.StandardCharsets.UTF_8)
    (code, msg)
  }

  private def runOutBody(body: List[p.Stmt]): (Long, (Int, String)) = {
    val lowered = lower(List(p.Arg(outArg)), body :+ ret)
    val vm      = Interpreter.Vm(lowered)
    val out     = vm.alloc(4L)
    val err     = vm.alloc(4L + limit)
    val args = lowered.entry.args.map { arg =>
      arg.named.symbol match {
        case p.Conventions.ErrorArg            => errT       -> V.I(err)
        case symbol if symbol == outArg.symbol => outArg.tpe -> V.I(out)
        case symbol                            => fail(s"unexpected lowered argument $symbol")
      }
    }
    vm.call(p.Conventions.EntryName, args)
    i32At(vm, out) -> decode(vm, err)
  }

  private def runOut(stmt: p.Stmt): (Long, (Int, String)) = runOutBody(List(stmt))

  private def append(digit: Int, suffix: String): List[p.Stmt] = {
    val current = named(s"current$suffix", i32)
    val shifted = named(s"shifted$suffix", i32)
    val next    = named(s"next$suffix", i32)
    List(
      p.Stmt.Var(current, Some(p.Expr.Index(selectT(outArg), p.Term.IntS32Const(0), i32))),
      p.Stmt.Var(shifted, Some(p.Expr.IntrOp(p.Intr.Mul(selectT(current), p.Term.IntS32Const(10), i32)))),
      p.Stmt.Var(next, Some(p.Expr.IntrOp(p.Intr.Add(selectT(shifted), p.Term.IntS32Const(digit), i32)))),
      p.Stmt.Update(selectT(outArg), p.Term.IntS32Const(0), selectT(next))
    )
  }

  test("an entry that never asserts is unchanged") {
    val in = program(entry(body = List(ret)))
    assertEquals(StructuredExit(in, NoopLog), in)
  }

  test("non-escaping structured exits are lowered in helper functions") {
    val helper = fn(
      "helper",
      body = List(p.Stmt.Try(List(ret), Nil, List(p.Stmt.Var(named("cleanup", p.Type.Unit0), None))), ret)
    )
    val in  = program(entry(body = List(ret)), functions = List(helper))
    val out = StructuredExit(in, NoopLog)
    assertEquals(out.functions.size, 1)
    assertEquals(out.functions.head.collectWhere[p.Stmt] { case p.Stmt.Try(_, _, _) => () }, Nil)
    assertEquals(out.functions.head.args, helper.args)
  }

  test("a host assert ends one callable invocation and drains its internal callers") {
    def host(
        name: String,
        args: List[p.Arg],
        rtn: p.Type,
        body: List[p.Stmt],
        visibility: p.Function.Visibility = p.Function.Visibility.Internal
    ): p.Function = {
      val f = fn(name, args, rtn, body, visibility = visibility)
      f.copy(decl = f.decl.copy(affinity = p.Function.Affinity.Host))
    }
    def invoke(f: p.Function, args: p.Term*): p.Expr =
      p.Expr.Invoke(p.Type.FnRef(f.name), Nil, None, args.toList, f.rtn)
    val x        = named("x", i32)
    val negative = named("negative", p.Type.Bool1)
    val helper = host(
      "helper",
      List(p.Arg(x)),
      i32,
      List(
        p.Stmt.Var(negative, Some(p.Expr.IntrOp(p.Intr.LogicLt(selectT(x), p.Term.IntS32Const(0))))),
        p.Stmt.Cond(selectT(negative), List(assertStmt(msg = "negative")), Nil),
        p.Stmt.Return(p.Expr.IntrOp(p.Intr.Add(selectT(x), p.Term.IntS32Const(1), i32)))
      )
    )
    val forward   = host("forward", List(p.Arg(x)), i32, List(p.Stmt.Return(invoke(helper, selectT(x)))))
    val (i, v, r) = (named("i", i32), named("v", i32), named("r", i32))
    val body = host(
      "body",
      List(p.Arg(outArg), p.Arg(i)),
      p.Type.Unit0,
      List(
        p.Stmt.Var(v, Some(p.Expr.Index(selectT(outArg), selectT(i), i32))),
        p.Stmt.Var(r, Some(invoke(forward, selectT(v)))),
        p.Stmt.Update(selectT(outArg), selectT(i), selectT(r)),
        ret
      )
    )
    val (k, n) = (named("k", i32), named("n", i32))
    val driver = host(
      "driver",
      List(p.Arg(outArg), p.Arg(n)),
      p.Type.Unit0,
      List(
        p.Stmt.ForRange(
          k,
          p.Term.IntS32Const(0),
          selectT(n),
          p.Term.IntS32Const(1),
          List(p.Stmt.Var(named("applied", p.Type.Unit0), Some(invoke(body, selectT(outArg), selectT(k)))))
        ),
        ret
      ),
      p.Function.Visibility.Exported
    )
    val device    = fn("device", body = List(assertStmt(), ret))
    val functions = List(driver, body, forward, helper, device)
    val callable  = p.MetaEntry(p.Conventions.LinkCallableMeta + body.name.fqcn, "root")

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def run(in: p.Program): (List[Long], Int) = {
      val out     = StructuredExit(in, NoopLog)
      val vm      = Interpreter.Vm(out)
      var reports = 0
      vm.foreign = {
        case ("__polyregion_builtin_assert", _, _) => reports += 1; V.U
        case (name, _, _)                          => fail(s"unexpected foreign call $name")
      }
      val xs = vm.alloc(12)
      List(1, -1, 3).zipWithIndex.foreach((value, index) => vm.store(xs + 4 * index, V.I(value), i32))
      vm.call(driver.name, List(outArg.tpe -> V.I(xs), i32 -> V.I(3)))
      (0 until 3).map(index => i32At(vm, xs + 4 * index)).toList -> reports
    }

    val out  = StructuredExit(p.Program(None, functions, Nil, metadata = List(callable)), NoopLog)
    val flag = p.Type.Ptr(p.Type.Bool1, p.Type.Space.Private)
    assertEquals(
      out.functions.map(f => f.name -> f.args.map(_.named.tpe)).toMap,
      Map(
        driver.name  -> List(outArg.tpe, i32),
        body.name    -> List(outArg.tpe, i32),
        forward.name -> List(i32, flag),
        helper.name  -> List(i32, flag),
        device.name  -> Nil
      )
    )
    assertEquals(
      out.functions.find(_.name == helper.name).map(_.decl.flatParams.map(_.named.symbol)),
      Some(List("x", "#raised"))
    )
    assertEquals(out.functions.filter(f => f.name == driver.name || f.name == device.name), List(driver, device))
    assertEquals(
      out.hostFunctions.flatMap(_.collectWhere[p.Expr] { case p.Expr.SpecOp(a: p.Spec.Assert) => a }),
      Nil
    )
    assertEquals(run(p.Program(None, functions, Nil, metadata = List(callable))), (List(2L, -1L, 4L), 1))
    assertEquals(run(p.Program(None, functions, Nil)), (List(2L, -1L, 3L), 1))
  }

  test("a failed remote operation in a host function reports a runtime failure and drains") {
    val context = named("ctx", p.Spec.ContextType)
    val memory  = named("mem", p.Spec.ContextType)
    val bytes   = p.Term.IntU64Const(64)
    val body = List(
      p.Stmt.Var(memory, Some(p.Expr.SpecOp(p.Spec.RemoteAlloc(selectT(context), bytes)))),
      p.Stmt
        .Var(named("freed", p.Type.Unit0), Some(p.Expr.SpecOp(p.Spec.RemoteFree(selectT(context), selectT(memory))))),
      ret
    )
    val driver = fn("driver", args = List(p.Arg(context)), body = body)
    val in     = program(driver.copy(decl = driver.decl.copy(affinity = p.Function.Affinity.Host)))
    val out    = StructuredExit(in, NoopLog).entry.required
    val calls  = out.collectWhere[p.Expr] { case p.Expr.ForeignCall(name, _, _) => name }
    assertEquals(calls.count(_ == "polyrt_remote_failed"), 2)
    assertEquals(calls.count(_ == "__polyregion_builtin_assert"), 2)
    assertEquals(out.decl.flatParams.map(_.named.symbol), List("ctx"))
    val reported = out.collectWhere[p.Expr] { case p.Expr.ForeignCall("__polyregion_builtin_assert", code :: _, _) =>
      code
    }
    assertEquals(reported.toSet, Set[p.Term](p.Term.IntU32Const(p.Enums.AssertCode.Runtime.value)))
  }

  private def remoteAlloc(context: p.Named, memory: p.Named): p.Stmt =
    p.Stmt.Var(memory, Some(p.Expr.SpecOp(p.Spec.RemoteAlloc(selectT(context), p.Term.IntU64Const(64)))))

  private def asHost(f: p.Function): p.Function = f.copy(decl = f.decl.copy(affinity = p.Function.Affinity.Host))

  private def foreignCalls(f: p.Function): List[String] =
    f.collectWhere[p.Expr] { case p.Expr.ForeignCall(name, _, _) => name }

  private def survivingAsserts(f: p.Function): Int =
    f.collectWhere[p.Expr] { case p.Expr.SpecOp(p.Spec.Assert(_, _)) => () }.size

  test("a remote operation outside a host function is checked and reported through the error buffer") {
    val context = named("ctx", p.Spec.ContextType)
    val out =
      lower(List(p.Arg(context)), List(remoteAlloc(context, named("mem", p.Spec.ContextType)), ret)).entry.required
    assertEquals(foreignCalls(out).count(_ == "polyrt_remote_failed"), 1)
    assertEquals(survivingAsserts(out), 0)
    assertEquals(out.decl.flatParams.headOption.map(_.named.symbol), Some(p.Conventions.ErrorArg))
  }

  test("a remote sync is checked like the other remote operations") {
    val context = named("ctx", p.Spec.ContextType)
    val sync    = p.Stmt.Var(named("synced", p.Type.Unit0), Some(p.Expr.SpecOp(p.Spec.RemoteSync(selectT(context)))))
    val out = StructuredExit(
      program(asHost(fn("driver", List(p.Arg(context)), body = List(sync, ret)))),
      NoopLog
    ).entry.required
    assertEquals(foreignCalls(out).count(_ == "polyrt_remote_failed"), 1)
    assertEquals(survivingAsserts(out), 0)
  }

  test("a remote operation wrapped in an annotation is checked") {
    val context  = named("ctx", p.Spec.ContextType)
    val position = p.SourcePosition("remote.cpp", 3, Some(1))
    val body     = List(p.Stmt.Annotated(remoteAlloc(context, named("mem", p.Spec.ContextType)), Some(position)), ret)
    val out = StructuredExit(program(asHost(fn("driver", List(p.Arg(context)), body = body))), NoopLog).entry.required
    assertEquals(foreignCalls(out).count(_ == "polyrt_remote_failed"), 1)
    assertEquals(survivingAsserts(out), 0)
  }

  test("a host entry with a remote operation and an escaping raise keeps no assert for the backend") {
    val context = named("ctx", p.Spec.ContextType)
    val body    = List(remoteAlloc(context, named("mem", p.Spec.ContextType)), raise(p.Term.IntS32Const(7), "int"), ret)
    val out = StructuredExit(program(asHost(fn("driver", List(p.Arg(context)), body = body))), NoopLog).entry.required
    assertEquals(foreignCalls(out).count(_ == "polyrt_remote_failed"), 1)
    assertEquals(survivingAsserts(out), 0)
    assertEquals(out.collectWhere[p.Stmt] { case r: p.Stmt.Raise => r }, Nil)
  }

  test("a host function with a remote operation that calls an asserting host helper is lowered") {
    val context = named("ctx", p.Spec.ContextType)
    val helper  = asHost(fn("helper", body = List(assertStmt(), ret), visibility = p.Function.Visibility.Internal))
    val call = p.Stmt.Var(
      named("called", p.Type.Unit0),
      Some(p.Expr.Invoke(p.Type.FnRef(helper.name), Nil, None, Nil, p.Type.Unit0))
    )
    val body   = List(remoteAlloc(context, named("mem", p.Spec.ContextType)), call, ret)
    val driver = asHost(fn("driver", List(p.Arg(context)), body = body))
    val out    = StructuredExit(program(driver, List(helper)), NoopLog)
    (out.entry.toList ::: out.functions).foreach { f =>
      assertEquals(survivingAsserts(f), 0, f.name.fqcn)
    }
    assertEquals(foreignCalls(out.entry.required).count(_ == "polyrt_remote_failed"), 1)
  }

  private def survivingRaises(f: p.Function): Int = f.collectWhere[p.Stmt] { case r: p.Stmt.Raise => r }.size

  test("a non-entry host function that raises and has a remote operation is lowered through the runtime report") {
    val context = named("ctx", p.Spec.ContextType)
    val helperBody = List(
      remoteAlloc(context, named("mem", p.Spec.ContextType)),
      raise(p.Term.IntS32Const(7), "int"),
      ret
    )
    val helper = asHost(
      fn("helper", List(p.Arg(context)), body = helperBody, visibility = p.Function.Visibility.Internal)
    )
    val call = p.Stmt.Var(
      named("called", p.Type.Unit0),
      Some(p.Expr.Invoke(p.Type.FnRef(helper.name), Nil, None, List(selectT(context)), p.Type.Unit0))
    )
    val driver = asHost(fn("driver", List(p.Arg(context)), body = List(call, ret)))
    val out    = StructuredExit(program(driver, List(helper)), NoopLog)
    (out.entry.toList ::: out.functions).foreach { f =>
      assertEquals(survivingAsserts(f), 0, f.name.fqcn)
      assertEquals(survivingRaises(f), 0, f.name.fqcn)
    }
    assertEquals(foreignCalls(out.functions.head).count(_ == "polyrt_remote_failed"), 1)
  }

  private def reportedExceptions(f: p.Function): Int = f
    .collectWhere[p.Expr] {
      case p.Expr.ForeignCall("__polyregion_builtin_assert", code :: _, _)
          if code == p.Term.IntU32Const(p.Enums.AssertCode.Exception.value) =>
        ()
    }
    .size

  test("a raise escaping a host helper after a remote operation is reported to the host") {
    val context = named("ctx", p.Spec.ContextType)
    val helperBody =
      List(remoteAlloc(context, named("mem", p.Spec.ContextType)), raise(p.Term.IntS32Const(7), "int"), ret)
    val helper =
      asHost(fn("helper", List(p.Arg(context)), body = helperBody, visibility = p.Function.Visibility.Internal))
    val call = p.Stmt.Var(
      named("called", p.Type.Unit0),
      Some(p.Expr.Invoke(p.Type.FnRef(helper.name), Nil, None, List(selectT(context)), p.Type.Unit0))
    )
    val driver = asHost(fn("driver", List(p.Arg(context)), body = List(call, ret)))
    val out    = StructuredExit(program(driver, List(helper)), NoopLog)
    assertEquals(reportedExceptions(out.functions.head), 1)
  }

  test("a raise escaping a host entry after a remote operation is reported to the host") {
    val context = named("ctx", p.Spec.ContextType)
    val body    = List(remoteAlloc(context, named("mem", p.Spec.ContextType)), raise(p.Term.IntS32Const(7), "int"), ret)
    val out = StructuredExit(program(asHost(fn("driver", List(p.Arg(context)), body = body))), NoopLog).entry.required
    assertEquals(reportedExceptions(out), 1)
    assertEquals(out.decl.flatParams.map(_.named.symbol), List("ctx"))
  }

  test("a raise escaping a host entry with no remote operation is reported to the host") {
    val body = List(raise(p.Term.IntS32Const(7), "int"), ret)
    val out  = StructuredExit(program(asHost(fn("driver", body = body))), NoopLog).entry.required
    assertEquals(reportedExceptions(out), 1)
    assertEquals(out.decl.flatParams.map(_.named.symbol), Nil)
  }

  test("a host function that catches a raise and has a remote operation is lowered") {
    val context = named("ctx", p.Spec.ContextType)
    val body = List(
      p.Stmt.Try(
        List(raise(p.Term.IntS32Const(7), "int")),
        List(handler(Some(i32), None, Nil, Some("int"))),
        Nil
      ),
      remoteAlloc(context, named("mem", p.Spec.ContextType)),
      ret
    )
    val out = StructuredExit(program(asHost(fn("driver", List(p.Arg(context)), body = body))), NoopLog).entry.required
    assertEquals(survivingAsserts(out), 0)
    assertEquals(survivingRaises(out), 0)
    assertEquals(out.collectWhere[p.Stmt] { case t: p.Stmt.Try => t }, Nil)
    assertEquals(foreignCalls(out).count(_ == "polyrt_remote_failed"), 1)
  }

  test("an asserting entry gains a leading error-buffer arg and a drain return") {
    val out = lower(Nil, List(assertStmt(), ret))
    assertEquals(out.entry.args.headOption.map(_.named.tpe), Some(errT)) // the leading Ptr<i8> the dispatch binds
    out.entry.body.lastOption match {
      case Some(p.Stmt.Return(_)) => ()
      case other                  => fail(s"drains to a return, got $other")
    }
  }

  test("a leading error-buffer arg rebases boundary extents") {
    val count = p.Arg(named("count", i32))
    val output = p.Arg(
      outArg,
      boundary = Some(p.Arg.Boundary(p.Arg.Access.Write, p.Arg.Extent.Elements(p.Arg.SizeExpr.Param(1))))
    )
    val out = lower(List(output, count), List(assertStmt(), ret))

    assertEquals(
      out.entry.args(1).boundary.map(_.extent),
      Some(p.Arg.Extent.Elements(p.Arg.SizeExpr.Param(2)))
    )
  }

  test("round-trip: the 4cc code (little-endian) and the message land in the error buffer") {
    val code = p.Enums.AssertCode.Assert.value
    val out  = lower(Nil, List(assertStmt(code, "out of bounds"), ret))
    val vm   = Interpreter.Vm(out)
    val err  = vm.alloc(4L + limit)
    vm.call(p.Conventions.EntryName, List(errT -> V.I(err)))
    assertEquals(decode(vm, err), (code, "out of bounds"))
  }

  test("literal messages are encoded as UTF-8") {
    val code = p.Enums.AssertCode.Assert.value
    val out  = lower(Nil, List(assertStmt(code, "λ failed"), ret))
    val vm   = Interpreter.Vm(out)
    val err  = vm.alloc(4L + limit)
    vm.call(p.Conventions.EntryName, List(errT -> V.I(err)))
    assertEquals(decode(vm, err), (code, "λ failed"))
  }

  test("runtime messages use a structured copy loop without a break back-edge") {
    val code = p.Enums.AssertCode.Assert.value
    val msgT = p.Type.Ptr(p.Type.IntS8, g)
    val msg  = named("msg", msgT)
    val assertion = p.Stmt.Var(
      named("_a", p.Type.Unit0),
      Some(p.Expr.SpecOp(p.Spec.Assert(p.Term.IntU32Const(code), selectT(msg))))
    )
    val out = lower(List(p.Arg(msg)), List(assertion, ret))

    assert(out.entry.collectWhere[p.Stmt] { case p.Stmt.While(_, _) => () }.nonEmpty)
    assertEquals(
      out.entry.collectWhere[p.Stmt] { case p.Stmt.Break => () },
      Nil,
      "the message loop must exit through its condition so SPIR-V gets a legal back-edge"
    )
    val messageLocals = out.entry.body.zipWithIndex.collect {
      case (p.Stmt.Var(n, None, true), i) if n.tpe == msgT => i
    }
    assertEquals(messageLocals.size, 1)
    assert(
      out.entry.body.take(messageLocals.head).collectFirst { case p.Stmt.Update(lhs, _, _) => lhs }.nonEmpty,
      "the message pointer must be materialised at its assertion site, after the error-code writes"
    )

    val vm      = Interpreter.Vm(out)
    val err     = vm.alloc(4L + limit)
    val bytes   = "dynamic".getBytes(java.nio.charset.StandardCharsets.UTF_8) :+ 0.toByte
    val message = vm.alloc(bytes.length.toLong)
    bytes.zipWithIndex.foreach((byte, i) => vm.store(message + i, V.I(byte & 0xff), p.Type.IntS8))
    vm.call(p.Conventions.EntryName, List(errT -> V.I(err), msgT -> V.I(message)))
    assertEquals(decode(vm, err), (code, "dynamic"))
  }

  test("lowering is deterministic across repeated pass runs") {
    val in = program(entry(body = List(assertStmt(), ret)))
    assertEquals(StructuredExit(in, NoopLog), StructuredExit(in, NoopLog))
  }

  test("an assertion exposed by helper inlining changes the entry ABI") {
    val helper = fn("helper", body = List(assertStmt(msg = "from helper"), ret))
    val invoke = p.Expr.Invoke(p.Type.FnRef(helper.name), Nil, None, Nil, p.Type.Unit0)
    val in = program(
      entry(body = List(p.Stmt.Var(named("result", p.Type.Unit0), Some(invoke)), ret)),
      functions = List(helper)
    )

    val out = StructuredExit(FnInline(in, NoopLog), NoopLog)

    assertEquals(out.functions, Nil)
    assertEquals(out.entry.args.headOption.map(_.named.symbol), Some(p.Conventions.ErrorArg))
    assertEquals(out.entry.collectWhere[p.Expr] { case p.Expr.SpecOp(p.Spec.Assert(_, _)) => () }, Nil)

    val vm  = Interpreter.Vm(out)
    val err = vm.alloc(4L + limit)
    vm.call(p.Conventions.EntryName, List(errT -> V.I(err)))
    assertEquals(decode(vm, err), (p.Enums.AssertCode.Assert.value, "from helper"))
  }

  test("the error buffer leads the module captures, term captures, and arguments of an entry") {
    val capture = p.Arg(named("capture", p.Type.Ptr(i32, p.Type.Space.Global)))
    def order(out: p.Program) =
      (out.entry.moduleCaptures ::: out.entry.required.termCaptures ::: out.entry.args).map(_.named.symbol)
    val body       = List(assertStmt(), ret)
    val withModule = StructuredExit(program(entry(moduleCaptures = List(capture), body = body)), NoopLog)
    val withTerm   = StructuredExit(program(entry(termCaptures = List(capture), body = body)), NoopLog)
    val withArgs   = StructuredExit(program(entry(args = List(capture), body = body)), NoopLog)
    val expected   = List(p.Conventions.ErrorArg, capture.named.symbol)
    List(withModule, withTerm, withArgs).foreach(out => assertEquals(order(out), expected))
  }

  test("the error buffer leads the receiver of an entry") {
    val receiver = p.Arg(named("this", p.Type.Ptr(i32, g)))
    val capture  = p.Arg(named("capture", p.Type.Ptr(i32, g)))
    val body     = List(assertStmt(), ret)
    val bare     = entry(termCaptures = List(capture), body = body)
    val lowered = List(bare, entry(args = List(capture), body = body)).map { fn =>
      StructuredExit(program(fn.copy(decl = fn.decl.copy(receiver = Some(receiver)))), NoopLog)
    }
    val expected = List(p.Conventions.ErrorArg, receiver.named.symbol, capture.named.symbol)
    lowered.foreach(out => assertEquals(out.entry.required.decl.flatParams.map(_.named.symbol), expected))
  }

  test("an assertion after a handled raise is not caught by an enclosing catch-all") {
    val inner = p.Stmt.Try(
      List(raise(p.Term.IntS32Const(7), "int")),
      List(handler(Some(i32), None, Nil, Some("int"))),
      Nil
    )
    val outer = p.Stmt.Try(
      List(inner, assertStmt(msg = "still an assert")),
      List(
        handler(
          None,
          None,
          List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), p.Term.IntS32Const(1))),
          None
        )
      ),
      Nil
    )
    assertEquals(runOut(outer), 0L -> (p.Enums.AssertCode.Assert.value, "still an assert"))
  }

  test("finally runs after a normally completing try body") {
    val in = p.Stmt.Try(
      List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), p.Term.IntS32Const(1))),
      Nil,
      List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), p.Term.IntS32Const(2)))
    )
    assertEquals(runOut(in)._1, 2L)
  }

  test("finally runs after an assertion without requiring exception-tag state") {
    val in = p.Stmt.Try(
      List(assertStmt()),
      Nil,
      List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), p.Term.IntS32Const(2)))
    )
    assertEquals(runOut(in), 2L -> (p.Enums.AssertCode.Assert.value, "x"))
  }

  test("finally runs before return") {
    val out = named("out", p.Type.Ptr(i32, g))
    val in = program(
      entry(
        args = List(p.Arg(out)),
        body = List(
          p.Stmt.Try(
            List(p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))),
            Nil,
            List(p.Stmt.Update(selectT(out), p.Term.IntU32Const(0), p.Term.IntS32Const(7)))
          )
        )
      )
    )
    val lowered = StructuredExit(in, NoopLog)
    val vm      = Interpreter.Vm(lowered)
    val cell    = vm.alloc(4L)
    vm.call(p.Conventions.EntryName, List(out.tpe -> V.I(cell)))
    assertEquals(i32At(vm, cell), 7L)
  }

  test("finally runs before break") {
    val i = named("i", i32)
    val in = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(3),
      p.Term.IntS32Const(1),
      List(
        p.Stmt.Try(
          List(p.Stmt.Break),
          Nil,
          List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), p.Term.IntS32Const(7)))
        )
      )
    )
    assertEquals(runOut(in)._1, 7L)
  }

  test("finally runs before continue") {
    val i     = named("i", i32)
    val count = named("count", i32)
    val next  = named("next", i32)
    val in = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(3),
      p.Term.IntS32Const(1),
      List(
        p.Stmt.Try(
          List(p.Stmt.Cont),
          Nil,
          List(
            p.Stmt.Var(count, Some(p.Expr.Index(selectT(outArg), p.Term.IntU32Const(0), i32))),
            p.Stmt.Var(next, Some(p.Expr.IntrOp(p.Intr.Add(selectT(count), p.Term.IntS32Const(1), i32)))),
            p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), selectT(next))
          )
        )
      )
    )
    val lowered = lower(List(p.Arg(outArg)), List(in, ret))
    val vm      = Interpreter.Vm(lowered)
    val cell    = vm.alloc(4L)
    vm.store(cell, V.I(0), i32)
    val err = vm.alloc(4L + limit)
    val args = lowered.entry.args.map { arg =>
      if (arg.named.symbol == p.Conventions.ErrorArg) errT -> V.I(err) else outArg.tpe -> V.I(cell)
    }
    vm.call(p.Conventions.EntryName, args)
    assertEquals(i32At(vm, cell), 3L)
  }

  test("nested finalizers run from the inside out before return") {
    val out = named("out", p.Type.Ptr(i32, g))
    val one = named("one", i32)
    val ten = named("ten", i32)
    val in = program(
      entry(
        args = List(p.Arg(out)),
        body = List(
          p.Stmt.Try(
            List(
              p.Stmt.Try(
                List(p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))),
                Nil,
                List(p.Stmt.Update(selectT(out), p.Term.IntU32Const(0), p.Term.IntS32Const(1)))
              )
            ),
            Nil,
            List(
              p.Stmt.Var(one, Some(p.Expr.Index(selectT(out), p.Term.IntU32Const(0), i32))),
              p.Stmt.Var(ten, Some(p.Expr.IntrOp(p.Intr.Mul(selectT(one), p.Term.IntS32Const(10), i32)))),
              p.Stmt.Update(selectT(out), p.Term.IntU32Const(0), selectT(ten))
            )
          )
        )
      )
    )
    val lowered = StructuredExit(in, NoopLog)
    val vm      = Interpreter.Vm(lowered)
    val cell    = vm.alloc(4L)
    vm.call(p.Conventions.EntryName, List(out.tpe -> V.I(cell)))
    assertEquals(i32At(vm, cell), 10L)
    assertEquals(Verify(lowered, NoopLog, verifyFunction = true).flatMap(_._2), Nil)
  }

  test("finally runs after a handled raise") {
    val in = p.Stmt.Try(
      List(raise(p.Term.IntS32Const(7), "int")),
      List(
        handler(
          Some(i32),
          None,
          List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), p.Term.IntS32Const(1))),
          Some("int")
        )
      ),
      List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), p.Term.IntS32Const(2)))
    )
    assertEquals(runOut(in), 2L -> (0, ""))
  }

  test("finally runs before an unhandled raise reaches an outer handler") {
    val inner = p.Stmt.Try(
      List(raise(p.Term.IntS32Const(7), "int")),
      Nil,
      List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), p.Term.IntS32Const(1)))
    )
    val outer = p.Stmt.Try(
      List(inner),
      List(
        handler(
          Some(i32),
          None,
          List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), p.Term.IntS32Const(2))),
          Some("int")
        )
      ),
      Nil
    )
    assertEquals(runOut(outer), 2L -> (0, ""))
  }

  test("a raise from finally replaces the pending raise") {
    val inner = p.Stmt.Try(
      List(raise(p.Term.IntS32Const(7), "int")),
      Nil,
      List(raise(p.Term.IntS64Const(9), "long"))
    )
    val outer = p.Stmt.Try(
      List(inner),
      List(
        handler(
          Some(i32),
          None,
          List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), p.Term.IntS32Const(1))),
          Some("int")
        ),
        handler(
          Some(p.Type.IntS64),
          None,
          List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), p.Term.IntS32Const(2))),
          Some("long")
        )
      ),
      Nil
    )
    assertEquals(runOut(outer), 2L -> (0, ""))
  }

  test("a raise from finally cleans the pending exception before its replacement") {
    val inner = p.Stmt.Try(
      List(raise(p.Term.IntS32Const(7), "int", append(1, "Original"))),
      Nil,
      List(raise(p.Term.IntS64Const(9), "long", append(2, "Replacement")))
    )
    val outer = p.Stmt.Try(
      List(inner),
      List(handler(Some(p.Type.IntS64), None, Nil, Some("long"))),
      Nil
    )
    assertEquals(runOut(outer), 12L -> (0, ""))
  }

  test("an abrupt finally cleans the pending exception") {
    val cleanup = append(1, "Pending")
    val returning = p.Stmt.Try(
      List(raise(p.Term.IntS32Const(7), "int", cleanup)),
      Nil,
      List(ret)
    )
    assertEquals(runOut(returning), 1L -> (0, ""))

    val breaking = p.Stmt.While(
      p.Term.Bool1Const(true),
      List(
        p.Stmt.Try(
          List(raise(p.Term.IntS32Const(7), "int", cleanup)),
          Nil,
          List(p.Stmt.Break)
        )
      )
    )
    assertEquals(runOut(breaking), 1L -> (0, ""))

    val more = named("more", p.Type.Bool1)
    val continuing = List(
      p.Stmt.Var(more, Some(p.Expr.Alias(p.Term.Bool1Const(true))), isMutable = true),
      p.Stmt.While(
        selectT(more),
        List(
          p.Stmt.Try(
            List(raise(p.Term.IntS32Const(7), "int", cleanup)),
            Nil,
            List(
              p.Stmt.Mut(selectT(more), p.Expr.Alias(p.Term.Bool1Const(false))),
              p.Stmt.Cont
            )
          )
        )
      )
    )
    assertEquals(runOutBody(continuing), 1L -> (0, ""))
  }

  test("a throwing finally copied for an abrupt exit runs once") {
    val inner = p.Stmt.Try(
      List(ret),
      Nil,
      append(1, "Finally") :+ raise(p.Term.IntS64Const(9), "long")
    )
    val outer = p.Stmt.Try(
      List(inner),
      List(handler(Some(p.Type.IntS64), None, Nil, Some("long"))),
      Nil
    )
    assertEquals(runOut(outer), 1L -> (0, ""))
  }

  test("a throwing finally bypasses its associated handlers") {
    val inner = p.Stmt.Try(
      List(ret),
      List(
        handler(
          Some(p.Type.IntS64),
          None,
          List(p.Stmt.Update(selectT(outArg), p.Term.IntS32Const(0), p.Term.IntS32Const(9))),
          Some("long")
        )
      ),
      List(raise(p.Term.IntS64Const(7), "long"))
    )
    val outer = p.Stmt.Try(
      List(inner),
      List(
        handler(
          Some(p.Type.IntS64),
          None,
          List(p.Stmt.Update(selectT(outArg), p.Term.IntS32Const(0), p.Term.IntS32Const(1))),
          Some("long")
        )
      ),
      Nil
    )
    assertEquals(runOut(outer), 1L -> (0, ""))
  }

  test("nested abrupt finally cleans pending exceptions inside out") {
    val nested = p.Stmt.Try(
      List(raise(p.Term.IntS64Const(9), "long", append(2, "Inner"))),
      Nil,
      List(ret)
    )
    val outer = p.Stmt.Try(
      List(raise(p.Term.IntS32Const(7), "int", append(1, "Outer"))),
      Nil,
      List(nested)
    )
    assertEquals(runOut(outer), 21L -> (0, ""))
  }

  test("nested handled raises run independent cleanup finalizers") {
    val inner = p.Stmt.Try(
      List(raise(p.Term.IntS32Const(9), "int", append(7, "Inner"))),
      List(handler(Some(i32), None, Nil, Some("int"))),
      Nil
    )
    val outer = p.Stmt.Try(
      List(raise(p.Term.IntS32Const(3), "int", append(7, "Outer"))),
      List(handler(Some(i32), None, List(inner), Some("int"))),
      Nil
    )
    assertEquals(runOut(outer), 77L -> (0, ""))
  }

  test("finally symbols avoid declarations nested in raise cleanup") {
    val cleanupLocal = named("#finally1_done", p.Type.Bool1)
    val inner = p.Stmt.Try(
      List(ret),
      Nil,
      List(
        raise(
          p.Term.IntS64Const(9),
          "long",
          List(p.Stmt.Var(cleanupLocal, Some(p.Expr.Alias(p.Term.Bool1Const(false)))))
        )
      )
    )
    val outer = p.Stmt.Try(
      List(inner),
      List(handler(Some(p.Type.IntS64), None, Nil, Some("long"))),
      Nil
    )
    val hidden = lower(List(p.Arg(outArg)), List(outer, ret)).entry.collectWhere[p.Stmt] {
      case p.Stmt.Var(n, _, _) if n.symbol.startsWith("#finally") => n.symbol
    }
    assert(!hidden.contains(cleanupLocal.symbol), s"cleanup declaration was not alpha-renamed: $hidden")
  }

  test("copied cleanups rename declarations nested in raise cleanup") {
    val released = p.Stmt.Var(named("released", i32), Some(p.Expr.Alias(p.Term.IntS32Const(1))))
    val release = p.Stmt.Try(
      List(raise(p.Term.IntS64Const(9), "long", List(released))),
      List(handler(Some(p.Type.IntS64), None, Nil, Some("long"))),
      Nil
    )
    val abrupt = p.Stmt.Try(List(raise(p.Term.IntS32Const(7), "int", List(release))), Nil, List(ret))
    val out    = lower(List(p.Arg(outArg)), List(abrupt, ret))
    assertEquals(Verify(out, NoopLog, verifyFunction = true).flatMap(_._2), Nil)
  }

  test("a handled raise in finally cannot overwrite the pending exception payload") {
    val cleanup = p.Stmt.Try(
      List(raise(p.Term.IntS32Const(99), "int")),
      List(handler(Some(i32), None, Nil, Some("int"))),
      Nil
    )
    val inner  = p.Stmt.Try(List(raise(p.Term.IntS32Const(7), "int")), Nil, List(cleanup))
    val binder = named("caught", i32)
    val outer = p.Stmt.Try(
      List(inner),
      List(
        handler(
          Some(i32),
          Some(binder),
          List(p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), selectT(binder))),
          Some("int")
        )
      ),
      Nil
    )
    assertEquals(runOut(outer), 7L -> (0, ""))
  }

  test("a projected pointer handler does not materialise an unused binder") {
    val baseSym                   = sym("Base")
    val derivedSym                = sym("Derived")
    val baseTpe: p.Type.Struct    = p.Type.Struct(baseSym, Nil)
    val derivedTpe: p.Type.Struct = p.Type.Struct(derivedSym, Nil)
    val basePtr                   = p.Type.Ptr(baseTpe, p.Type.Space.Private)
    val derivedPtr                = p.Type.Ptr(derivedTpe, p.Type.Space.Private)
    val value                     = named("value", derivedTpe)
    val thrown                    = named("thrown", derivedPtr)
    val caught                    = named("caught", basePtr)
    val code                      = named("code", i32)
    val baseDef                   = p.StructDef(baseSym, Nil, List(named("code", i32)), Nil)
    val derivedDef = p.StructDef(
      derivedSym,
      Nil,
      List(named(s"${p.Conventions.BaseFieldPrefix}_${baseSym.fqcn}", baseTpe)),
      List(baseTpe)
    )
    val exceptionKind = p.ExceptionKind(derivedPtr, "Derived *")
    val in = program(
      entry(
        body = List(
          p.Stmt.Var(value, None, isMutable = true),
          p.Stmt.Var(
            thrown,
            Some(
              p.Expr.RefTo(
                selectT(value),
                None,
                derivedTpe,
                p.Type.Space.Private,
                p.Region.Rooted(value)
              )
            )
          ),
          p.Stmt.Try(
            List(p.Stmt.Raise(selectT(thrown), exceptionKind)),
            List(
              p.Handler(
                Some(p.ExceptionKind(basePtr, "Base *")),
                Some(caught),
                List(
                  p.Stmt.Var(
                    code,
                    Some(p.Expr.Alias(p.Term.Select(caught, List(p.PathStep.Field("code")), i32)))
                  )
                )
              )
            ),
            Nil
          ),
          ret
        )
      ),
      defs = List(baseDef, derivedDef)
    )

    val out        = StructuredExit(in, NoopLog)
    val refinement = AddressRefinement.solve(out, out.entry.getOrElse(fail("missing entry")))

    assertEquals(refinement.diagnostics, Nil)
    assertEquals(out.entry.collectWhere[p.Stmt] { case p.Stmt.Var(`caught`, _, _) => () }, Nil)
    assert(
      out.entry.collectAll[p.Stmt].exists {
        case p.Stmt.Var(name, None, true) =>
          name.symbol.startsWith(StructuredExit.ExceptionSlotPrefix) && name.tpe == derivedPtr
        case _ => false
      },
      "a pending pointer payload must not materialise a null-derived base projection"
    )
    assert(
      out.entry.collectAll[p.Stmt].exists {
        case p.Stmt.Var(
              `code`,
              Some(
                p.Expr.Alias(
                  p.Term.Select(
                    root,
                    p.PathStep.Deref :: p.PathStep.Field(base) :: p.PathStep.Field("code") :: Nil,
                    `i32`
                  )
                )
              ),
              _
            ) =>
          root != caught && base == s"${p.Conventions.BaseFieldPrefix}_${baseSym.fqcn}"
        case _ => false
      },
      out.repr
    )
  }

  test("a handled raise in finally cannot overwrite the pending exception message") {
    val whatT = p.Type.Ptr(p.Type.IntS8, p.Type.Space.Private)
    val what  = named(p.Conventions.ExceptionWhat, whatT)
    def message(value: String) =
      p.Stmt.Mut(selectT(what), p.Expr.Alias(p.Term.StringConst(value)))

    val cleanup = p.Stmt.Try(
      List(message("inner"), raise(p.Term.IntS64Const(9), "long")),
      List(handler(Some(p.Type.IntS64), None, Nil, Some("long"))),
      Nil
    )
    val inner = p.Stmt.Try(
      List(message("outer"), raise(p.Term.IntS32Const(7), "int")),
      Nil,
      List(cleanup)
    )
    val first = named("first", p.Type.IntS8)
    val outer = p.Stmt.Try(
      List(inner),
      List(
        handler(
          Some(i32),
          None,
          List(
            p.Stmt.Var(first, Some(p.Expr.Index(selectT(what), p.Term.IntU32Const(0), p.Type.IntS8))),
            p.Stmt.Update(selectT(outArg), p.Term.IntU32Const(0), selectT(first))
          ),
          Some("int")
        )
      ),
      Nil
    )
    val lowered = lower(List(p.Arg(outArg)), List(outer, ret))
    assertEquals(Verify(lowered, NoopLog, verifyFunction = true).flatMap(_._2), Nil)
    assertEquals(runOut(outer), 111L -> (0, ""))
  }

  test("a statement after an assert is fenced") {
    val arr = named("arr", p.Type.Ptr(i32, g))
    val out = lower(
      List(p.Arg(arr)),
      List(
        p.Stmt.Update(selectT(arr), p.Term.IntU32Const(0), p.Term.IntS32Const(1)),
        assertStmt(),
        p.Stmt.Update(selectT(arr), p.Term.IntU32Const(0), p.Term.IntS32Const(2)),
        ret
      )
    )
    val vm  = Interpreter.Vm(out)
    val a   = vm.alloc(4L)
    val err = vm.alloc(4L + limit)
    vm.call(p.Conventions.EntryName, List(errT -> V.I(err), p.Type.Ptr(i32, g) -> V.I(a)))
    assertEquals(i32At(vm, a), 1L) // the post-assert write never happened
  }

  test("a loop holding an assert drains: the asserting iteration commits, later ones do not run") {
    val arr = named("arr", p.Type.Ptr(i32, g))
    val i   = named("i", i32)
    val t   = named("t", i32)
    val c   = named("c", p.Type.Bool1)
    val loopBody = List(
      p.Stmt.Var(t, Some(p.Expr.IntrOp(p.Intr.Add(selectT(i), p.Term.IntS32Const(1), i32)))),
      p.Stmt.Update(selectT(arr), selectT(i), selectT(t)),
      p.Stmt.Var(c, Some(p.Expr.IntrOp(p.Intr.LogicEq(selectT(i), p.Term.IntS32Const(1))))),
      p.Stmt.Cond(selectT(c), List(assertStmt()), Nil),
      p.Stmt.Update(selectT(arr), selectT(i), selectT(t))
    )
    val out = lower(
      List(p.Arg(arr)),
      List(p.Stmt.ForRange(i, p.Term.IntS32Const(0), p.Term.IntS32Const(4), p.Term.IntS32Const(1), loopBody), ret)
    )
    val vm  = Interpreter.Vm(out)
    val a   = vm.alloc(4L * 4)
    val err = vm.alloc(4L + limit)
    vm.call(p.Conventions.EntryName, List(errT -> V.I(err), p.Type.Ptr(i32, g) -> V.I(a)))
    assertEquals((0 until 4).map(k => i32At(vm, a + 4L * k)).toList, List(1L, 2L, 0L, 0L))
    val drainBreaks = out.collectWhere[p.Stmt] {
      case guard @ p.Stmt.Cond(p.Term.Select(root, Nil, _), List(p.Stmt.Break), Nil)
          if root.symbol == p.Conventions.AssertedFlag =>
        guard
    }
    assertEquals(drainBreaks.size, 2) // loop entry plus the post-assert tail fence
  }

  test("a handled raise inside a loop reaches its handler and continues the loop") {
    val i = named("i", i32)
    val handled = p.Stmt.Try(
      List(raise(selectT(i), "int")),
      List(handler(Some(i32), None, append(1, "Handled"), Some("int"))),
      Nil
    )
    val loop = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(3),
      p.Term.IntS32Const(1),
      handled :: append(2, "Tail")
    )
    assertEquals(runOut(loop), 121212L -> (0, ""))
  }

  test("a raise escaping a loop breaks directly at the raise site") {
    val i = named("i", i32)
    val loop = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(3),
      p.Term.IntS32Const(1),
      raise(selectT(i), "int") :: append(9, "Unreachable")
    )
    val handled = p.Stmt.Try(
      List(loop),
      List(handler(Some(i32), None, append(1, "Handled"), Some("int"))),
      Nil
    )
    val out    = lower(List(p.Arg(outArg)), List(handled, ret))
    val breaks = out.collectWhere[p.Stmt] { case p.Stmt.Break => () }
    assertEquals(breaks.size, 3) // loop entry, raise site, and the generic tail fence
    val vm   = Interpreter.Vm(out)
    val cell = vm.alloc(4L)
    vm.call(p.Conventions.EntryName, List(outArg.tpe -> V.I(cell)))
    assertEquals(i32At(vm, cell), 1L)
  }

  test("an asserting lane and a non-asserting lane execute the same collective barriers") {
    val flag    = named("flag", p.Type.Bool1)
    val barrier = p.Stmt.Var(named("_b", p.Type.Unit0), Some(p.Expr.SpecOp(p.Spec.GpuBarrierLocal)))
    val out     = lower(List(p.Arg(flag)), List(p.Stmt.Cond(selectT(flag), List(assertStmt()), Nil), barrier, ret))
    def barriersWhen(asserts: Boolean): Long = {
      val vm  = Interpreter.Vm(out)
      val err = vm.alloc(4L + limit)
      vm.call(p.Conventions.EntryName, List(errT -> V.I(err), p.Type.Bool1 -> V.I(if (asserts) 1L else 0L)))
      vm.barrierCount
    }
    assertEquals(barriersWhen(asserts = true), barriersWhen(asserts = false))
  }

  test("draining a barrier-free loop still reaches a trailing collective barrier on every lane") {
    val arr      = named("arr", p.Type.Ptr(i32, g))
    val assertAt = named("assertAt", i32)
    val i        = named("i", i32)
    val t        = named("t", i32)
    val c        = named("c", p.Type.Bool1)
    val loopBody = List(
      p.Stmt.Var(t, Some(p.Expr.IntrOp(p.Intr.Add(selectT(i), p.Term.IntS32Const(1), i32)))),
      p.Stmt.Update(selectT(arr), selectT(i), selectT(t)),
      p.Stmt.Var(c, Some(p.Expr.IntrOp(p.Intr.LogicEq(selectT(i), selectT(assertAt))))),
      p.Stmt.Cond(selectT(c), List(assertStmt()), Nil)
    )
    val barrier = p.Stmt.Var(named("_b", p.Type.Unit0), Some(p.Expr.SpecOp(p.Spec.GpuBarrierLocal)))
    val out = lower(
      List(p.Arg(arr), p.Arg(assertAt)),
      List(
        p.Stmt.ForRange(i, p.Term.IntS32Const(0), p.Term.IntS32Const(4), p.Term.IntS32Const(1), loopBody),
        barrier,
        ret
      )
    )
    def barriersWhen(at: Long): Long = {
      val vm  = Interpreter.Vm(out)
      val a   = vm.alloc(4L * 4)
      val err = vm.alloc(4L + limit)
      vm.call(p.Conventions.EntryName, List(errT -> V.I(err), p.Type.Ptr(i32, g) -> V.I(a), i32 -> V.I(at)))
      vm.barrierCount
    }
    assertEquals(barriersWhen(at = 1), barriersWhen(at = -1))
  }

  test("a barrier region's setup runs on an asserting lane but its store is fenced") {
    val out     = named("out", p.Type.Ptr(i32, g))
    val flag    = named("flag", p.Type.Bool1)
    val base    = named("base", i32)
    val j       = named("j", i32)
    val barrier = p.Stmt.Var(named("_b", p.Type.Unit0), Some(p.Expr.SpecOp(p.Spec.GpuBarrierLocal)))
    val prog = lower(
      List(p.Arg(out), p.Arg(flag)),
      List(
        p.Stmt.Var(base, Some(p.Expr.Alias(p.Term.IntS32Const(0))), isMutable = true),
        p.Stmt.Cond(selectT(flag), List(assertStmt()), Nil),
        p.Stmt.Mut(selectT(base), p.Expr.Alias(p.Term.IntS32Const(42))),
        p.Stmt.ForRange(
          j,
          p.Term.IntS32Const(0),
          p.Term.IntS32Const(1),
          p.Term.IntS32Const(1),
          List(barrier, p.Stmt.Update(selectT(out), p.Term.IntS32Const(0), selectT(base)))
        ),
        ret
      )
    )
    def storedWhen(asserts: Boolean): Long = {
      val vm  = Interpreter.Vm(prog)
      val o   = vm.alloc(4L)
      val err = vm.alloc(4L + limit)
      vm.call(
        p.Conventions.EntryName,
        List(errT -> V.I(err), p.Type.Ptr(i32, g) -> V.I(o), p.Type.Bool1 -> V.I(if (asserts) 1L else 0L))
      )
      i32At(vm, o)
    }
    // base is set on both lanes; the store inside the barrier loop is fenced on the asserting lane
    assertEquals(storedWhen(asserts = false), 42L)
    assertEquals(storedWhen(asserts = true), 0L)
  }

  test("an assert inside a barrier-bearing loop keeps every barrier on every lane") {
    val i       = named("i", i32)
    val barrier = p.Stmt.Var(named("_b", p.Type.Unit0), Some(p.Expr.SpecOp(p.Spec.GpuBarrierLocal)))
    val loop = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(4),
      p.Term.IntS32Const(1),
      List(barrier, assertStmt())
    )
    val out = lower(List.empty, List(loop, ret))
    val vm  = Interpreter.Vm(out)
    val err = vm.alloc(4L + limit)
    vm.call(p.Conventions.EntryName, List(errT -> V.I(err)))
    assertEquals(vm.barrierCount, 4L)
    assertEquals(decode(vm, err)._1, p.Enums.AssertCode.Assert.value)
  }

  test("a store after an assert in a barrier loop is fenced on the asserting lane") {
    val i       = named("i", i32)
    val arr     = named("arr", p.Type.Ptr(i32, g))
    val flag    = named("flag", p.Type.Bool1)
    val barrier = p.Stmt.Var(named("_b", p.Type.Unit0), Some(p.Expr.SpecOp(p.Spec.GpuBarrierLocal)))
    val loop = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(2),
      p.Term.IntS32Const(1),
      List(
        p.Stmt.Cond(selectT(flag), List(assertStmt()), Nil),
        p.Stmt.Update(selectT(arr), p.Term.IntS32Const(0), p.Term.IntS32Const(7)),
        barrier
      )
    )
    val lowered = lower(List(p.Arg(arr), p.Arg(flag)), List(loop, ret))
    def storedWhen(asserts: Boolean): Long = {
      val vm   = Interpreter.Vm(lowered)
      val cell = vm.alloc(4L)
      val err  = vm.alloc(4L + limit)
      vm.call(
        p.Conventions.EntryName,
        List(
          errT               -> V.I(err),
          p.Type.Ptr(i32, g) -> V.I(cell),
          p.Type.Bool1       -> V.I(if (asserts) 1L else 0L)
        )
      )
      i32At(vm, cell)
    }
    assertEquals(storedWhen(asserts = false), 7L)
    assertEquals(storedWhen(asserts = true), 0L)
  }

  test("induction before a barrier stays unfenced and the while loop terminates") {
    val i       = named("i", i32)
    val cond    = named("cond", p.Type.Bool1)
    val flag    = named("flag", p.Type.Bool1)
    val barrier = p.Stmt.Var(named("_b", p.Type.Unit0), Some(p.Expr.SpecOp(p.Spec.GpuBarrierLocal)))
    val loop = p.Stmt.While(
      selectT(cond),
      List(
        p.Stmt.Cond(selectT(flag), List(assertStmt()), Nil),
        p.Stmt.Mut(selectT(i), p.Expr.IntrOp(p.Intr.Add(selectT(i), p.Term.IntS32Const(1), i32))),
        p.Stmt.Mut(selectT(cond), p.Expr.IntrOp(p.Intr.LogicLt(selectT(i), p.Term.IntS32Const(3)))),
        barrier
      )
    )
    val out = lower(
      List(p.Arg(flag)),
      List(
        p.Stmt.Var(i, Some(p.Expr.Alias(p.Term.IntS32Const(0))), isMutable = true),
        p.Stmt.Var(cond, Some(p.Expr.Alias(p.Term.Bool1Const(true))), isMutable = true),
        loop,
        ret
      )
    )
    def barriers(asserts: Boolean): Long = {
      val vm  = Interpreter.Vm(out)
      val err = vm.alloc(4L + limit)
      vm.call(p.Conventions.EntryName, List(errT -> V.I(err), p.Type.Bool1 -> V.I(if (asserts) 1L else 0L)))
      vm.barrierCount
    }
    assertEquals(barriers(asserts = false), 3L)
    assertEquals(barriers(asserts = true), 3L)
  }

  test("a store after the last barrier is fenced on the asserting lane") {
    val i       = named("i", i32)
    val arr     = named("arr", p.Type.Ptr(i32, g))
    val flag    = named("flag", p.Type.Bool1)
    val barrier = p.Stmt.Var(named("_b", p.Type.Unit0), Some(p.Expr.SpecOp(p.Spec.GpuBarrierLocal)))
    val loop = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(2),
      p.Term.IntS32Const(1),
      List(
        p.Stmt.Cond(selectT(flag), List(assertStmt()), Nil),
        barrier,
        p.Stmt.Update(selectT(arr), p.Term.IntS32Const(0), p.Term.IntS32Const(7))
      )
    )
    val lowered = lower(List(p.Arg(arr), p.Arg(flag)), List(loop, ret))
    def run(asserts: Boolean): (Long, Long) = {
      val vm   = Interpreter.Vm(lowered)
      val cell = vm.alloc(4L)
      val err  = vm.alloc(4L + limit)
      vm.call(
        p.Conventions.EntryName,
        List(errT -> V.I(err), p.Type.Ptr(i32, g) -> V.I(cell), p.Type.Bool1 -> V.I(if (asserts) 1L else 0L))
      )
      (i32At(vm, cell), vm.barrierCount)
    }
    assertEquals(run(asserts = false), 7L -> 2L)
    assertEquals(run(asserts = true), 0L  -> 2L)
  }

  test("a store between two barriers is fenced on the asserting lane") {
    val i    = named("i", i32)
    val arr  = named("arr", p.Type.Ptr(i32, g))
    val flag = named("flag", p.Type.Bool1)
    val loop = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(2),
      p.Term.IntS32Const(1),
      List(
        p.Stmt.Cond(selectT(flag), List(assertStmt()), Nil),
        barrierStmt,
        p.Stmt.Update(selectT(arr), p.Term.IntS32Const(0), p.Term.IntS32Const(7)),
        barrierStmt
      )
    )
    val lowered = lower(List(p.Arg(arr), p.Arg(flag)), List(loop, ret))
    def run(asserts: Boolean): (Long, Long) = {
      val vm   = Interpreter.Vm(lowered)
      val cell = vm.alloc(4L)
      val err  = vm.alloc(4L + limit)
      vm.call(
        p.Conventions.EntryName,
        List(errT -> V.I(err), p.Type.Ptr(i32, g) -> V.I(cell), p.Type.Bool1 -> V.I(if (asserts) 1L else 0L))
      )
      (i32At(vm, cell), vm.barrierCount)
    }
    assertEquals(run(asserts = false), 7L -> 4L)
    assertEquals(run(asserts = true), 0L  -> 4L)
  }

  test("a later raise does not overwrite the first error record") {
    val i    = named("i", i32)
    val flag = named("flag", p.Type.Bool1)
    val loop = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(2),
      p.Term.IntS32Const(1),
      List(
        p.Stmt.Cond(selectT(flag), List(assertStmt(msg = "first")), Nil),
        barrierStmt,
        p.Stmt.Cond(selectT(flag), List(assertStmt(msg = "second")), Nil),
        barrierStmt
      )
    )
    val out = lower(List(p.Arg(flag)), List(loop, ret))
    def message(asserts: Boolean): (String, Long) = {
      val vm  = Interpreter.Vm(out)
      val err = vm.alloc(4L + limit)
      vm.call(p.Conventions.EntryName, List(errT -> V.I(err), p.Type.Bool1 -> V.I(if (asserts) 1L else 0L)))
      decode(vm, err)._2 -> vm.barrierCount
    }
    assertEquals(message(asserts = false), ""     -> 4L)
    assertEquals(message(asserts = true), "first" -> 4L)
  }

  private def barrierStmt: p.Stmt =
    p.Stmt.Var(named("_b", p.Type.Unit0), Some(p.Expr.SpecOp(p.Spec.GpuBarrierLocal)))

  private def elementLoop(count: Int, element: p.Named => List[p.Stmt]): p.Stmt = {
    val i = named("i", i32)
    p.Stmt.ForRange(i, p.Term.IntS32Const(0), p.Term.IntS32Const(count), p.Term.IntS32Const(1), element(i))
  }

  private def runArray(count: Int, body: List[p.Stmt]): (List[Long], (Int, String)) = {
    val arr     = named("arr", p.Type.Ptr(i32, g))
    val lowered = lower(List(p.Arg(arr)), body :+ ret)
    val vm      = Interpreter.Vm(lowered)
    val a       = vm.alloc(4L * count)
    val err     = vm.alloc(4L + limit)
    val arrTpe  = p.Type.Ptr(i32, g)
    val args = lowered.entry.args.map { arg =>
      arg.named.symbol match {
        case p.Conventions.ErrorArg => errT   -> V.I(err)
        case _                      => arrTpe -> V.I(a)
      }
    }
    vm.call(p.Conventions.EntryName, args)
    (0 until count).map(k => i32At(vm, a + 4L * k)).toList -> decode(vm, err)
  }

  test("an assert in an element body ends that element and the loop continues") {
    val arr = named("arr", p.Type.Ptr(i32, g))
    val t   = named("t", i32)
    val c   = named("c", p.Type.Bool1)
    val loop = elementLoop(
      4,
      i =>
        List(
          StructuredExit.elementBoundary(
            List(
              p.Stmt.Var(t, Some(p.Expr.IntrOp(p.Intr.Add(selectT(i), p.Term.IntS32Const(1), i32)))),
              p.Stmt.Update(selectT(arr), selectT(i), selectT(t)),
              p.Stmt.Var(c, Some(p.Expr.IntrOp(p.Intr.LogicEq(selectT(i), p.Term.IntS32Const(1))))),
              p.Stmt.Cond(selectT(c), List(assertStmt(msg = "element")), Nil),
              p.Stmt.Update(selectT(arr), selectT(i), p.Term.IntS32Const(100))
            )
          )
        )
    )
    val (cells, error) = runArray(4, List(loop))
    assertEquals(cells, List(100L, 2L, 100L, 100L))
    assertEquals(error, (p.Enums.AssertCode.Assert.value, "element"))
  }

  test("code after an element boundary runs on the asserting lane") {
    val arr = named("arr", p.Type.Ptr(i32, g))
    val (cells, error) = runArray(
      2,
      List(
        StructuredExit.elementBoundary(List(assertStmt(msg = "first"))),
        p.Stmt.Update(selectT(arr), p.Term.IntU32Const(0), p.Term.IntS32Const(7))
      )
    )
    assertEquals(cells, List(7L, 0L))
    assertEquals(error, (p.Enums.AssertCode.Assert.value, "first"))
  }

  test("an element boundary leaves no structured exit state in an entry that never asserts") {
    val arr = named("arr", p.Type.Ptr(i32, g))
    val out = lower(
      List(p.Arg(arr)),
      List(
        elementLoop(
          2,
          i =>
            List(StructuredExit.elementBoundary(List(p.Stmt.Update(selectT(arr), selectT(i), p.Term.IntS32Const(1)))))
        ),
        ret
      )
    )
    assertEquals(out.collectWhere[p.Stmt] { case t: p.Stmt.Try => t }, Nil)
    assertEquals(out.entry.args.map(_.named), List(arr))
  }

  test("an escaping scalar raise carries its value in the error message") {
    val (_, (code, message)) = runOutBody(List(raise(p.Term.IntS32Const(7), "int")))
    assertEquals(code, p.Enums.AssertCode.Exception.value)
    assertEquals(message, "int: 00000007")
  }

  test("an escaping raise carries its what() text in the error message") {
    val msgTpe  = errT
    val msg     = named("msg", msgTpe)
    val whatSym = named(p.Conventions.ExceptionWhat, msgTpe)
    val body = List(
      p.Stmt.Mut(p.Term.Select(whatSym, Nil, msgTpe), p.Expr.Alias(selectT(msg))),
      raise(p.Term.NullPtrConst(i32, g, p.Region.Opaque), "std::runtime_error")
    )
    val lowered = lower(List(p.Arg(msg)), body :+ ret)
    val vm      = Interpreter.Vm(lowered)
    val text    = "boom".getBytes(java.nio.charset.StandardCharsets.UTF_8)
    val msgAddr = vm.alloc(text.length.toLong + 1L)
    text.zipWithIndex.foreach((byte, k) => vm.store(msgAddr + k, V.I(byte & 0xff), p.Type.IntU8))
    vm.store(msgAddr + text.length, V.I(0), p.Type.IntU8)
    val err = vm.alloc(4L + limit)
    val args = lowered.entry.args.map { arg =>
      if (arg.named.symbol == p.Conventions.ErrorArg) errT -> V.I(err) else errT -> V.I(msgAddr)
    }
    vm.call(p.Conventions.EntryName, args)
    assertEquals(decode(vm, err)._2, "std::runtime_error: boom")
  }

  test("an escaping bool raise carries its value in the error message") {
    val (_, (code, message)) = runOutBody(List(raise(p.Term.Bool1Const(true), "bool")))
    assertEquals(code, p.Enums.AssertCode.Exception.value)
    assertEquals(message, "bool: 01")
  }

  test("a user class raised in a what() function keeps the bare name") {
    val msgTpe  = errT
    val msg     = named("msg", msgTpe)
    val pick    = named("pick", i32)
    val whatSym = named(p.Conventions.ExceptionWhat, msgTpe)
    val useWhat = named("useWhat", p.Type.Bool1)
    val body = List(
      p.Stmt.Var(useWhat, Some(p.Expr.IntrOp(p.Intr.LogicEq(selectT(pick), p.Term.IntS32Const(1))))),
      p.Stmt.Cond(
        selectT(useWhat),
        List(
          p.Stmt.Mut(p.Term.Select(whatSym, Nil, msgTpe), p.Expr.Alias(selectT(msg))),
          raise(p.Term.NullPtrConst(p.Type.IntS8, g, p.Region.Opaque), "std::runtime_error")
        ),
        List(raise(p.Term.NullPtrConst(p.Type.IntS8, g, p.Region.Opaque), "Err"))
      ),
      ret
    )
    val lowered = lower(List(p.Arg(outArg), p.Arg(pick), p.Arg(msg)), body)
    val vm      = Interpreter.Vm(lowered)
    val text    = "boom".getBytes(java.nio.charset.StandardCharsets.UTF_8)
    val msgAddr = vm.alloc(text.length.toLong + 1L)
    text.zipWithIndex.foreach((byte, k) => vm.store(msgAddr + k, V.I(byte & 0xff), p.Type.IntU8))
    vm.store(msgAddr + text.length, V.I(0), p.Type.IntU8)
    def run(pickValue: Int): String = {
      val err = vm.alloc(4L + limit)
      val out = vm.alloc(4L)
      val args = lowered.entry.args.map {
        case arg if arg.named.symbol == p.Conventions.ErrorArg => errT       -> V.I(err)
        case arg if arg.named.symbol == outArg.symbol          => outArg.tpe -> V.I(out)
        case arg if arg.named.symbol == pick.symbol            => i32        -> V.I(pickValue.toLong)
        case _                                                 => errT       -> V.I(msgAddr)
      }
      vm.call(p.Conventions.EntryName, args)
      decode(vm, err)._2
    }
    assertEquals(run(1), "std::runtime_error: boom")
    assertEquals(run(0), "Err")
  }

  test("a raise escaping an element is reported, cleaned up, and the loop continues") {
    val c = named("c", p.Type.Bool1)
    val body = List(
      elementLoop(
        3,
        i =>
          List(
            p.Stmt.Var(c, Some(p.Expr.IntrOp(p.Intr.LogicEq(selectT(i), p.Term.IntS32Const(1))))),
            StructuredExit.elementBoundary(
              p.Stmt.Cond(selectT(c), List(raise(selectT(i), "int", append(7, "Cleanup"))), Nil) :: append(2, "Tail")
            )
          )
      )
    )
    assertEquals(runOutBody(body), 272L -> (p.Enums.AssertCode.Exception.value, "int: 00000001"))
  }

  test("a handled raise inside an element stays handled and reports nothing") {
    val body = List(
      StructuredExit.elementBoundary(
        p.Stmt.Try(
          List(raise(p.Term.IntS32Const(5), "int")),
          List(handler(Some(i32), None, append(1, "Handled"), Some("int"))),
          Nil
        ) :: append(2, "Tail")
      )
    )
    assertEquals(runOutBody(body), 12L -> (0, ""))
  }

  test("a fenced load declares its name outside the guard") {
    val i    = named("i", i32)
    val t    = named("t", i32)
    val arr  = named("arr", p.Type.Ptr(i32, g))
    val out  = named("out", p.Type.Ptr(i32, g))
    val flag = named("flag", p.Type.Bool1)
    val loop = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(2),
      p.Term.IntS32Const(1),
      List(
        p.Stmt.Cond(selectT(flag), List(assertStmt()), Nil),
        p.Stmt.Var(t, Some(p.Expr.Index(selectT(arr), p.Term.IntS32Const(0), i32))),
        barrierStmt,
        p.Stmt.Update(selectT(out), p.Term.IntS32Const(0), selectT(t))
      )
    )
    val stmts = lower(List(p.Arg(arr), p.Arg(out), p.Arg(flag)), List(loop, ret)).collectAll[p.Stmt]
    val decls = stmts.collect {
      case p.Stmt.Var(n, init, mutable) if n.symbol == t.symbol => (init, mutable)
    }
    assertEquals(decls, List((None, true)))
    val fenced = stmts.exists {
      case p.Stmt.Cond(_, Nil, falseBr) =>
        falseBr.exists {
          case p.Stmt.Mut(p.Term.Select(n, _, _), _) => n.symbol == t.symbol
          case _                                     => false
        }
      case _ => false
    }
    assert(fenced)
  }

  test("a barrier loop controlled by a fenced load is rejected") {
    val x    = named("x", p.Type.Bool1)
    val t    = named("t", p.Type.Bool1)
    val arr  = named("arr", p.Type.Ptr(p.Type.Bool1, g))
    val flag = named("flag", p.Type.Bool1)
    val loop = p.Stmt.While(
      selectT(x),
      List(
        p.Stmt.Cond(selectT(flag), List(assertStmt()), Nil),
        p.Stmt.Var(t, Some(p.Expr.Index(selectT(arr), p.Term.IntS32Const(0), p.Type.Bool1))),
        barrierStmt,
        p.Stmt.Mut(selectT(x), p.Expr.Alias(selectT(t)))
      )
    )
    val err = intercept[RuntimeException] {
      lower(List(p.Arg(x), p.Arg(arr), p.Arg(flag)), List(loop, ret))
    }
    assert(err.getMessage.contains("raise escaping a loop that also carries a collective barrier is unsupported"))
  }

  test("a scan-shaped barrier loop with pure induction is accepted") {
    val i    = named("i", i32)
    val t    = named("t", i32)
    val arr  = named("arr", p.Type.Ptr(i32, g))
    val out  = named("out", p.Type.Ptr(i32, g))
    val flag = named("flag", p.Type.Bool1)
    val loop = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(2),
      p.Term.IntS32Const(1),
      List(
        p.Stmt.Cond(selectT(flag), List(assertStmt()), Nil),
        p.Stmt.Var(t, Some(p.Expr.Index(selectT(arr), p.Term.IntS32Const(1), i32))),
        barrierStmt,
        p.Stmt.Update(selectT(out), p.Term.IntU32Const(0), selectT(t))
      )
    )
    val lowered = lower(List(p.Arg(arr), p.Arg(out), p.Arg(flag)), List(loop, ret))
    val vm      = Interpreter.Vm(lowered)
    val a       = vm.alloc(8L)
    val o       = vm.alloc(4L)
    val err     = vm.alloc(4L + limit)
    vm.store(a + 4, V.I(9L), i32)
    vm.call(
      p.Conventions.EntryName,
      List(errT -> V.I(err), p.Type.Ptr(i32, g) -> V.I(a), p.Type.Ptr(i32, g) -> V.I(o), p.Type.Bool1 -> V.I(0L))
    )
    assertEquals(vm.barrierCount, 2L)
    assertEquals(i32At(vm, o), 9L)
  }

  test("a barrier loop reached after an assert with tainted control is rejected") {
    val c   = named("c", p.Type.Bool1)
    val t   = named("t", p.Type.Bool1)
    val arr = named("arr", p.Type.Ptr(p.Type.Bool1, g))
    val loop = p.Stmt.While(
      selectT(c),
      List(
        p.Stmt.Var(t, Some(p.Expr.Index(selectT(arr), p.Term.IntS32Const(0), p.Type.Bool1))),
        barrierStmt,
        p.Stmt.Mut(selectT(c), p.Expr.Alias(selectT(t)))
      )
    )
    val err = intercept[RuntimeException] {
      lower(
        List(p.Arg(arr)),
        List(
          p.Stmt.Var(c, Some(p.Expr.Alias(p.Term.Bool1Const(true))), isMutable = true),
          assertStmt(),
          loop,
          ret
        )
      )
    }
    assert(err.getMessage.contains("raise escaping a loop that also carries a collective barrier is unsupported"))
  }

  test("implicit flow from a fenced load into loop control is rejected") {
    val x    = named("x", i32)
    val t    = named("t", i32)
    val go   = named("go", p.Type.Bool1)
    val gt   = named("gt", p.Type.Bool1)
    val arr  = named("arr", p.Type.Ptr(i32, g))
    val flag = named("flag", p.Type.Bool1)
    val loop = p.Stmt.While(
      selectT(go),
      List(
        p.Stmt.Cond(selectT(flag), List(assertStmt()), Nil),
        p.Stmt.Var(t, Some(p.Expr.Index(selectT(arr), p.Term.IntS32Const(0), i32))),
        p.Stmt.Mut(selectT(gt), p.Expr.IntrOp(p.Intr.LogicGt(selectT(t), p.Term.IntS32Const(0)))),
        p.Stmt.Cond(
          selectT(gt),
          List(p.Stmt.Mut(selectT(x), p.Expr.Alias(p.Term.IntS32Const(1)))),
          List(p.Stmt.Mut(selectT(x), p.Expr.Alias(p.Term.IntS32Const(2))))
        ),
        barrierStmt,
        p.Stmt.Mut(selectT(go), p.Expr.IntrOp(p.Intr.LogicNeq(selectT(x), p.Term.IntS32Const(0))))
      )
    )
    val err = intercept[RuntimeException] {
      lower(
        List(p.Arg(arr), p.Arg(flag)),
        List(
          p.Stmt.Var(x, Some(p.Expr.Alias(p.Term.IntS32Const(1))), isMutable = true),
          p.Stmt.Var(go, Some(p.Expr.Alias(p.Term.Bool1Const(true))), isMutable = true),
          p.Stmt.Var(gt, Some(p.Expr.Alias(p.Term.Bool1Const(false))), isMutable = true),
          loop,
          ret
        )
      )
    }
    assert(err.getMessage.contains("raise escaping a loop that also carries a collective barrier is unsupported"))
  }

  test("a pure-induction barrier loop after an assert is accepted") {
    val i    = named("i", i32)
    val out  = named("out", p.Type.Ptr(i32, g))
    val flag = named("flag", p.Type.Bool1)
    val loop = p.Stmt.ForRange(
      i,
      p.Term.IntS32Const(0),
      p.Term.IntS32Const(2),
      p.Term.IntS32Const(1),
      List(barrierStmt, p.Stmt.Update(selectT(out), p.Term.IntU32Const(0), selectT(i)))
    )
    val lowered =
      lower(List(p.Arg(out), p.Arg(flag)), List(p.Stmt.Cond(selectT(flag), List(assertStmt()), Nil), loop, ret))
    val vm  = Interpreter.Vm(lowered)
    val o   = vm.alloc(4L)
    val err = vm.alloc(4L + limit)
    vm.call(
      p.Conventions.EntryName,
      List(errT -> V.I(err), p.Type.Ptr(i32, g) -> V.I(o), p.Type.Bool1 -> V.I(0L))
    )
    assertEquals(vm.barrierCount, 2L)
    assertEquals(i32At(vm, o), 1L)
  }

  test("an element body holding a barrier is not a boundary") {
    val arr = named("arr", p.Type.Ptr(i32, g))
    val (cells, _) = runArray(
      1,
      List(
        StructuredExit.elementBoundary(List(assertStmt(), barrierStmt)),
        p.Stmt.Update(selectT(arr), p.Term.IntU32Const(0), p.Term.IntS32Const(7))
      )
    )
    assertEquals(cells, List(0L))
    val loop    = elementLoop(2, _ => List(StructuredExit.elementBoundary(List(assertStmt(), barrierStmt))))
    val lowered = lower(List.empty, List(loop, ret))
    val vm      = Interpreter.Vm(lowered)
    val err     = vm.alloc(4L + limit)
    vm.call(p.Conventions.EntryName, List(errT -> V.I(err)))
    assertEquals(vm.barrierCount, 2L)
  }
}
