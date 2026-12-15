package polyregion

import polyregion.ast.{CodeGen, MsgPack, PolyAST as p}
import polyregion.jvm.compiler as ct
import polyregion.jvm.runtime as rt
import polyregion.scalalang.Platforms

import java.nio.{ByteBuffer, ByteOrder}
import java.util.concurrent.{CountDownLatch, TimeUnit}
import scala.collection.mutable
import scala.compiletime.*
import scala.concurrent.duration.*
import scala.concurrent.{Await, Future}
import scala.reflect.ClassTag

object BaseSuite {

  def await[A](result: Future[A]): A = Await.result(result, 30.seconds)

  def hostProgram(name: String, args: List[p.Named], body: List[p.Stmt]): p.Program =
    p.Program(
      Some(
        p.Function(
          p.FunctionDecl(
            p.Sym(name),
            Nil,
            None,
            (p.Named("ctx", p.Spec.ContextType) :: args).map(p.Arg(_)),
            Nil,
            Nil,
            p.Type.Unit0,
            p.Function.Affinity.Host
          ),
          body,
          p.Function.Visibility.Exported,
          p.Function.FpMode.Relaxed,
          p.CallConvention.RegularCall
        )
      ),
      Nil,
      Nil
    )

  def compileHost(program: p.Program): ct.Compilation = {
    val compiler = ct.Compiler.create()
    try
      compiler.compile(
        MsgPack.encode(CodeGen.programVersioned(program)),
        true,
        ct.Options.of(ct.Target.LLVM_HOST, "native"),
        ct.Opt.O2.value
      )
    finally compiler.close()
  }

  def loadHost(name: String, compiled: ct.Compilation): Unit =
    if (!rt.Context.hostProgramLoaded(name)) rt.Context.loadHostProgram(name, compiled.program)

  def callHost(module: String, function: String, out: ByteBuffer, count: Int): Unit = {
    val data = ByteBuffer
      .allocate(12)
      .order(ByteOrder.nativeOrder)
      .putLong(Platforms.pointerOfDirectBuffer(out))
      .putInt(count)
      .array
    rt.Context.current().callHost(Array.empty, module, function, Array(rt.Type.PTR.value, rt.Type.INT.value), data)
  }

  inline def store[A](holder: mutable.ListBuffer[A])(inline f: => A): Unit = {
    inline erasedValue[A] match {
      case _: Unit => f
      case _       => holder(0) = f
    }
    ()
  }

  inline def offloadResult[A](inline ctx: rt.Context, inline deferred: Boolean = false)(
      inline f: => A
  ): Either[Throwable, A] = {
    @SuppressWarnings(Array("bonsai:as-instance-of", "scalafix:DisableSyntax.null"))
    val holder  = mutable.ListBuffer[A](null.asInstanceOf[A])
    var outcome = Option.empty[Either[Throwable, Unit]]
    val latch   = CountDownLatch(1)
    val record: scalalang.Callback[Unit] = result => {
      outcome = Some(result)
      latch.countDown()
    }
    inline if (deferred) scalalang.compiletime.offloadDeferred0(ctx, record)(store(holder)(f))
    else scalalang.compiletime.offload0(ctx, record)(store(holder)(f))
    assert(latch.await(60, TimeUnit.SECONDS))
    outcome.get.map(_ => holder(0))
  }

  inline def launch(inline ctx: rt.Context)(inline f: Unit): Unit =
    offloadResult(ctx)(f).fold(throw _, _ => ())
}

trait BaseSuite extends munit.FunSuite {

  final inline val NoOffload = false

  inline def run[A](inline ctx: rt.Context)(inline f: => A): A =
    BaseSuite.offloadResult(ctx)(f).fold(throw _, identity)

  @SuppressWarnings(Array("bonsai:inline-parameter-reuse"))
  inline def testExpr[A](inline name: String)(inline r: => A): Unit = test(name)(assertOffloadValue(offload1(r)))

  @SuppressWarnings(Array("bonsai:inline-parameter-reuse"))
  inline def testExpr[A <: AnyVal](inline r: A)(using C: ClassTag[A]): Unit =
    test(s"${C.runtimeClass}=${codeOf(r)}=$r")(assertOffloadValue(offload1(r)))

  @SuppressWarnings(Array("bonsai:inline-parameter-reuse"))
  inline def testDeferred[A](inline name: String)(inline r: => A): Unit =
    test(name)(assertOffloadValue(offloadDeferred1(r)))

  @SuppressWarnings(Array("bonsai:inline-parameter-reuse"))
  inline def testCapture[A](inline name: String)(inline r: => A): Unit = testExpr(name)(r)

  inline def unrollInclusive(inline n: Int)(inline f: Int => Unit): Unit = {
    if (n >= 0) f(n)
    if (n > 0)
      unrollInclusive(n - 1)(f)
  }

  enum AssertTarget {
    case JDK, Offload

    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    inline def offload0(inline f: => Any): Unit = this match {
      case AssertTarget.JDK => f
      case AssertTarget.Offload =>
        import polyregion.scalalang.blocking.Host
        BaseSuite.offloadResult(Host.context) { f; () }.fold(throw _, _ => ())
    }

    inline def offload1[A](inline f: => A): A = this match {
      case AssertTarget.JDK => f
      case AssertTarget.Offload =>
        import polyregion.scalalang.blocking.Host
        BaseSuite.offloadResult(Host.context)(f).fold(throw _, identity)
    }

    inline def offloadDeferred1[A](inline f: => A): A = this match {
      case AssertTarget.JDK => f
      case AssertTarget.Offload =>
        import polyregion.scalalang.blocking.Host
        BaseSuite.offloadResult(Host.context, deferred = true)(f).fold(throw _, identity)
    }
  }

  @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
  inline def offload0(using inline target: AssertTarget)(inline f: => Any): Unit = target.offload0(f)

  inline def offload1[A](using inline target: AssertTarget)(inline f: => A): A = target.offload1(f)

  inline def offloadDeferred1[A](using inline target: AssertTarget)(inline f: => A): A = target.offloadDeferred1(f)

  @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
  inline def offloadFailure(inline f: => Any): Option[Throwable] = {
    import polyregion.scalalang.blocking.Host
    BaseSuite.offloadResult(Host.context, deferred = true) { f; () }.left.toOption
  }

  @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
  inline def offloadThenReference[A](inline f: AssertTarget ?=> A): (Option[A], A) = {
    // Run Offload BEFORE JDK so the JDK reference run doesn't pre-mutate captured state that the
    // Offload kernel would otherwise see in its by-value capture snapshot.
    val actual =
      if (!NoOffload) Some(f(using AssertTarget.Offload))
      else None
    val expected =
      try f(using AssertTarget.JDK)
      catch {
        case e: Throwable => fail("offload reference expression failed to execute", e)
      }
    (actual, expected)
  }

  inline def assertOffloadValue[A](inline f: AssertTarget ?=> A): Unit = {
    val (actual, expected) = offloadThenReference(f)
    // Use bit-level self-equality so NaN doesn't trip the precheck (NaN != NaN by IEEE-754).
    assertValEquals(expected, expected)
    actual.foreach(a => assertValEquals(a, expected))
  }

  inline def assertOffloadEffect(inline f: AssertTarget ?=> Unit): Unit = {
    try f(using AssertTarget.JDK)
    catch {
      case e: Throwable => throw AssertionError("offload reference expression failed to execute", e)
    }
    if (!NoOffload) {
      f(using AssertTarget.Offload)
    }
  }

  inline def assertValEquals[A](inline actual: A, inline expected: A): Unit =
    inline (actual.asMatchable, expected.asMatchable) match {
      case (a: Float, e: Float) => //
        assertEquals(java.lang.Float.floatToIntBits(a), java.lang.Float.floatToIntBits(e))
      case (a: Double, e: Double) => //
        assertEquals(java.lang.Double.doubleToLongBits(a), java.lang.Double.doubleToLongBits(e))
      case (a, e) => //
        assertEquals(a, e)
    }

  // Compare two floating-point values with a ULP tolerance: useful for intrinsics whose
  // host (libm) and reference (JDK StrictMath) implementations are correctly rounded but
  // differ by a handful of last-place units (e.g. `hypot`).
  def assertValEqualsUlps(actual: Double, expected: Double, maxUlps: Long): Unit = {
    def ordered(value: Double): Long = {
      val bits = java.lang.Double.doubleToLongBits(value)
      if (bits < 0L) Long.MinValue - bits else bits
    }
    val same =
      if (actual.isNaN && expected.isNaN) true
      else if (actual.isInfinite || expected.isInfinite) actual == expected
      else (ordered(actual) - ordered(expected)).abs <= maxUlps
    if (!same) fail(s"Expected $expected within $maxUlps ULPs, got $actual (Δ=${actual - expected})")
  }

  /** Like `assertOffloadValue`, but allows the offload result to differ from the JDK reference by up to `maxUlps`
    * last-place units. Use for intrinsics where host libm and JDK StrictMath are correctly rounded but disagree on the
    * last bit.
    */
  inline def assertOffloadValueUlps(inline f: AssertTarget ?=> Double, maxUlps: Int): Unit = {
    val (actual, expected) = offloadThenReference(f)
    actual.foreach(assertValEqualsUlps(_, expected, maxUlps.toLong))
  }

}
