package polyregion

import polyregion.jvm.runtime as rt
import polyregion.scalalang.*

import scala.compiletime.testing.typeCheckErrors

@SuppressWarnings(Array("scalafix:DisableSyntax.null"))
trait HostArrayBase extends munit.FunSuite {

  protected def ctx: rt.Context
  protected def available: Boolean = true

  private val Large = 1 << 18

  private def fill(xs: rt.IntHostArray, base: Int): Unit = {
    var i = 0
    while (i < xs.length()) { xs.set(i, base + i); i += 1 }
  }

  private def expected(n: Int, base: Int): List[Int] = (0 until n).map(_ + base).toList

  private def copyDirect(xs: rt.IntHostArray, out: Array[Int]): Unit =
    launch.call[Unit]("spectra:spectra.copy", ctx, xs, out.length, out)

  private def bump(xs: Buffer[Int]): Unit = {
    var outcome = Option.empty[Either[Throwable, Unit]]
    compiletime.offload0(ctx, result => outcome = Some(result)) {
      var i = 0
      while (i < xs.length) { xs(i) = xs(i) + 1; i += 1 }
      ()
    }
    outcome.get.fold(throw _, identity)
  }

  test("a reflected array is a direct launch argument") {
    assume(available, "no matching device")
    val xs = rt.HostArray.ofInt(ctx, Large)
    try {
      fill(xs, 1)
      val out = Array.ofDim[Int](Large)
      copyDirect(xs, out)
      assertEquals(out.toList, expected(Large, 1))
    } finally xs.close()
  }

  test("a host write between two launches reuses the mirror") {
    assume(available, "no matching device")
    val xs  = rt.HostArray.ofInt(ctx, Large)
    val out = Array.ofDim[Int](Large)
    try {
      fill(xs, 1)
      copyDirect(xs, out)
      assertEquals(out(0), 1)
      val mirrors = ctx.stats().mirrorAllocations
      if (!ctx.sharedAddressSpace()) assert(mirrors > 0, "no mirror was created for the reflected argument")
      fill(xs, 1000)
      copyDirect(xs, out)
      assertEquals(out.toList, expected(Large, 1000))
      if (!ctx.sharedAddressSpace()) assertEquals(ctx.stats().mirrorAllocations, mirrors)
    } finally xs.close()
  }

  test("a reflected buffer built from a host array is captured") {
    assume(available, "no matching device")
    val xs = rt.HostArray.ofInt(ctx, Large)
    try {
      fill(xs, 7)
      val buffer: Buffer[Int] = Buffer.fromHostArray(xs)
      bump(buffer)
      assertEquals((0 until Large).map(buffer).toList, expected(Large, 8))
      fill(xs, 20)
      bump(buffer)
      assertEquals((0 until Large).map(buffer).toList, expected(Large, 21))
    } finally xs.close()
  }

  test("device results in a reflected buffer are visible through host reads") {
    assume(available, "no matching device")
    val xs = rt.HostArray.ofInt(ctx, 64)
    try {
      fill(xs, 3)
      val buffer: Buffer[Int] = Buffer.fromHostArray(xs)
      bump(buffer)
      assertEquals(buffer(0), 4)
      assertEquals(buffer(63), 67)
      assertEquals(xs.getInt(0), 4)
    } finally xs.close()
  }

  test("close frees the reflected block once") {
    assume(available, "no matching device")
    val before = ctx.stats().hostBlocks
    val xs     = rt.HostArray.ofInt(ctx, 64)
    try {
      fill(xs, 1)
      val out = Array.ofDim[Int](64)
      copyDirect(xs, out)
      assertEquals(ctx.stats().hostBlocks, before + 1)
    } finally xs.close()
    assertEquals(ctx.stats().hostBlocks, before)
    xs.close()
    assertEquals(ctx.stats().hostBlocks, before)
  }

  test("access after close fails") {
    assume(available, "no matching device")
    val xs = rt.HostArray.ofInt(ctx, 16)
    val buffer =
      try Buffer.fromHostArray(xs)
      finally xs.close()
    val read = intercept[IllegalStateException](buffer(0))
    assert(read.getMessage.contains("closed"), read.getMessage)
    val write = intercept[IllegalStateException](buffer.update(idx = 0, elem = 1))
    assert(write.getMessage.contains("closed"), write.getMessage)
    val error = intercept[IllegalStateException](xs.getInt(0))
    assert(error.getMessage.contains("closed"), error.getMessage)
  }

  test("one host array used twice is prepared once") {
    assume(available, "no matching device")
    val xs = rt.HostArray.ofInt(ctx, Large)
    try {
      fill(xs, 7)
      val a: Buffer[Int] = Buffer.fromHostArray(xs)
      val b: Buffer[Int] = Buffer.fromHostArray(xs)
      var outcome        = Option.empty[Either[Throwable, Unit]]
      compiletime.offload0(ctx, result => outcome = Some(result)) {
        a(0) = a(0) + 1
        b(1) = b(1) + 2
        ()
      }
      outcome.get.fold(throw _, identity)
      assertEquals(xs.getInt(0), 8)
      assertEquals(xs.getInt(1), 10)
      val out = Array.ofDim[Int](Large)
      launch.call[Unit]("spectra:spectra.copy", ctx, xs, xs.length, xs)
      launch.call[Unit]("spectra:spectra.copy", ctx, xs, xs.length, out)
      assertEquals(out.toList, expected(Large, 7).updated(0, 8).updated(1, 10))
    } finally xs.close()
  }

  test("dropping the last user reference during a launch keeps the storage alive") {
    assume(available, "no matching device")
    val before                = ctx.stats().hostBlocks
    var held: rt.IntHostArray = rt.HostArray.ofInt(ctx, Large)
    fill(held, 9)
    val out = Array.ofDim[Int](Large)
    LaunchRuntime.afterPack = () => held = null
    try copyDirect(held, out)
    finally LaunchRuntime.afterPack = () => ()
    assertEquals(out.toList, expected(Large, 9))
    val deadline = System.nanoTime() + 10_000_000_000L
    while (ctx.stats().hostBlocks > before && System.nanoTime() < deadline) {
      System.gc()
      Thread.sleep(20)
    }
    assertEquals(ctx.stats().hostBlocks, before)
  }

  test("a raw host array capture is refused") {
    val errors = typeCheckErrors("""
      import polyregion.scalalang.*
      import polyregion.scalalang.blocking.Host
      import polyregion.jvm.runtime as rt
      val xs = rt.HostArray.ofInt(Host.context, 16)
      compiletime.offload0(Host.context, _ => ()) { xs.set(0, xs.getInt(0) + 1); () }
    """)
    assert(
      errors.exists(error => error.message.contains("IntHostArray") && error.message.contains("undefined function")),
      errors.map(_.message).mkString("\n")
    )
  }

  test("a buffer from a host array exposes its storage") {
    assume(available, "no matching device")
    val xs = rt.HostArray.ofInt(ctx, 32)
    try {
      fill(xs, 5)
      val buffer = Buffer.fromHostArray(xs)
      assertEquals(buffer.length, 32)
      assertEquals(buffer(0), 5)
      buffer.update(idx = 1, elem = 9)
      assertEquals(xs.getInt(1), 9)
      assertEquals(buffer.backing.capacity(), 32 * 4)
    } finally xs.close()
  }
}
