package polyregion

import polyregion.ProgramFixtures.select
import polyregion.ast.{CodeGen, MsgPack, PolyAST as p}
import polyregion.jvm.compiler as ct
import polyregion.jvm.runtime as rt
import polyregion.scalalang.{blocking, future}

import java.nio.{ByteBuffer, ByteOrder}
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.{CompletableFuture, CountDownLatch, TimeUnit}
import scala.concurrent.{Await, Future}
import scala.concurrent.duration.*

@SuppressWarnings(Array("scalafix:DisableSyntax.var", "scalafix:DisableSyntax.null"))
class ResidencySuite extends munit.FunSuite {

  private val IntPtr = p.Type.Ptr(p.Type.IntS32, p.Type.Space.Global)

  private def bumpProgram: p.Program = {
    val (out, outRef) = select(IntPtr, "out")
    val (by, byRef)   = select(p.Type.IntS32, "by")
    val (gid, gidRef) = select(p.Type.IntU32, "gid")
    val (idx, idxRef) = select(p.Type.IntS32, "idx")
    val (cur, curRef) = select(p.Type.IntS32, "cur")
    val (nxt, nxtRef) = select(p.Type.IntS32, "nxt")
    val body = List(
      p.Stmt.Var(gid, Some(p.Expr.SpecOp(p.Spec.GpuGlobalIdx(p.Term.IntU32Const(0))))),
      p.Stmt.Var(idx, Some(p.Expr.Cast(gidRef, p.Type.IntS32))),
      p.Stmt.Var(cur, Some(p.Expr.Index(outRef, idxRef, p.Type.IntS32))),
      p.Stmt.Var(nxt, Some(p.Expr.IntrOp(p.Intr.Add(curRef, byRef, p.Type.IntS32)))),
      p.Stmt.Update(outRef, idxRef, nxtRef),
      p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
    )
    ProgramFixtures.offloadEntry("bump", List(out, by), body)
  }

  private def compile(target: ct.Target, arch: String): ct.Compilation = {
    val compiler = ct.Compiler.create()
    try
      compiler.compile(
        MsgPack.encode(CodeGen.programVersioned(bumpProgram)),
        false,
        ct.Options.of(target, arch),
        ct.Opt.O3.value
      )
    finally compiler.close()
  }

  private val rows = DeviceRow.all

  private def direct(bytes: Int): ByteBuffer = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder)

  private def ints(n: Int, f: Int => Int): ByteBuffer = {
    val b = direct(n * 4)
    (0 until n).foreach(i => b.putInt(i * 4, f(i)))
    b
  }

  private def contents(b: ByteBuffer): List[Int] = (0 until b.capacity / 4).map(i => b.getInt(i * 4)).toList

  private def await[A](result: Future[A]): A = Await.result(result, 30.seconds)

  private class Fixture(val ctx: rt.Context, val image: rt.ModuleImage) {
    val residency: rt.Residency = ctx.residency()

    def bump(pointer: Long, n: Int, by: Int): Unit = {
      val types = Array(rt.Type.PTR.value, rt.Type.INT.value)
      val data  = ByteBuffer.allocate(12).order(ByteOrder.nativeOrder).putLong(pointer).putInt(by).array
      assertEquals(ctx.select(Array(image)), 0)
      ctx.launch(Array(image), image.name, "bump", types, data, rt.Policy(rt.Dim3(n, 1, 1)))
    }

    def await(start: rt.Completion => Unit): Throwable = {
      val latch   = CountDownLatch(1)
      var failure = Option.empty[Throwable]
      start { f =>
        failure = Option(f); latch.countDown()
      }
      assert(latch.await(30, TimeUnit.SECONDS), "completion never ran")
      failure.orNull
    }
  }

  private def withRow(row: DeviceRow)(f: Fixture => Unit): Unit = row.device match {
    case None => assume(cond = false, s"no ${row.label} device in the catalogue")
    case Some(device) =>
      val c     = compile(row.target, row.arch)
      val image = rt.ModuleImage(s"bump@${row.label}", row.target, c.features, c.program)
      val ctx   = rt.Context.create(device)
      try f(Fixture(ctx, image))
      finally ctx.close()
  }

  rows.foreach { row =>
    test(s"[${row.label}] upload, launch and download round-trip a buffer") {
      withRow(row) { fx =>
        val buffer = ints(64, identity)
        val ptr    = fx.residency.upload(buffer, _ => ())
        assertNotEquals(ptr, 0L)
        fx.bump(ptr, 64, 3)
        assertEquals(fx.await(fx.residency.download(buffer, _)), null)
        assertEquals(contents(buffer), (0 until 64).map(_ + 3).toList)
        fx.residency.release(buffer)
        assertEquals(fx.residency.devicePointer(buffer), 0L)
      }
    }

    test(s"[${row.label}] completions run once, in order, off the calling thread") {
      withRow(row) { fx =>
        val a, b   = ints(16, identity)
        val order  = java.util.Collections.synchronizedList(java.util.ArrayList[String]())
        val calls  = AtomicInteger()
        val caller = Thread.currentThread
        val done   = CountDownLatch(4)
        def record(name: String): rt.Completion = failure => {
          assertEquals(failure, null)
          assertNotEquals(Thread.currentThread, caller)
          order.add(name); calls.incrementAndGet(); done.countDown()
        }
        fx.residency.upload(a, record("upload a"))
        fx.residency.upload(b, record("upload b"))
        fx.residency.download(a, record("download a"))
        fx.residency.download(b, record("download b"))
        assert(done.await(30, TimeUnit.SECONDS))
        Thread.sleep(100)
        assertEquals(calls.get, 4)
        assertEquals(order.toArray.toList, List("upload a", "upload b", "download a", "download b"))
      }
    }

    test(s"[${row.label}] a second upload re-uploads the same allocation") {
      withRow(row) { fx =>
        val buffer = ints(8, identity)
        val first  = fx.residency.upload(buffer, _ => ())
        (0 until 8).foreach(i => buffer.putInt(i * 4, 100 + i))
        val second = fx.residency.upload(buffer, _ => ())
        assertEquals(second, first)
        fx.bump(second, 8, 1)
        assertEquals(fx.await(fx.residency.download(buffer, _)), null)
        assertEquals(contents(buffer), (0 until 8).map(_ + 101).toList)
        fx.residency.release(buffer)
      }
    }

    test(s"[${row.label}] unregistered buffers are rejected") {
      withRow(row) { fx =>
        val buffer = ints(4, identity)
        intercept[IllegalArgumentException](fx.residency.download(buffer, _ => ()))
        intercept[IllegalArgumentException](fx.residency.release(buffer))
        intercept[IllegalArgumentException](fx.residency.upload(ByteBuffer.allocate(16), _ => ()))
        fx.residency.upload(buffer, _ => ())
        fx.residency.release(buffer)
        intercept[IllegalArgumentException](fx.residency.release(buffer))
      }
    }

    test(s"[${row.label}] a closed context fails operations through the completion") {
      withRow(row) { fx =>
        val buffer = ints(4, identity)
        fx.ctx.close()
        val failure = fx.await(c => assertEquals(fx.residency.upload(buffer, c), 0L))
        failure match {
          case _: rt.PolyregionRuntimeException => ()
          case other                            => fail(String.valueOf(other))
        }
        assert(failure.getMessage.endsWith(" is closed"), failure.getMessage)
      }
    }

    test(s"[${row.label}] a scope uploads once, writes back once, and launches share the copy") {
      withRow(row) { fx =>
        val n         = 32
        val launches  = 5
        val xs, ys    = Array.range(0, n)
        val before    = fx.residency.stats()
        val ctxBefore = fx.ctx.stats()
        fx.ctx.resident(
          Array[AnyRef](xs, ys),
          (scope: rt.Residency.Scope) => {
            (0 until launches).foreach(_ => fx.bump(scope.pointer(xs), n, 1))
            fx.bump(scope.pointer(ys), n, 10)
          }
        )
        val after = fx.residency.stats()
        assertEquals(after.uploads - before.uploads, 2L)
        assertEquals(after.downloads - before.downloads, 2L)
        assertEquals(after.releases - before.releases, 2L)
        assertEquals(after.stagedIn - before.stagedIn, 2L)
        assertEquals(after.stagedOut - before.stagedOut, 2L)
        assertEquals(xs.toList, (0 until n).map(_ + launches).toList)
        assertEquals(ys.toList, (0 until n).map(_ + 10).toList)
        if (!fx.ctx.sharedAddressSpace) {
          val ctxAfter = fx.ctx.stats()
          assertEquals(ctxAfter.hostToDevice - ctxBefore.hostToDevice, 2L)
          assertEquals(ctxAfter.deviceToHost - ctxBefore.deviceToHost, 2L)
        }
        assertEquals(fx.residency.devicePointer(xs), 0L)
      }
    }

    test(s"[${row.label}] outside a scope every launch copies") {
      withRow(row) { fx =>
        val n        = 32
        val launches = 5
        val xs       = Array.range(0, n)
        val before   = fx.residency.stats()
        (0 until launches).foreach { _ =>
          fx.ctx.resident(Array[AnyRef](xs), (scope: rt.Residency.Scope) => fx.bump(scope.pointer(xs), n, 1))
        }
        val after = fx.residency.stats()
        assertEquals(after.uploads - before.uploads, launches.toLong)
        assertEquals(after.downloads - before.downloads, launches.toLong)
        assertEquals(xs.toList, (0 until n).map(_ + launches).toList)
      }
    }

    test(s"[${row.label}] a scope writes back when the body throws") {
      withRow(row) { fx =>
        val n  = 16
        val xs = Array.range(0, n)
        val e = intercept[IllegalStateException] {
          fx.ctx.resident(
            Array[AnyRef](xs),
            (scope: rt.Residency.Scope) => {
              fx.bump(scope.pointer(xs), n, 7)
              throw IllegalStateException("body")
            }
          )
        }
        assertEquals(e.getMessage, "body")
        assertEquals(xs.toList, (0 until n).map(_ + 7).toList)
        assertEquals(fx.residency.devicePointer(xs), 0L)
      }
    }

    test(s"[${row.label}] a host write inside a scope is overwritten by the write-back") {
      withRow(row) { fx =>
        val n  = 8
        val xs = Array.range(0, n)
        fx.ctx.resident(
          Array[AnyRef](xs),
          (scope: rt.Residency.Scope) => {
            xs.indices.foreach(i => xs(i) = -1)
            fx.bump(scope.pointer(xs), n, 1)
          }
        )
        assertEquals(xs.toList, (0 until n).map(_ + 1).toList)
      }
    }

    test(s"[${row.label}] an explicit upload inside a scope uploads the host write") {
      withRow(row) { fx =>
        val n  = 8
        val xs = Array.range(0, n)
        fx.ctx.resident(
          Array[AnyRef](xs),
          (scope: rt.Residency.Scope) => {
            xs.indices.foreach(i => xs(i) = 50 + i)
            scope.upload(xs)
            fx.bump(scope.pointer(xs), n, 1)
          }
        )
        assertEquals(xs.toList, (0 until n).map(_ + 51).toList)
      }
    }

    test(s"[${row.label}] a nested scope reuses the outer residents") {
      withRow(row) { fx =>
        val n      = 8
        val xs     = Array.range(0, n)
        val before = fx.residency.stats()
        fx.ctx.resident(
          Array[AnyRef](xs),
          (outer: rt.Residency.Scope) => {
            val pointer = outer.pointer(xs)
            fx.ctx.resident(
              Array[AnyRef](xs),
              (inner: rt.Residency.Scope) => {
                assertEquals(inner.pointer(xs), pointer)
                fx.bump(inner.pointer(xs), n, 1)
              }
            )
            assertEquals(fx.residency.devicePointer(xs), pointer)
            fx.bump(pointer, n, 1)
          }
        )
        val after = fx.residency.stats()
        assertEquals(after.uploads - before.uploads, 1L)
        assertEquals(after.downloads - before.downloads, 1L)
        assertEquals(xs.toList, (0 until n).map(_ + 2).toList)
      }
    }

    test(s"[${row.label}] a scope over a direct buffer stages nothing") {
      withRow(row) { fx =>
        val n      = 8
        val buffer = ints(n, identity)
        val before = fx.residency.stats()
        fx.ctx.resident(Array[AnyRef](buffer), (scope: rt.Residency.Scope) => fx.bump(scope.pointer(buffer), n, 4))
        val after = fx.residency.stats()
        assertEquals(after.stagedIn - before.stagedIn, 0L)
        assertEquals(after.stagedOut - before.stagedOut, 0L)
        assertEquals(contents(buffer), (0 until n).map(_ + 4).toList)
      }
    }

    test(s"[${row.label}] a scope rejects unsupported residents") {
      withRow(row) { fx =>
        intercept[IllegalArgumentException](
          fx.ctx.resident(Array[AnyRef]("string"), (_: rt.Residency.Scope) => ())
        )
        intercept[IllegalArgumentException](
          fx.ctx.resident(Array[AnyRef](ByteBuffer.allocate(4)), (_: rt.Residency.Scope) => ())
        )
      }
    }

    test(s"[${row.label}] a public copy completes on the residency thread with the bytes moved") {
      withRow(row) { fx =>
        val source = ints(16, _ + 5)
        val back   = direct(64)
        val remote = fx.ctx.malloc(64)
        try {
          var thread = ""
          assertEquals(
            fx.await(c =>
              fx.ctx.copyToDevice(source, remote, 64, f => { thread = Thread.currentThread.getName; c.complete(f) })
            ),
            null
          )
          assertEquals(thread, "polyregion-residency")
          assertEquals(fx.await(c => fx.ctx.copyFromDevice(remote, back, 64, c)), null)
          assertEquals(contents(back), (0 until 16).map(_ + 5).toList)
        } finally fx.ctx.free(remote)
      }
    }

    test(s"[${row.label}] a completion that throws goes to the uncaught exception handler") {
      withRow(row) { fx =>
        val seen     = java.util.concurrent.LinkedBlockingQueue[Throwable]()
        val previous = Thread.getDefaultUncaughtExceptionHandler
        Thread.setDefaultUncaughtExceptionHandler((_, e) => seen.add(e))
        try {
          val buffer = ints(4, identity)
          fx.residency.upload(buffer, _ => throw IllegalStateException("completion"))
          val reported = seen.poll(30, TimeUnit.SECONDS)
          assert(reported != null && reported.getMessage == "completion", String.valueOf(reported))
          assertEquals(fx.await(fx.residency.download(buffer, _)), null)
          fx.residency.release(buffer)
        } finally Thread.setDefaultUncaughtExceptionHandler(previous)
      }
    }

    test(s"[${row.label}] blocking on the residency from a completion fails fast") {
      withRow(row) { fx =>
        val buffer  = ints(4, identity)
        val outcome = java.util.concurrent.LinkedBlockingQueue[Either[Throwable, Unit]]()
        fx.residency.upload(
          buffer,
          _ =>
            outcome.add(
              try Right(blocking.download(fx.ctx, buffer))
              catch { case e: Throwable => Left(e) }
            )
        )
        val result = outcome.poll(30, TimeUnit.SECONDS)
        assert(result != null, "the completion never returned")
        result match {
          case Left(_: IllegalStateException) => ()
          case other                          => fail(String.valueOf(other))
        }
        fx.residency.release(buffer)
      }
    }

    test(s"[${row.label}] the future adapter does not block the completion thread") {
      withRow(row) { fx =>
        val buffer  = ints(4, identity)
        val done    = CountDownLatch(1)
        var failure = Option.empty[Throwable]
        var pending = Option.empty[Future[Unit]]
        fx.residency.upload(
          buffer,
          _ => {
            try pending = Some(future.download(fx.ctx, buffer))
            catch { case e: Throwable => failure = Some(e) }
            done.countDown()
          }
        )
        assert(done.await(30, TimeUnit.SECONDS), "the completion never ran")
        assertEquals(failure.map(_.toString), None)
        await(pending.get)
        fx.residency.release(buffer)
      }
    }

    test(s"[${row.label}] a buffer is resident on one context at a time") {
      withRow(row) { fx =>
        val other  = rt.Context.create(row.device.get)
        val buffer = ints(4, identity)
        try {
          fx.residency.upload(buffer, _ => ())
          assertEquals(rt.Residency.ownerOf(buffer), fx.residency)
          val e = intercept[IllegalArgumentException](other.residency.upload(buffer, _ => ()))
          assert(e.getMessage.startsWith("Already resident on another context"), e.getMessage)
          fx.residency.release(buffer)
          assertEquals(rt.Residency.ownerOf(buffer), null)
          assertNotEquals(other.residency.upload(buffer, _ => ()), 0L)
          other.residency.release(buffer)
        } finally other.close()
      }
    }

    test(s"[${row.label}] concurrent upload, download and release of shared buffers stay consistent") {
      withRow(row) { fx =>
        val buffers  = Array.fill(4)(ints(64, identity))
        val failures = java.util.concurrent.ConcurrentLinkedQueue[Throwable]()
        val threads = (0 until 8).map { t =>
          Thread(
            (
                () =>
                  try
                    (0 until 300).foreach { i =>
                      val b = buffers((t + i) % buffers.length)
                      try
                        (i % 3) match {
                          case 0 => fx.residency.upload(b, _ => ())
                          case 1 => fx.residency.download(b, _ => ())
                          case _ => fx.residency.release(b)
                        }
                      catch { case _: IllegalArgumentException => () }
                    }
                  catch { case e: Throwable => failures.add(e) }
            ): Runnable
          )
        }
        threads.foreach(_.start())
        threads.foreach(_.join(120000))
        assert(threads.forall(!_.isAlive), "a worker never finished")
        assertEquals(failures.toString, "[]")
        fx.residency.releaseAll()
        buffers.foreach(b => assertEquals(fx.residency.devicePointer(b), 0L))
        assertEquals(fx.await(fx.residency.uploadAll(_)), null)
      }
    }

    test(s"[${row.label}] the blocking adapter completes and fails") {
      withRow(row) { fx =>
        val buffer = ints(8, identity)
        blocking.upload(fx.ctx, buffer)
        fx.bump(fx.residency.devicePointer(buffer), 8, 1)
        blocking.download(fx.ctx, buffer)
        assertEquals(contents(buffer), (0 until 8).map(_ + 1).toList)
        blocking.release(fx.ctx, buffer)
        intercept[IllegalArgumentException](blocking.download(fx.ctx, buffer))
        fx.ctx.close()
        intercept[rt.PolyregionRuntimeException](blocking.upload(fx.ctx, ints(4, identity)))
      }
    }

    test(s"[${row.label}] the future adapter completes and fails") {
      withRow(row) { fx =>
        val buffer = ints(8, identity)
        await(future.upload(fx.ctx, buffer))
        fx.bump(fx.residency.devicePointer(buffer), 8, 2)
        await(future.download(fx.ctx, buffer))
        assertEquals(contents(buffer), (0 until 8).map(_ + 2).toList)
        future.release(fx.ctx, buffer)
        fx.ctx.close()
        intercept[rt.PolyregionRuntimeException](await(future.upload(fx.ctx, ints(4, identity))))
      }
    }

    test(s"[${row.label}] the CompletableFuture adapter completes and fails") {
      withRow(row) { fx =>
        val buffer = ints(8, identity)
        polyregion.javalang.ResidencyFutures.upload(fx.residency, buffer).get(30, TimeUnit.SECONDS)
        fx.bump(fx.residency.devicePointer(buffer), 8, 3)
        polyregion.javalang.ResidencyFutures.download(fx.residency, buffer).get(30, TimeUnit.SECONDS)
        assertEquals(contents(buffer), (0 until 8).map(_ + 3).toList)
        fx.residency.release(buffer)
        fx.ctx.close()
        val failed: CompletableFuture[Void] =
          polyregion.javalang.ResidencyFutures.upload(fx.residency, ints(4, identity))
        val e = intercept[java.util.concurrent.ExecutionException](failed.get(30, TimeUnit.SECONDS))
        e.getCause match {
          case _: rt.PolyregionRuntimeException => ()
          case other                            => fail(String.valueOf(other))
        }
      }
    }
  }
}
