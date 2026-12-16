package polyregion.scalalang

import polyregion.jvm.runtime as rt

import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.{CountDownLatch, TimeUnit}

@SuppressWarnings(Array("scalafix:DisableSyntax.null"))
class LaunchRuntimeSuite extends munit.FunSuite {

  private class FixedBundle(program: String, hostOnly: Boolean, refused: Option[rt.LoadOutcome])
      extends rt.LaunchBundle(
        program,
        () => Array.emptyByteArray,
        () => Array.empty[rt.ModuleImage],
        hostOnly
      ) {
    override def refusal(ctx: rt.Context): rt.LoadOutcome = refused.orNull
  }

  private def bundle(program: String, hostOnly: Boolean): rt.LaunchBundle = FixedBundle(program, hostOnly, None)

  private def refusedSite(outcomes: rt.LoadOutcome*): LaunchRuntime.Site = {
    val bundles: Array[rt.LaunchBundle] =
      outcomes.zipWithIndex.map((o, i) => FixedBundle(s"g$i", hostOnly = false, Some(o))).toArray
    LaunchRuntime.Site(
      s"refused-${outcomes.mkString("-")}",
      bundles,
      polyregion.jvm.marshal.TypeLayout.encodeAll(java.util.List.of())
    )
  }

  test("a concurrent first use waits for the load in progress") {
    val started  = CountDownLatch(1)
    val release  = CountDownLatch(1)
    val reloaded = AtomicBoolean(false)
    val loader = Thread(() =>
      rt.HostPrograms.ensureLoaded(
        "concurrent-first-use",
        () => false,
        () => {
          started.countDown()
          if (!release.await(60, TimeUnit.SECONDS))
            throw new IllegalStateException("the load was not released")
        }
      )
    )
    loader.start()
    val startedInTime = started.await(60, TimeUnit.SECONDS)
    assert(startedInTime, "the load did not start")
    val waiter =
      Thread(() => rt.HostPrograms.ensureLoaded("concurrent-first-use", () => false, () => reloaded.set(true)))
    waiter.start()
    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
    while (waiter.isAlive && waiter.getState != Thread.State.WAITING && System.nanoTime() < deadline)
      Thread.onSpinWait()
    val seen = waiter.getState
    release.countDown()
    loader.join()
    waiter.join(TimeUnit.SECONDS.toMillis(15))
    assert(!waiter.isAlive, s"the waiter hangs (seen $seen): ${waiter.getStackTrace.mkString("\n  ")}")
    assert(!reloaded.get, "the program is loaded twice")
  }

  test("a failed load is retried by the next call") {
    val attempts = java.util.concurrent.atomic.AtomicInteger(0)
    intercept[IllegalStateException](
      rt.HostPrograms.ensureLoaded(
        "failed-load",
        () => false,
        () => throw IllegalStateException("load failed")
      )
    )
    rt.HostPrograms.ensureLoaded("failed-load", () => false, () => { attempts.incrementAndGet(); () })
    assertEquals(attempts.get, 1)
  }

  test("a host-only variant is the fallback after every device variant") {
    val host   = bundle("host-only", hostOnly = true)
    val device = bundle("device", hostOnly = false)
    val site =
      LaunchRuntime.Site(
        "ordering",
        Array[rt.LaunchBundle](host, device),
        polyregion.jvm.marshal.TypeLayout.encodeAll(java.util.List.of())
      )
    assertEquals(site.select(null).program, "device")
  }

  test("a site refused only for lacking features raises a capability gap") {
    import rt.LoadOutcome.*
    intercept[rt.CapabilityGapException](refusedSite(LACKS).select(null))
    intercept[rt.CapabilityGapException](refusedSite(FORMAT, LACKS).select(null))
    intercept[rt.CapabilityGapException](refusedSite(LACKS, LACKS, FORMAT).select(null))
  }

  test("a site refused on format alone or blocked anywhere raises a plain runtime exception") {
    import rt.LoadOutcome.*
    List(refusedSite(FORMAT), refusedSite(LACKS, UNPREPARED), refusedSite(NO_DEVICE, LACKS), refusedSite()).foreach {
      site =>
        intercept[rt.PolyregionRuntimeException](site.select(null)) match {
          case gap: rt.CapabilityGapException => fail(gap.toString)
          case _                              => ()
        }
    }
  }

  test("a launch keeps its scalar arguments reachable until the marshal closes") {
    val marshal = LaunchRuntime.marshal(
      LaunchRuntime.Site("scalars", Array.empty, polyregion.jvm.marshal.TypeLayout.encodeAll(java.util.List.of())),
      rt.Context.current()
    )
    try {
      LaunchRuntime.scalar(marshal, 'I', 7)
      assertEquals(marshal.stagedBuffers, 1)
    } finally marshal.close()
  }
}
