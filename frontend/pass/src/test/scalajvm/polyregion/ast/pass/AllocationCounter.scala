package polyregion.ast.pass

import java.lang.management.ManagementFactory

import com.sun.management.ThreadMXBean

object AllocationCounter {

  private val bean = ManagementFactory.getThreadMXBean match {
    case b: ThreadMXBean => b
    case other           => throw IllegalStateException(s"no allocation counters on $other")
  }

  def enable(): Unit = {
    assert(bean.isThreadAllocatedMemorySupported)
    bean.setThreadAllocatedMemoryEnabled(true)
    assert(bean.isThreadAllocatedMemoryEnabled)
  }

  @SuppressWarnings(Array("scalafix:DisableSyntax.var", "scalafix:PublicSignatures.tuple-type"))
  def allocated(iterations: Int)(run: () => Long): (Long, Long) = {
    run()
    val before    = bean.getCurrentThreadAllocatedBytes
    var checksum  = 0L
    var iteration = 0
    while (iteration < iterations) {
      checksum += run()
      iteration += 1
    }
    checksum -> (bean.getCurrentThreadAllocatedBytes - before)
  }

  def median(values: List[Long]): Long = values.sorted.apply(values.size / 2)
}
