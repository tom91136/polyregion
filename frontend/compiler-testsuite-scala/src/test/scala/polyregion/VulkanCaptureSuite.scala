package polyregion

import polyregion.jvm.runtime as rt
import polyregion.scalalang.*

import scala.collection.mutable

object VulkanCaptureSuite {
  val SpirvGlcomputeFormat = 7
  case class Fixed(n: Int)
}

class VulkanCaptureSuite extends munit.FunSuite {

  import VulkanCaptureSuite.*

  private val vulkan = rt.Context
    .platforms()
    .flatMap(_.devices)
    .find(d =>
      d.moduleFormat == SpirvGlcomputeFormat && sys.props
        .getOrElse("polyregion.platform", "")
        .startsWith("spirv_glcompute")
    )

  private inline def launch(inline ctx: rt.Context)(inline f: Unit): Unit = {
    var outcome: Either[Throwable, Unit] = null
    compiletime.offload0(ctx, outcome = _)(f)
    outcome.fold(throw _, identity)
  }

  private def onVulkan(f: rt.Context => Unit): Unit = {
    assume(vulkan.isDefined, "no selected Vulkan device")
    val ctx = rt.Context.create(vulkan.get)
    try f(ctx)
    finally ctx.close()
  }

  test("[vulkan] a captured buffer is written back")(onVulkan { ctx =>
    val out = Buffer.ofDim[Int](1)
    launch(ctx)(out(0) = 13)
    assertEquals(out(0), 13)
  })

  test("[vulkan] packed immutable elements keep their stores")(onVulkan { ctx =>
    val items = mutable.ListBuffer(Fixed(1), Fixed(2))
    launch(ctx) {
      items(0) = Fixed(items(0).n + 10)
      items(1) = Fixed(items(1).n + 20)
    }
    assertEquals(items.toList, List(Fixed(11), Fixed(22)))
  })
}
