package polyregion

import polyregion.jvm.runtime as rt
import polyregion.scalalang.*

import scala.collection.mutable

object FreshDeviceSuite {
  case class RC(var x: Int)
}

class FreshDeviceSuite extends munit.FunSuite {

  import FreshDeviceSuite.*

  private val vulkan = rt.Context.platforms().flatMap(_.devices).find { d =>
    d.moduleFormat == 7 && sys.props.getOrElse("polyregion.platform", "").startsWith("spirv_glcompute")
  }

  private inline def launch(inline ctx: rt.Context)(inline f: Unit): Unit = {
    var outcome: Either[Throwable, Unit] = null
    compiletime.offload0(ctx, outcome = _)(f)
    outcome.fold(throw _, identity)
  }

  test("[vulkan] a homed fresh object writes through to the arena on the selected device") {
    vulkan match {
      case None => assume(false, "no selected Vulkan device in the catalogue")
      case Some(device) =>
        val ctx = rt.Context.create(device)
        try {
          val bag = mutable.ListBuffer(RC(1))
          val out = Buffer.ofDim[Int](1)
          launch(ctx) {
            val t = if (bag(0).x == 1) bag(0) else RC(9)
            t.x = 7
            out(0) = bag(0).x
          }
          assertEquals(out(0), 7)
          assertEquals(bag(0).x, 7)
        } finally ctx.close()
    }
  }
}
