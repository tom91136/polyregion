package polyregion

import polyregion.jvm.runtime as rt
import polyregion.scalalang.*

import scala.collection.mutable

object FreshDeviceSuite {
  case class RC(var x: Int)

  // 32 Int fields give a 128-byte element, so a modest grid makes the scratch exceed 128 MB
  case class Big(
      var f0: Int = 0,
      var f1: Int = 0,
      var f2: Int = 0,
      var f3: Int = 0,
      var f4: Int = 0,
      var f5: Int = 0,
      var f6: Int = 0,
      var f7: Int = 0,
      var f8: Int = 0,
      var f9: Int = 0,
      var f10: Int = 0,
      var f11: Int = 0,
      var f12: Int = 0,
      var f13: Int = 0,
      var f14: Int = 0,
      var f15: Int = 0,
      var f16: Int = 0,
      var f17: Int = 0,
      var f18: Int = 0,
      var f19: Int = 0,
      var f20: Int = 0,
      var f21: Int = 0,
      var f22: Int = 0,
      var f23: Int = 0,
      var f24: Int = 0,
      var f25: Int = 0,
      var f26: Int = 0,
      var f27: Int = 0,
      var f28: Int = 0,
      var f29: Int = 0,
      var f30: Int = 0,
      var f31: Int = 0
  )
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

  test("[vulkan] scratch beyond the storage-buffer range is refused before binding") {
    vulkan match {
      case None => assume(false, "no selected Vulkan device in the catalogue")
      case Some(device) =>
        val limit = device.maxStorageBufferRange
        assume(
          limit > 0 && limit < 2147483647L,
          s"storage-buffer range $limit cannot be exceeded under the 31-bit count"
        )
        val ctx = rt.Context.create(device)
        try {
          val bag                              = mutable.ListBuffer(Big())
          val out                              = Buffer.ofDim[Int](1)
          var outcome: Either[Throwable, Unit] = null
          compiletime.offload2(ctx, 0 until 320, 0 until 320, outcome = _) {
            val t = if (bag(0).f0 == 0) bag(0) else Big()
            t.f0 = 7
            out(0) = bag(0).f0
          }
          val message = outcome.fold(e => Option(e.getMessage).getOrElse(""), _ => "")
          val refusal = "arena buffer of (\\d+) bytes exceeds the device maxStorageBufferRange of (\\d+) bytes".r
          refusal.findFirstMatchIn(message) match {
            case Some(m) => assert(m.group(1).toLong > m.group(2).toLong, message)
            case None    => fail(s"expected a storage-buffer range refusal, got: $message")
          }
        } finally ctx.close()
    }
  }
}
