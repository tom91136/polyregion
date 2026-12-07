package polyregion

import polyregion.BaseSuite.launch
import polyregion.jvm.runtime as rt
import polyregion.scalalang.*

import scala.collection.mutable

object FreshDeviceSuite {
  case class RC(var x: Int)

  // 32 Int fields give a 128-byte element, so a modest grid makes the scratch exceed 128 MB
  case class Big(
      var f0: Int,
      var f1: Int,
      var f2: Int,
      var f3: Int,
      var f4: Int,
      var f5: Int,
      var f6: Int,
      var f7: Int,
      var f8: Int,
      var f9: Int,
      var f10: Int,
      var f11: Int,
      var f12: Int,
      var f13: Int,
      var f14: Int,
      var f15: Int,
      var f16: Int,
      var f17: Int,
      var f18: Int,
      var f19: Int,
      var f20: Int,
      var f21: Int,
      var f22: Int,
      var f23: Int,
      var f24: Int,
      var f25: Int,
      var f26: Int,
      var f27: Int,
      var f28: Int,
      var f29: Int,
      var f30: Int,
      var f31: Int
  )
}

class FreshDeviceSuite extends munit.FunSuite {

  import FreshDeviceSuite.*

  private val vulkan = rt.Context.platforms().flatMap(_.devices).find { d =>
    d.moduleFormat == 7 && sys.props.getOrElse("polyregion.platform", "").startsWith("spirv_glcompute")
  }

  test("[vulkan] a homed fresh object writes through to the arena on the selected device") {
    vulkan match {
      case None => assume(cond = false, "no selected Vulkan device in the catalogue")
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
      case None => assume(cond = false, "no selected Vulkan device in the catalogue")
      case Some(device) =>
        val limit = device.maxStorageBufferRange
        assume(
          limit > 0 && limit < 2147483647L,
          s"storage-buffer range $limit cannot be exceeded under the 31-bit count"
        )
        val ctx = rt.Context.create(device)
        try {
          val bag = mutable.ListBuffer(
            Big(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
          )
          val out     = Buffer.ofDim[Int](1)
          var outcome = Option.empty[Either[Throwable, Unit]]
          compiletime.offload2(ctx, 0 until 320, 0 until 320, result => outcome = Some(result)) {
            val t =
              if (bag(0).f0 == 0) bag(0)
              else Big(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            t.f0 = 7
            out(0) = bag(0).f0
          }
          val message = outcome.get.fold(e => Option(e.getMessage).getOrElse(""), _ => "")
          val refusal = "arena buffer of (\\d+) bytes exceeds the device maxStorageBufferRange of (\\d+) bytes".r
          refusal.findFirstMatchIn(message) match {
            case Some(m) => assert(m.group(1).toLong > m.group(2).toLong, message)
            case None    => fail(s"expected a storage-buffer range refusal, got: $message")
          }
        } finally ctx.close()
    }
  }
}
