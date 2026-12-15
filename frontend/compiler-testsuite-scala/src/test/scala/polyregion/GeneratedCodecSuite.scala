package polyregion

import polyregion.jvm.marshal.GeneratedCodec
import polyregion.jvm.marshal.CodecLoader
import polyregion.scalalang.Buffer

import scala.jdk.CollectionConverters.*

object GeneratedCodecSuite {
  object Tally { var count: Int = 1 }
}

class GeneratedCodecSuite extends munit.FunSuite {

  import GeneratedCodecSuite.*

  case class Cell(var x: Int)
  private class PrivateCell(val v: Int)
  class Hidden(private val hidden: Int) {
    def value: Int = hidden
  }

  private def generated(host: Class[?]): Boolean = generated(host.getName)
  private def generated(host: String): Boolean = {
    val label = host.replaceAll("[^A-Za-z0-9_$]", "_")
    CodecLoader.definedClasses().asScala.exists { c =>
      c.getName == s"polyregion.generated.Codec$$$label" && classOf[GeneratedCodec].isAssignableFrom(c)
    }
  }

  private inline def launch(inline f: Any): Unit = {
    import polyregion.scalalang.blocking.Host
    BaseSuite.launch(Host.context)(f)
  }

  test("an inner class with an outer instance writes and reads back through a generated codec") {
    val cell = Cell(1)
    val out  = Buffer.ofDim[Int](1)
    launch {
      out(0) = cell.x
      cell.x = cell.x + 40
    }
    assertEquals(out(0), 1)
    assertEquals(cell.x, 41)
    assert(generated(classOf[Cell]), "Cell did not use a generated codec")
  }

  test("an object with a variable writes and reads back through a generated codec") {
    launch {
      Tally.count = Tally.count + 40
    }
    assertEquals(Tally.count, 41)
    assert(generated(Tally.getClass), "Tally did not use a generated codec")
  }

  test("an object without fields is not staged") {
    val out = Buffer.ofDim[Double](1)
    launch {
      val xs = Array.ofDim[Int](1)
      xs(0) = 5
      out(0) = math.sin(0.0) + Byte.byte2int(7.toByte).toDouble + xs(0)
    }
    assertEquals(out(0), 12.0)
    for (module <- List("scala.Array$", "scala.Byte$", "scala.math.package$"))
      assert(!generated(module), s"$module reached the kernel")
  }

  test("a local class stages through the strict reflective fallback") {
    class Local(val v: Int)
    val local = Local(7)
    val out   = Buffer.ofDim[Int](1)
    launch {
      out(0) = local.v
    }
    assertEquals(out(0), 7)
    assert(!generated(classOf[Local].getName), "a local class unexpectedly used a generated codec")
  }

  test("a non-public host class stays on the reflective codec") {
    val cell = PrivateCell(21)
    val out  = Buffer.ofDim[Int](1)
    launch {
      out(0) = cell.v
    }
    assertEquals(out(0), 21)
    assert(!generated(classOf[PrivateCell]), "a non-public host class unexpectedly used a generated codec")
  }

  test("a field with no public accessor refuses generation and uses the reflective codec") {
    val hidden = Hidden(12)
    val out    = Buffer.ofDim[Int](1)
    launch {
      out(0) = hidden.value
    }
    assertEquals(out(0), 12)
    assert(!generated(classOf[Hidden]), "Hidden unexpectedly used a generated codec")
  }
}
