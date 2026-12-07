package polyregion

import polyregion.jvm.twin.GeneratedTwin
import polyregion.jvm.twin.TwinLoader
import polyregion.scalalang.{Buffer, compiletime}

import scala.jdk.CollectionConverters.*

class GeneratedTwinSuite extends munit.FunSuite {

  case class Cell(var x: Int)
  private class PrivateCell(val v: Int)
  class Hidden(private val hidden: Int) {
    def value: Int = hidden
  }

  private def generated(host: Class[?]): Boolean = generated(host.getName)
  private def generated(host: String): Boolean = {
    val label = host.replaceAll("[^A-Za-z0-9_$]", "_")
    TwinLoader.definedClasses().asScala.exists { c =>
      c.getName == s"polyregion.generated.Twin$$$label" && classOf[GeneratedTwin].isAssignableFrom(c)
    }
  }

  private inline def launch(inline f: Any): Unit = {
    import polyregion.scalalang.blocking.Host
    var outcome = Option.empty[Either[Throwable, Unit]]
    compiletime.offload0(Host.context, result => outcome = Some(result))(f)
    outcome.get.fold(throw _, identity)
  }

  test("an inner class with an outer instance writes and reads back through a generated twin") {
    val cell = Cell(1)
    val out  = Buffer.ofDim[Int](1)
    launch {
      out(0) = cell.x
      cell.x = cell.x + 40
    }
    assertEquals(out(0), 1)
    assertEquals(cell.x, 41)
    assert(generated(classOf[Cell]), "Cell did not use a generated twin")
  }

  test("module constants stage through generated twins") {
    val out = Buffer.ofDim[Double](1)
    launch {
      out(0) = math.sin(0.0) + Byte.byte2int(7.toByte).toDouble
    }
    assertEquals(out(0), 7.0)
    assert(generated("scala.math.package$"), "scala.math.package$ did not use a generated twin")
    assert(generated("scala.Byte$"), "scala.Byte$ did not use a generated twin")
  }

  test("an array module stages through a generated twin") {
    val out = Buffer.ofDim[Int](1)
    launch {
      val xs = Array.ofDim[Int](1)
      xs(0) = 5
      out(0) = xs(0)
    }
    assertEquals(out(0), 5)
    assert(generated("scala.Array$"), "scala.Array$ did not use a generated twin")
  }

  test("a local class stages through the strict reflective fallback") {
    class Local(val v: Int)
    val local = Local(7)
    val out   = Buffer.ofDim[Int](1)
    launch {
      out(0) = local.v
    }
    assertEquals(out(0), 7)
    assert(!generated(classOf[Local].getName), "a local class unexpectedly used a generated twin")
  }

  test("a non-public host class stays on the reflective twin") {
    val cell = PrivateCell(21)
    val out  = Buffer.ofDim[Int](1)
    launch {
      out(0) = cell.v
    }
    assertEquals(out(0), 21)
    assert(!generated(classOf[PrivateCell]), "a non-public host class unexpectedly used a generated twin")
  }

  test("a field with no public accessor refuses generation and uses the reflective twin") {
    val hidden = Hidden(12)
    val out    = Buffer.ofDim[Int](1)
    launch {
      out(0) = hidden.value
    }
    assertEquals(out(0), 12)
    assert(!generated(classOf[Hidden]), "Hidden unexpectedly used a generated twin")
  }
}
