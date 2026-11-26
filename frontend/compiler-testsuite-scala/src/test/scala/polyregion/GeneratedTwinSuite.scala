package polyregion

import polyregion.scalalang.{Buffer, Callback, LaunchRuntime, compiletime}

class GeneratedTwinSuite extends munit.FunSuite {

  case class Cell(var x: Int)

  test("Scala captures stage through generated twins") {
    import polyregion.scalalang.blocking.Host

    val cell      = Cell(1)
    val out       = Buffer.ofDim[Int](1)
    var generated = false
    val callback: Callback[Unit] = {
      case Left(e) => throw e
      case Right(()) =>
        generated = LaunchRuntime.activeTwins.isGenerated(classOf[Cell].getName)
    }
    compiletime.offload0(Host.context, callback) {
      out(0) = cell.x
    }
    assertEquals(out(0), 1)
    assert(generated, "Scala capture did not use a generated twin")
  }
}
