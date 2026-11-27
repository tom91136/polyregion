package polyregion

import polyregion.jvm.runtime as rt
import polyregion.scalalang.*

import scala.collection.mutable

object CellSuite {
  class Counter(var n: Int)
  case class Fixed(n: Int)
}

class CellSuite extends munit.FunSuite {

  import CellSuite.*

  private val devices = rt.Context.platforms().flatMap(_.devices)
  private val host    = devices.find(d => d.platformKind == 1 && d.moduleFormat == 2)
  private val nvidia  = devices.find(d => d.platformKind == 2 && d.cudaArchitectureMajor > 0)
  private val vulkan = devices.find(d =>
    d.moduleFormat == 7 && sys.props.getOrElse("polyregion.platform", "").startsWith("spirv_glcompute")
  )

  private inline def launch(inline ctx: rt.Context)(inline f: Unit): Unit = {
    var outcome: Either[Throwable, Unit] = null
    compiletime.offload0(ctx, outcome = _)(f)
    outcome.fold(throw _, identity)
  }

  private def withContext(label: String, device: Option[rt.DeviceInfo])(f: rt.Context => Unit): Unit = device match {
    case None => assume(false, s"no $label device in the catalogue")
    case Some(d) =>
      val ctx = rt.Context.create(d)
      try f(ctx)
      finally ctx.close()
  }

  private def assertSameElements(items: mutable.ListBuffer[Counter], expected: List[Counter]): Unit = {
    assertEquals(items.size, expected.size)
    items.zip(expected).foreach((actual, e) => assert(actual eq e, "slot holds another object"))
  }

  private inline def cases(label: String, device: Option[rt.DeviceInfo]): Unit = {

    test(s"[$label] a mutable element is read and written on the device and keeps its identity") {
      withContext(label, device) { ctx =>
        val items     = mutable.ListBuffer(Counter(1), Counter(2))
        val originals = items.toList
        val out       = Buffer.ofDim[Int](1)
        launch(ctx) {
          items(0).n += 10
          out(0) = items(0).n + items(1).n
        }
        assertEquals(out(0), 13)
        assertSameElements(items, originals)
        assertEquals(originals.map(_.n), List(11, 2))
      }
    }

    test(s"[$label] the same object in two slots is one object") {
      withContext(label, device) { ctx =>
        val shared = Counter(1)
        val items  = mutable.ListBuffer(shared, shared, Counter(5))
        val out    = Buffer.ofDim[Int](1)
        launch(ctx) {
          items(0).n += 1
          out(0) = items(1).n * 10 + items(2).n
        }
        assertEquals(out(0), 25)
        assert((items(0) eq shared) && (items(1) eq shared))
        assertEquals(shared.n, 2)
      }
    }

    test(s"[$label] a reassigned slot leaves the surviving alias on its object") {
      withContext(label, device) { ctx =>
        val items     = mutable.ListBuffer(Counter(1), Counter(2))
        val originals = items.toList
        val out       = mutable.ArrayBuffer(0)
        launch(ctx) {
          val a = items(0)
          items(0) = items(1)
          a.n += 10
          out(0) = a.n
          items(0).n += 1
        }
        assertEquals(out(0), 11)
        assertSameElements(items, List(originals(1), originals(1)))
        assertEquals(originals.map(_.n), List(11, 3))
      }
    }

    test(s"[$label] immutable elements stay packed") {
      withContext(label, device) { ctx =>
        val items = mutable.ListBuffer(Fixed(1), Fixed(2))
        launch(ctx) {
          val a = items(0)
          items(0) = items(1)
          items(1) = Fixed(a.n * 100 + items(0).n * 10 + 7)
        }
        assertEquals(items.toList, List(Fixed(2), Fixed(127)))
      }
    }
  }

  cases("host", host)
  cases("nvidia", nvidia)
  cases("vulkan", vulkan)
}
