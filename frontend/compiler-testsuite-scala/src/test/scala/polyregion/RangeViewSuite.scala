package polyregion

import polyregion.scalalang.*

class RangeViewSuite extends RangeSuiteBase {

  sameOnHost("map-fold")((1 to 6).map(_ + 1).foldLeft(0)(_ + _))
  sameOnHost("map-length")((0 until 9).map(_ * 2).length)
  sameOnHost("map-apply")((0 until 9).map(_ * 2)(4))
  sameOnHost("filter-length")((0 to 9).filter(_ % 3 == 0).length: @SuppressWarnings(Array("bonsai:filter-to-count")))
  sameOnHost("filter-none")((0 until 10).filter(_ > 100).length: @SuppressWarnings(Array("bonsai:filter-to-count")))
  sameOnHost("map-capture") {
    val k = 5
    (0 until 4).map(_ + k).foldLeft(0)(_ + _)
  }
  sameOnHost("map-sum")((0 until 8).map(i => i * i).sum)
  sameOnHost("filter-sum")((0 until 20).filter(_ % 2 == 1).sum)
  sameOnHost("filter-map-sum")((0 until 10).filter(_ % 2 == 1).map(_ * 3).sum)

  test("a mapped range stored into a capture is refused") {
    val errors = compileErrors("""
      val holder = new Array[scala.collection.immutable.IndexedSeq[Int]](1)
      compiletime.offload0(blocking.Host.context, _ => ())({ holder(0) = (0 until 4).map(_ + 1); () })
    """)
    assert(errors.contains("a range map or filter result may not escape an offload region"), errors)
  }

  test("a filtered range stored into a capture is refused") {
    val errors = compileErrors("""
      val holder = new Array[scala.collection.immutable.IndexedSeq[Int]](1)
      compiletime.offload0(blocking.Host.context, _ => ())({ holder(0) = (0 until 4).filter(_ > 1); () })
    """)
    assert(errors.contains("a range map or filter result may not escape an offload region"), errors)
  }
}
