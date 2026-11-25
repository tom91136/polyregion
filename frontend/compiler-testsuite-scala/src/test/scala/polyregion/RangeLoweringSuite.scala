package polyregion

import polyregion.scalalang.*

class RangeLoweringSuite extends RangeSuiteBase {

  sameOnHost("negative by sum")((10 to 1 by -3).sum)
  sameOnHost("negative by length")((10 to 1 by -3).length)
  sameOnHost("negative by apply")((10 to 1 by -3)(2))
  sameOnHost("negative by fold")((10 to 1 by -3).foldLeft(0)(_ * 10 + _))
  sameOnHost("empty by sum")((2 until 2 by 3).sum)
  sameOnHost("empty by length")((2 until 2 by 3).length)
  sameOnHost("empty inclusive sum")((5 to 4).sum)
  sameOnHost("inclusive last")((0 to 10 by 4).last)
  sameOnHost("inclusive contains end")((0 to 10 by 5).contains(10))

  sameOnHost("inner range from locals") {
    val a = 1
    val b = 9
    (a until b by 2).foldLeft(0)(_ + _)
  }

  sameOnHost("captured range fields") {
    val r = 2 to 11 by 3
    r.length + r(1)
  }

  sameOnHost("rhs evaluated once with mutable input") {
    var n = 3
    val r = 0 until n
    n = 10
    r.sum
  }

  sameOnHost("rhs evaluated once with side effect") {
    var calls = 0
    val r     = 0 until { calls += 1; 4 }
    r.sum + r.sum + calls
  }

  sameOnHost("map foldLeft")((0 until 6).map(_ + 1).foldLeft(0)(_ + _))
  sameOnHost("filter sum")((0 until 12).filter(_ % 3 == 0).sum)
  sameOnHost("filter map fold")((0 until 10).filter(_ % 2 == 0).map(_ * 3).foldLeft(0)(_ + _))

  test("a mapped range stored into a capture is refused with a range-specific message") {
    val errors = compileErrors("""
      val holder = new Array[scala.collection.immutable.IndexedSeq[Int]](1)
      compiletime.offload0(blocking.Host.context, _ => ())({ holder(0) = (0 until 4).map(_ + 1); () })
    """)
    assert(errors.contains("a range map or filter result may not escape an offload region"), errors)
  }

  test("a filtered range stored into a capture is refused with a range-specific message") {
    val errors = compileErrors("""
      val holder = new Array[scala.collection.immutable.IndexedSeq[Int]](1)
      compiletime.offload0(blocking.Host.context, _ => ())({ holder(0) = (0 until 4).filter(_ > 1); () })
    """)
    assert(errors.contains("a range map or filter result may not escape an offload region"), errors)
  }

  test("a Double range is not lowered to an Int range") {
    val errors = compileErrors("""
      compiletime.offload0(blocking.Host.context, _ => ())({ (1.0 to 3.0).sum; () })
    """)
    assert(errors.contains("value to is not a member of Double"), errors)
  }

  test("a Char range is not lowered to an Int range") {
    val errors = compileErrors("""
      compiletime.offload0(blocking.Host.context, _ => ())({ ('a' to 'c').sum; () })
    """)
    assert(errors.contains("ranges are lowered only for Int bounds"), errors)
  }
}
