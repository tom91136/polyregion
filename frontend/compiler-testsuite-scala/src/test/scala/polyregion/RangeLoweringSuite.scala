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

  sameOnHost("map to another element type")((0 until 6).map(_ * 0.5).sum)
  sameOnHost("range and mapped folds together") {
    val r = 1 to 5
    r.foldLeft(0)(_ + _) * 100 + r.map(_ * 2).foldLeft(0)(_ + _)
  }

  test("a range built on the host is refused") {
    val errors = compileErrors("""
      val r = 2 to 11 by 3
      compiletime.offload0(blocking.Host.context, _ => ())({ r.sum; () })
    """)
    assert(errors.contains("a region can only use one it builds itself"), errors)
  }

  test("a vector built on the host is refused") {
    val errors = compileErrors("""
      val xs = Vector(1, 2, 3)
      compiletime.offload0(blocking.Host.context, _ => ())({ xs(1); () })
    """)
    assert(errors.contains("a region can only use one it builds itself"), errors)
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
