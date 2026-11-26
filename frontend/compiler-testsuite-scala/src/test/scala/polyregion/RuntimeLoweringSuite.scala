package polyregion

import polyregion.scalalang.OffloadRuntime

class RuntimeLoweringSuite extends munit.FunSuite {

  test("a stored scala lambda returns a lowered result") {
    val xs = Array.fill(8)(1)
    val k  = 3
    val f: OffloadRuntime.Function[Int] = () => {
      var sum = 0
      var i   = 0
      while (i < 8) {
        sum += xs(i) * k
        i += 1
      }
      sum
    }
    assertEquals(OffloadRuntime(f), 24)
  }

  test("a stored scala lambda writes its captured array") {
    val xs = Array.fill(8)(1)
    val k  = 2
    val f: OffloadRuntime.Runnable = () => {
      var i = 0
      while (i < 8) {
        xs(i) = xs(i) * k
        i += 1
      }
    }
    OffloadRuntime(f)
    assertEquals(xs.toList, List.fill(8)(2))
  }
}
