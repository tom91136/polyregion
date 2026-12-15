package polyregion

import polyregion.javalang.Launch
import polyregion.jvm.runtime.Context
import polyregion.jvm.runtime.HostArray

class RuntimeLoweringSuite extends munit.FunSuite {

  private val loader = getClass.getClassLoader

  test("a stored scala lambda returns a lowered result") {
    val xs = Array.fill(8)(1)
    val k  = 3
    val f: Launch.Function[Int] = () => {
      var sum = 0
      var i   = 0
      while (i < 8) {
        sum += xs(i) * k
        i += 1
      }
      sum
    }
    assertEquals(Launch.lowerAtRuntime(f, loader), 24)
  }

  test("a stored scala lambda writes its captured array") {
    val xs = Array.fill(8)(1)
    val k  = 2
    val f: Launch.Action = () => {
      var i = 0
      while (i < 8) {
        xs(i) = xs(i) * k
        i += 1
      }
    }
    Launch.lowerAtRuntime(f, loader)
    assertEquals(xs.toList, List.fill(8)(2))
  }

  test("a stored scala lambda captures a host array") {
    val reflected = HostArray.ofInt(8)
    val out       = Array.fill(8)(0)
    try {
      var i = 0
      while (i < 8) {
        reflected.set(i, 3 + i)
        i += 1
      }
      val f: Launch.Action = () => {
        var j = 0
        while (j < 8) {
          out(j) = reflected.getInt(j)
          j += 1
        }
      }
      val launches = Context.current().stats().launches
      Launch.lowerAtRuntime(f, loader)
      assertEquals(out.toList, (3 until 11).toList)
      i = 0
      while (i < 8) {
        reflected.set(i, 9)
        i += 1
      }
      Launch.lowerAtRuntime(f, loader)
      assertEquals(out.toList, List.fill(8)(9))
      assertEquals(launches + 2, Context.current().stats().launches)
    } finally reflected.close()
  }
}
