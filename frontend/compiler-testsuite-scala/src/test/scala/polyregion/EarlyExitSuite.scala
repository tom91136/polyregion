package polyregion

import scala.annotation.nowarn

class EarlyExitSuite extends BaseSuite {

  object UserScala3RunTime {
    def assertFailed(): Int = 42
  }

  testDeferred("return-guard") {
    def f(n: Int): Int = { if (n > 0) return 1; 2 }
    f(3)
  }

  testDeferred("return-guard-fallthrough") {
    def f(n: Int): Int = { if (n > 0) return 1; 2 }
    f(-3)
  }

  testDeferred("return-tail-position") {
    def f(n: Int): Int = return n * 2
    f(21)
  }

  testDeferred("return-from-loop") {
    def firstOver(lim: Int): Int = {
      var i = 0
      while (i < 100) {
        if (i > lim) return i
        i += 1
      }
      -1
    }
    firstOver(5)
  }

  testDeferred("return-in-branch") {
    def sign(n: Int): Int = {
      if (n > 0) return 1
      else if (n < 0) return -1
      0
    }
    sign(-4) + sign(4) + sign(0)
  }

  testDeferred("assert-holds") {
    val x = 1
    Predef.assert(x == 1)
    x
  }

  testDeferred("assert-on-computed") {
    var acc = 0
    for (i <- 0 until 4) acc += i
    Predef.assert(acc == 6)
    acc
  }

  testDeferred("require-holds") {
    def half(n: Int): Int = { require(n % 2 == 0); n / 2 }
    half(8)
  }

  testDeferred("user-assert-failed-method-is-not-an-assert") {
    UserScala3RunTime.assertFailed()
  }

  test("assert-fails-reports") {
    val reported = offloadFailure {
      val x = 2
      Predef.assert(x == 1)
      x
    }
    assert(reported.isDefined, "a failing assert must be reported to the host")
    assert(
      reported.exists(_.getMessage.contains("assertion failed")),
      s"unexpected report: ${reported.map(_.getMessage)}"
    )
  }

  testDeferred("assert-in-loop") {
    var acc = 0
    for (i <- 0 until 4) {
      Predef.assert(i < 4)
      acc += i
    }
    acc
  }

  def clampWith(n: Int, f: Int => Int): Int = {
    if (n < 0) return 0
    if (n > 10) return 10
    f(n)
  }

  def firstMatching(n: Int, f: Int => Boolean): Int = {
    var i = 0
    while (i < n) {
      if (f(i)) return i
      i += 1
    }
    -1
  }

  def countUntil(n: Int, f: Int => Boolean): Int = {
    var acc = 0
    var i   = 0
    while (i < n) {
      if (f(i)) return acc
      acc += i
      i += 1
    }
    acc
  }

  @nowarn("msg=Non local returns")
  def firstIndexWhere(n: Int, f: Int => Boolean): Int = {
    for (i <- 0 until n) if (f(i)) return i
    -1
  }

  testDeferred("expanded-return-guard")(clampWith(-3, _ * 2) + clampWith(3, _ * 2) + clampWith(30, _ * 2))
  testDeferred("expanded-return-out-of-lambda")(firstIndexWhere(10, _ > 5) + firstIndexWhere(3, _ > 5))
  testDeferred("expanded-return-from-loop")(firstMatching(10, _ > 5))
  testDeferred("expanded-return-from-loop-fallthrough")(firstMatching(4, _ > 5))
  testDeferred("expanded-return-in-expression")(firstMatching(10, _ > 5) * 2 + firstMatching(3, _ > 5))
  testDeferred("expanded-return-keeps-accumulator")(countUntil(10, _ > 4) + countUntil(3, _ > 4))

}
