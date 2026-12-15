package polyregion

import scala.annotation.tailrec

class RecursiveFunctionSuite extends BaseSuite {

  testDeferred("direct") {
    def fact(n: Int): Int = if (n <= 1) 1 else n * fact(n - 1)
    fact(6)
  }

  testDeferred("direct-deep") {
    def count(n: Int): Int = if (n == 0) 0 else 1 + count(n - 1)
    count(100)
  }

  testDeferred("tail") {
    @tailrec def loop(n: Int, acc: Int): Int = if (n == 0) acc else loop(n - 1, acc + n)
    loop(10, 0)
  }

  testDeferred("two-args") {
    def gcd(a: Int, b: Int): Int = if (b == 0) a else gcd(b, a % b)
    gcd(48, 18)
  }

  testDeferred("branching") {
    def fib(n: Int): Int = if (n < 2) n else fib(n - 1) + fib(n - 2)
    fib(12)
  }

  testDeferred("returns-double") {
    def pow(x: Double, n: Int): Double = if (n == 0) 1.0 else x * pow(x, n - 1)
    pow(1.5, 4)
  }

  {
    case class V2(x: Int, y: Int)
    testDeferred("returns-struct") {
      def walk(v: V2, n: Int): V2 = if (n == 0) v else walk(V2(v.x + 1, v.y + 2), n - 1)
      val r                       = walk(V2(0, 0), 5)
      r.x + r.y
    }
  }

  testDeferred("mutual") {
    def isEven(n: Int): Boolean = if (n == 0) true else isOdd(n - 1)
    def isOdd(n: Int): Boolean  = if (n == 0) false else isEven(n - 1)
    if (isEven(10)) 1 else 0
  }

  testDeferred("mutual-three") {
    def a(n: Int): Int = if (n == 0) 0 else b(n - 1)
    def b(n: Int): Int = if (n == 0) 1 else c(n - 1)
    def c(n: Int): Int = if (n == 0) 2 else a(n - 1)
    a(7)
  }

  testDeferred("nested-local-def") {
    def outer(n: Int): Int = {
      def inner(k: Int): Int = if (k == 0) 0 else k + inner(k - 1)
      inner(n) + 1
    }
    outer(4)
  }

  testDeferred("through-function-value") {
    def go(n: Int, f: Int => Int): Int = if (n == 0) 0 else f(n) + go(n - 1, f)
    go(4, _ * 2)
  }

  testDeferred("in-loop") {
    def fact(n: Int): Int = if (n <= 1) 1 else n * fact(n - 1)
    var acc               = 0
    for (i <- 1 until 5) acc += fact(i)
    acc
  }

  testDeferred("in-lambda-body") {
    def fact(n: Int): Int = if (n <= 1) 1 else n * fact(n - 1)
    val f                 = (n: Int) => fact(n) + 1
    f(4)
  }

}
