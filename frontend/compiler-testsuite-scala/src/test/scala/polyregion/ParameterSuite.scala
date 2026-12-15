package polyregion

class ParameterSuite extends BaseSuite {

  testDeferred("by-name-once") {
    def once(x: => Int): Int = x
    once(42)
  }

  testDeferred("by-name-twice") {
    def twice(x: => Int): Int = x + x
    twice(21)
  }

  testDeferred("by-name-unused") {
    def ignore(x: => Int): Int = 1
    ignore(42)
  }

  testDeferred("by-name-reevaluated") {
    var n                     = 0
    def twice(x: => Int): Int = x + x
    twice { n += 1; n }
  }

  testDeferred("by-name-captures") {
    val k                    = 3
    def once(x: => Int): Int = x
    once(k * 2)
  }

  testDeferred("varargs-sum") {
    def sum(xs: Int*): Int = {
      var acc = 0
      for (x <- xs) acc += x
      acc
    }
    sum(1, 2, 3)
  }

  testDeferred("varargs-empty") {
    def count(xs: Int*): Int = xs.length
    count()
  }

  testDeferred("varargs-indexed") {
    def first(xs: Int*): Int = xs(0)
    first(7, 8)
  }

  testDeferred("varargs-mixed-with-fixed") {
    def scaled(k: Int, xs: Int*): Int = {
      var acc = 0
      for (x <- xs) acc += x * k
      acc
    }
    scaled(2, 1, 2, 3)
  }

  testDeferred("default-arg") {
    def f(a: Int, b: Int = 10): Int = a + b
    f(1) + f(1, 2)
  }

  testDeferred("named-arg") {
    def f(a: Int, b: Int): Int = a - b
    f(b = 1, a = 5)
  }

}
