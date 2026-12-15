package polyregion

class LambdaSuite extends BaseSuite {

  testDeferred("apply-immediate") {
    ((x: Int) => x + 1)(41)
  }

  testDeferred("local-val-apply") {
    val f = (x: Int) => x + 1
    f(41)
  }

  testDeferred("local-val-apply-twice") {
    val f = (x: Int) => x + 1
    f(1) + f(2)
  }

  testDeferred("nullary") {
    val f = () => 42
    f()
  }

  testDeferred("binary") {
    val f = (x: Int, y: Int) => x * y
    f(6, 7)
  }

  testDeferred("ternary") {
    val f = (x: Int, y: Int, z: Int) => x * y + z
    f(6, 7, 1)
  }

  testDeferred("typed-ascription") {
    val f: Int => Int = x => x * 2
    f(21)
  }

  testDeferred("placeholder-syntax") {
    val f: Int => Int = _ * 2
    f(21)
  }

  testDeferred("body-block") {
    val f = (x: Int) => {
      val a = x * 2
      val b = a + 1
      b
    }
    f(20)
  }

  testDeferred("body-control-flow") {
    val f = (x: Int) => if (x > 0) x else -x
    f(-42)
  }

  testDeferred("body-while") {
    val f = (n: Int) => {
      var acc = 0
      var i   = 0
      while (i < n) { acc += i; i += 1 }
      acc
    }
    f(10)
  }

  testDeferred("returns-double") {
    val f = (x: Int) => x.toDouble * 1.5
    f(4)
  }

  testDeferred("returns-unit") {
    var acc = 0
    val f   = (x: Int) => acc += x
    f(1)
    f(2)
    acc
  }

  testDeferred("captures-local-val") {
    val n = 7
    val f = (x: Int) => x * n
    f(6)
  }

  {
    val outer = 3
    testDeferred("captures-outer-val") {
      val f = (x: Int) => x * outer
      f(14)
    }
  }

  testDeferred("captures-mutable-var") {
    var acc = 0
    val f   = (x: Int) => acc += x
    f(1)
    f(2)
    f(3)
    acc
  }

  testDeferred("captures-lambda") {
    val g = (x: Int) => x + 1
    val f = (x: Int) => g(x) * 2
    f(20)
  }

  testDeferred("hof-literal-arg") {
    def ap(g: Int => Int, x: Int) = g(x)
    ap(y => y * 2, 21)
  }

  testDeferred("hof-val-arg") {
    def ap(g: Int => Int, x: Int) = g(x)
    val h                         = (y: Int) => y * 2
    ap(h, 21)
  }

  testDeferred("hof-applied-twice") {
    def twice(g: Int => Int, x: Int) = g(g(x))
    twice(y => y * 2, 10)
  }

  testDeferred("hof-two-functions") {
    def combine(f: Int => Int, g: Int => Int, x: Int) = f(x) + g(x)
    combine(_ * 2, _ + 3, 10)
  }

  testDeferred("hof-binary-fn") {
    def fold(f: (Int, Int) => Int, a: Int, b: Int) = f(a, b)
    fold(_ + _, 20, 22)
  }

  testDeferred("hof-nested-call") {
    def ap(g: Int => Int, x: Int)  = g(x)
    def ap2(g: Int => Int, x: Int) = ap(g, x) + ap(g, x)
    ap2(y => y * 2, 10)
  }

  testDeferred("hof-capturing-lambda-arg") {
    val n                         = 5
    def ap(g: Int => Int, x: Int) = g(x)
    ap(y => y * n, 8)
  }

  testDeferred("hof-curried") {
    def ap(g: Int => Int)(x: Int) = g(x)
    ap(_ * 2)(21)
  }

  testDeferred("hof-unit-fn") {
    var acc = 0
    def rep(n: Int, f: Int => Unit) = {
      var i = 0
      while (i < n) { f(i); i += 1 }
    }
    rep(5, i => acc += i)
    acc
  }

  testDeferred("eta-local-def") {
    def dbl(x: Int)   = x * 2
    val f: Int => Int = dbl
    f(21)
  }

  testDeferred("eta-passed-to-hof") {
    def dbl(x: Int)               = x * 2
    def ap(g: Int => Int, x: Int) = g(x)
    ap(dbl, 21)
  }

  {
    object M {
      def triple(x: Int) = x * 3
    }
    testDeferred("eta-module-def") {
      def ap(g: Int => Int, x: Int) = g(x)
      ap(M.triple, 14)
    }
  }

  testDeferred("applied-in-loop") {
    val f   = (x: Int) => x * 2
    var acc = 0
    for (i <- 0 until 5) acc += f(i)
    acc
  }

  testDeferred("applied-in-while") {
    val f   = (x: Int) => x match { case 0 => 1; case n => n * 2 }
    var i   = 0
    var acc = 0
    while (i < 4) { acc += f(i); i += 1 }
    acc
  }

  testDeferred("hof-in-loop") {
    def ap(g: Int => Int, x: Int) = g(x)
    var acc                       = 0
    for (i <- 0 until 4) acc += ap(_ * 3, i)
    acc
  }

  testDeferred("hof-forwarded") {
    def apply2(f: Int => Int, g: Int => Int, x: Int) = f(g(x))
    def wrap(h: Int => Int, x: Int)                  = apply2(h, h, x)
    wrap(_ + 1, 10)
  }

  testDeferred("body-match") {
    val f = (x: Int) =>
      x match {
        case 0 => 10
        case _ => 20
      }
    f(0) + f(1)
  }

  testDeferred("defined-in-match-body") {
    val x = 1
    x match {
      case 1 =>
        val f = (y: Int) => y * 3
        f(7)
      case _ => 0
    }
  }

  testDeferred("body-comprehension") {
    val f = (n: Int) => {
      var acc = 0
      for (i <- 0 until n) acc += i
      acc
    }
    f(5) + f(3)
  }

  {
    case class V2(x: Int, y: Int)
    testDeferred("struct-arg") {
      val f = (v: V2) => v.x + v.y
      f(V2(3, 4))
    }
    testDeferred("struct-rtn") {
      val f = (n: Int) => V2(n, n * 2)
      val v = f(5)
      v.x + v.y
    }
  }

}
