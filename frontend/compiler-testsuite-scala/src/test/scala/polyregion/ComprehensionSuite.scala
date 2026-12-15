package polyregion

import scala.collection.mutable.ListBuffer

class ComprehensionSuite extends BaseSuite {

  testDeferred("until-foreach") {
    var acc = 0
    for (i <- 0 until 10) acc += i
    acc
  }

  testDeferred("until-foreach-block") {
    var acc = 0
    for (i <- 0 until 10) {
      val d = i * 2
      acc += d
    }
    acc
  }

  testDeferred("to-foreach") {
    var acc = 0
    for (i <- 0 to 10) acc += i
    acc
  }

  testDeferred("until-by") {
    var acc = 0
    for (i <- 0 until 10 by 2) acc += i
    acc
  }

  testDeferred("until-dynamic-bounds") {
    val lo  = 2
    val hi  = 9
    var acc = 0
    for (i <- lo until hi) acc += i
    acc
  }

  testDeferred("until-empty") {
    var acc = 0
    for (i <- 5 until 5) acc += i
    acc
  }

  testDeferred("range-foreach-method") {
    var acc = 0
    (0 until 10).foreach(i => acc += i)
    acc
  }

  testDeferred("range-foreach-captures") {
    val k   = 3
    var acc = 0
    for (i <- 0 until 5) acc += i * k
    acc
  }

  testDeferred("guard-single") {
    var acc = 0
    for (i <- 0 until 10 if i % 2 == 0) acc += i
    acc
  }

  testDeferred("guard-multiple") {
    var acc = 0
    for (
      i <- 0 until 20 if i % 2 == 0
      if i % 3 == 0
    ) acc += i
    acc
  }

  testDeferred("guard-captures") {
    val lim = 5
    var acc = 0
    for (i <- 0 until 10 if i < lim) acc += i
    acc
  }

  testDeferred("nested-generators") {
    var acc = 0
    for {
      i <- 0 until 3
      j <- 0 until 4
    } acc += i * j
    acc
  }

  testDeferred("nested-generators-dependent") {
    var acc = 0
    for {
      i <- 0 until 4
      j <- 0 until i
    } acc += j
    acc
  }

  testDeferred("nested-generators-guard") {
    var acc = 0
    for {
      i <- 0 until 5
      j <- 0 until 5 if i != j
    } acc += i * j
    acc
  }

  testDeferred("nested-explicit") {
    var acc = 0
    for (i <- 0 until 3)
      for (j <- 0 until 3) acc += i + j
    acc
  }

  testDeferred("generator-val-binding") {
    var acc = 0
    for {
      i <- 0 until 5
      d = i * 2
    } acc += d
    acc
  }

  testDeferred("tuple-per-iteration") {
    var acc = 0
    for (i <- 0 until 4) {
      val t = (i, i * 2)
      acc += t._1 + t._2
    }
    acc
  }

  testDeferred("destructure-per-iteration") {
    var acc = 0
    for (i <- 0 until 4) {
      val (a, b) = (i, i * 2)
      acc += a + b
    }
    acc
  }

  testDeferred("deep-nesting") {
    var acc = 0
    for (i <- 0 until 3) {
      val f = (x: Int) => x + i
      for (j <- 0 until 3 if j != i)
        acc += (f(j) match {
          case 0 => 100
          case n => n
        })
    }
    acc
  }

  {
    val xs = ListBuffer(1, 2, 3, 4, 5)

    testDeferred("seq-foreach") {
      var acc = 0
      xs.foreach(x => acc += x)
      acc
    }

    testDeferred("seq-for") {
      var acc = 0
      for (x <- xs) acc += x
      acc
    }

    testDeferred("seq-for-guard") {
      var acc = 0
      for (x <- xs if x % 2 == 1) acc += x
      acc
    }

    testDeferred("seq-for-map-stage") {
      var acc = 0
      for (y <- xs.map(_ * 2)) acc += y
      acc
    }

    testDeferred("seq-nested") {
      var acc = 0
      for {
        x <- xs
        y <- xs if x != y
      } acc += x * y
      acc
    }

    testDeferred("seq-indices") {
      var acc = 0
      for (i <- xs.indices) acc += xs(i)
      acc
    }

    testDeferred("seq-until-length") {
      var acc = 0
      for (i <- 0 until xs.length) acc += xs(i)
      acc
    }

    testDeferred("seq-index-write") {
      for (i <- xs.indices) xs(i) = i * 2
      xs(0) + xs(4)
    }

    testDeferred("seq-hof") {
      def sumBy(f: Int => Int): Int = {
        var acc = 0
        for (x <- xs) acc += f(x)
        acc
      }
      sumBy(_ * 3)
    }

    testDeferred("seq-match-element") {
      var acc = 0
      for (x <- xs) acc += (x match {
        case 1 => 100
        case 2 => 10
        case _ => 1
      })
      acc
    }
  }

  {
    case class V2(x: Int, y: Int)
    val vs = ListBuffer(V2(1, 2), V2(3, 4))

    testDeferred("seq-of-structs") {
      var acc = 0
      for (v <- vs) acc += v.x * v.y
      acc
    }

    testDeferred("seq-destructure") {
      var acc = 0
      for (V2(a, b) <- vs) acc += a + b
      acc
    }
  }

  testDeferred("while-sum") {
    var i   = 0
    var acc = 0
    while (i < 10) { acc += i; i += 1 }
    acc
  }

}
