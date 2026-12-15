package polyregion

import scala.collection.mutable.ListBuffer

class StdLibSeqSuite extends BaseSuite {

  testDeferred("forall-true")(if (List(2, 4, 6).forall(_ % 2 == 0)) 1 else 0)
  testDeferred("forall-false")(if (List(2, 3, 6).forall(_ % 2 == 0)) 1 else 0)
  testDeferred("count")(List(1, 2, 3, 4, 5).count(_ % 2 == 1))
  testDeferred("count-range")((0 until 10).count(_ > 6))
  testDeferred("exists-empty")(if (List[Int]().exists(_ > 0)) 1 else 0)
  testDeferred("forall-empty")(if (List[Int]().forall(_ > 0)) 1 else 0)

  testDeferred("head-of-list")(List(7, 8, 9).head)
  testDeferred("last-of-list")(List(7, 8, 9).last)
  testDeferred("apply-index")(List(7, 8, 9)(1))
  testDeferred("is-empty")(if (List[Int]().isEmpty) 1 else 0)
  testDeferred("non-empty")(if (List(1).nonEmpty) 1 else 0)
  testDeferred("length-of-list")(List(1, 2, 3, 4).length)
  testDeferred("size-of-list")(List(1, 2, 3, 4).size)

  test("last-of-empty-traps") {
    val reported = offloadFailure(List[Int]().last)
    assert(reported.isDefined, "the last of an empty list must be reported to the host")
    assert(
      reported.exists(_.getMessage.contains("last of an empty list")),
      s"unexpected report: ${reported.map(_.getMessage)}"
    )
  }

  test("apply-out-of-range-traps") {
    val reported = offloadFailure(List(7, 8, 9)(3))
    assert(reported.isDefined, "an out of range index must be reported to the host")
    assert(
      reported.exists(_.getMessage.contains("index out of range")),
      s"unexpected report: ${reported.map(_.getMessage)}"
    )
  }

  testDeferred("reduce")(List(1, 2, 3, 4).reduce(_ + _))
  testDeferred("fold-right")(List(1, 2, 3).foldRight(0)(_ - _))
  testDeferred("sum-double")(List(1.5, 2.5).sum)
  testDeferred("contains")(if (List(1, 2, 3).contains(2)) 1 else 0)
  testDeferred("index-of")(List(4, 5, 6).indexOf(5))
  testDeferred("min-by")(List(5, 2, 9).minBy(x => x * x))
  testDeferred("max-by")(List(5, 2, 9).maxBy(x => -x))

  test("reduce-of-empty-traps") {
    val reported = offloadFailure(List[Int]().reduce(_ + _))
    assert(reported.isDefined, "a reduction with no unit must report an empty source to the host")
    assert(
      reported.exists(_.getMessage.contains("reduce of an empty collection")),
      s"unexpected report: ${reported.map(_.getMessage)}"
    )
  }

  testDeferred("filter-map-sum")(List(1, 2, 3, 4, 5).filter(_ % 2 == 1).map(_ * 10).sum)
  testDeferred("map-filter-count")((0 until 20).map(_ * 3).count(_ % 2 == 0))
  testDeferred("nested-stage-max")((1 to 5).map(_ * 2).filter(_ > 4).max)
  testDeferred("stage-forall")(if ((1 to 4).map(_ * 2).forall(_ % 2 == 0)) 1 else 0)

  testDeferred("nested-for-sum") {
    var acc = 0
    for {
      i <- 0 until 3
      j <- 0 until 3
    } acc += i * j
    acc
  }

  testDeferred("for-with-guard") {
    var acc = 0
    for (i <- 0 until 10 if i % 3 == 0) acc += i
    acc
  }

  testDeferred("while-over-list") {
    var xs: List[Int] = List(1, 2, 3)
    var acc           = 0
    while (xs.nonEmpty) { acc += xs.head; xs = xs.tail }
    acc
  }

  testDeferred("range-by-step") {
    var acc = 0
    for (i <- 0 until 10 by 3) acc += i
    acc
  }

  testDeferred("range-inclusive")((1 to 4).sum)
  testDeferred("range-inclusive-step")((1 to 9 by 3).sum)
  testDeferred("range-inclusive-descending") {
    var acc = 0
    for (i <- 5 to 1 by -1) acc += i
    acc
  }
  testDeferred("range-reverse-sum")((4 to 1 by -1).sum)
  testDeferred("range-descending-foreach") {
    var acc = 0
    for (i <- 10 until 0 by -2) acc += i
    acc
  }

  {
    val xs = ListBuffer(3, 1, 2)
    testDeferred("buffer-count")(xs.count(_ > 1))
    testDeferred("buffer-forall")(if (xs.forall(_ > 0)) 1 else 0)
    testDeferred("buffer-reduce")(xs.reduce(_ + _))
    testDeferred("buffer-contains")(if (xs.contains(2)) 1 else 0)
    testDeferred("buffer-indices-sum") {
      var acc = 0
      for (i <- xs.indices) acc += xs(i)
      acc
    }
  }

  testDeferred("array-literal-index")(Array(4, 5, 6)(2))
  testDeferred("array-update") {
    val a = Array(1, 2, 3)
    a(1) = 9
    a(0) + a(1) + a(2)
  }

}
