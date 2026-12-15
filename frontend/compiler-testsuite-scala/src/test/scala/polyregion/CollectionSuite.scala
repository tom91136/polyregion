package polyregion

import scala.collection.mutable.ListBuffer

private final class AlwaysMissingSeq extends IndexedSeq[Int] {
  override def length: Int                            = 3
  override def apply(index: Int): Int                 = index + 1
  override def contains[A1 >: Int](elem: A1): Boolean = false
}

private case class CollectionPoint(x: Int, y: Int)
private case class CollectionBag(xs: List[Int], scale: Int)

class CollectionSuite extends BaseSuite {

  testDeferred("list-built-sum") {
    val xs = List(1, 2, 3)
    xs.sum
  }

  testDeferred("list-built-fold") {
    val xs = List(1, 2, 3)
    xs.foldLeft(0)(_ + _)
  }

  testDeferred("list-built-foreach") {
    val xs  = List(1, 2, 3)
    var acc = 0
    for (x <- xs) acc += x
    acc
  }

  testDeferred("list-head-tail") {
    val xs = List(1, 2, 3)
    xs.head + xs.tail.head
  }

  testDeferred("list-cons-pattern") {
    val xs = List(1, 2, 3)
    xs match {
      case a :: b :: _ => a + b
      case _           => 0
    }
  }

  testDeferred("vector-built-sum") {
    val xs = Vector(1, 2, 3)
    xs.sum
  }

  testDeferred("list-nil") {
    val xs: List[Int] = Nil
    if (xs.isEmpty) 1 else 0
  }

  testDeferred("list-built-empty") {
    val xs = List[Int]()
    xs.sum
  }

  testDeferred("list-empty-factory") {
    val xs = List.empty[Int]
    xs.sum
  }

  testDeferred("vector-empty-factory") {
    val xs = Vector.empty[Int]
    xs.length
  }

  testDeferred("array-built-sum") {
    val xs  = Array(1, 2, 3)
    var acc = 0
    for (i <- 0 until xs.length) acc += xs(i)
    acc
  }

  testDeferred("yield-consumed-in-kernel") {
    val ys = for (i <- 0 until 4) yield i * 2
    ys.sum
  }

  testDeferred("map-consumed-in-kernel") {
    val xs = List(1, 2, 3)
    xs.map(_ * 2).sum
  }

  testDeferred("filter-consumed-in-kernel") {
    val xs = List(1, 2, 3, 4)
    xs.filter(_ % 2 == 0).sum
  }

  testDeferred("product-consumed-in-kernel") {
    (1 until 5).map(_ * 2).product
  }

  testDeferred("sum-of-empty-source") {
    (0 until 0).sum
  }

  testDeferred("descending-range-with-runtime-step") {
    val step = -2
    (5 to 1 by step).sum
  }

  testDeferred("custom-seq-override-is-not-fused") {
    val xs = new AlwaysMissingSeq
    if (xs.contains(2)) 1 else 0
  }

  {
    val xs = List(1, 2, 3)
    testDeferred("captured-list-sum") {
      var acc = 0
      for (x <- xs) acc += x
      acc
    }
  }

  {
    val xs = Vector(4, 5, 6)
    testDeferred("captured-vector-index") {
      xs(0) + xs(2)
    }
  }

  {
    val xs: List[Int] = Nil
    testDeferred("captured-list-empty")(if (xs.isEmpty) xs.length + 1 else 0)
  }

  {
    val ps = List(CollectionPoint(1, 2), CollectionPoint(3, 4), CollectionPoint(5, 6))
    testDeferred("captured-list-struct-elements") {
      var acc = 0
      for (p <- ps) acc += p.x * p.y
      acc
    }
  }

  {
    val bag = CollectionBag(List(1, 2, 3), 10)
    testDeferred("captured-list-in-captured-class") {
      var acc = 0
      for (x <- bag.xs) acc += x * bag.scale
      acc
    }
  }

  {
    val xs = ListBuffer(1, 2, 3)
    testDeferred("buffer-sum")(xs.sum)
    testDeferred("buffer-map-sum")(xs.map(_ * 2).sum)
    testDeferred("buffer-filter-sum")(xs.filter(_ % 2 == 1).sum)
    testDeferred("buffer-max")(xs.max)
    testDeferred("buffer-min")(xs.min)
    testDeferred("buffer-filter-max")(xs.filter(_ < 3).max)
    testDeferred("range-max")((3 until 9).max)
    testDeferred("buffer-fold")(xs.foldLeft(0)(_ + _))
    testDeferred("buffer-exists")(if (xs.exists(_ > 2)) 1 else 0)
    testDeferred("buffer-zip-index") {
      var acc = 0
      for ((x, i) <- xs.zipWithIndex) acc += x * i
      acc
    }
  }

  test("max-of-empty-traps") {
    val reported = offloadFailure((0 until 0).max)
    assert(reported.isDefined, "an extremum of an empty source must be reported to the host")
    assert(
      reported.exists(_.getMessage.contains("max of an empty collection")),
      s"unexpected report: ${reported.map(_.getMessage)}"
    )
  }

}
