package polyregion

class TupleSuite extends BaseSuite {

  testDeferred("pair-select") {
    val t = (1, 2)
    t._1 + t._2
  }

  testDeferred("pair-select-direct") {
    (1, 2)._2
  }

  testDeferred("pair-mixed-tpe") {
    val t = (1, 2.5)
    t._1 * t._2
  }

  testDeferred("pair-from-vals") {
    val a = 3
    val b = 4
    val t = (a, b)
    t._1 * t._2
  }

  testDeferred("triple-select") {
    val t = (1, 2, 3)
    t._1 + t._2 + t._3
  }

  testDeferred("pair-nested") {
    val t = ((1, 2), 3)
    t._1._1 + t._1._2 + t._2
  }

  testDeferred("pair-in-lambda") {
    val f = (x: Int) => (x, x * 2)
    val t = f(3)
    t._1 + t._2
  }

  testDeferred("pair-swap") {
    val t = (1, 2).swap
    t._1 * 10 + t._2
  }

}
