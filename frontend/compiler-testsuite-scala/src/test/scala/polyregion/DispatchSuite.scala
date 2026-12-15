package polyregion

class DispatchSuite extends BaseSuite {

  sealed trait Shape {
    def area: Int
    def scaled: Int = area * 2
  }
  case class Square(side: Int) extends Shape {
    def area: Int = side * side
  }
  case class Rect(w: Int, h: Int) extends Shape {
    def area: Int            = w * h
    override def scaled: Int = area * 3
  }

  sealed trait Op { def apply(x: Int): Int }
  case object Inc extends Op { def apply(x: Int): Int = x + 1 }
  case object Dbl extends Op { def apply(x: Int): Int = x * 2 }

  enum Colour {
    case Red, Green
    def code: Int = this match {
      case Red   => 10
      case Green => 20
    }
  }

  testDeferred("abstract-method-first") {
    val s: Shape = Square(3)
    s.area
  }

  testDeferred("abstract-method-second") {
    val s: Shape = Rect(3, 4)
    s.area
  }

  testDeferred("abstract-method-runtime-choice") {
    val n        = 3
    val s: Shape = if (n > 2) Rect(3, 4) else Square(3)
    s.area
  }

  testDeferred("trait-default-method") {
    val s: Shape = Square(3)
    s.scaled
  }

  testDeferred("overridden-default-method") {
    val s: Shape = Rect(3, 4)
    s.scaled
  }

  testDeferred("dispatch-in-loop") {
    var acc = 0
    for (i <- 0 until 4) {
      val s: Shape = if (i % 2 == 0) Square(i) else Rect(i, 2)
      acc += s.area
    }
    acc
  }

  testDeferred("dispatch-through-object-case") {
    val op: Op = Inc
    op.apply(41)
  }

  testDeferred("dispatch-through-object-case-second") {
    val op: Op = Dbl
    op.apply(21)
  }

  testDeferred("enum-method") {
    val c = Colour.Green
    c.code
  }

  testDeferred("dispatch-via-argument") {
    def areaOf(s: Shape): Int = s.area
    areaOf(Rect(2, 5)) + areaOf(Square(4))
  }

}
