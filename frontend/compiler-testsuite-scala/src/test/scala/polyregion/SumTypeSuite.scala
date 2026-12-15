package polyregion

class SumTypeSuite extends BaseSuite {

  sealed trait Shape
  case class Circle(r: Int)       extends Shape
  case class Rect(w: Int, h: Int) extends Shape

  enum Colour { case Red, Green, Blue      }
  enum Op     { case Add(x: Int); case Neg }

  testDeferred("adt-match-first") {
    val s: Shape = Circle(3)
    s match {
      case Circle(r)  => r * r
      case Rect(w, h) => w * h
    }
  }

  testDeferred("adt-match-second") {
    val s: Shape = Rect(3, 4)
    s match {
      case Circle(r)  => r * r
      case Rect(w, h) => w * h
    }
  }

  testDeferred("adt-match-guard") {
    val s: Shape = Rect(3, 4)
    s match {
      case Rect(w, h) if w == h => 1
      case Rect(_, _)           => 2
      case Circle(_)            => 3
    }
  }

  testDeferred("adt-in-loop") {
    var acc = 0
    for (i <- 0 until 4) {
      val s: Shape = if (i % 2 == 0) Circle(i) else Rect(i, i)
      acc += (s match {
        case Circle(r)  => r
        case Rect(w, h) => w + h
      })
    }
    acc
  }

  testDeferred("enum-match") {
    val c = Colour.Green
    c match {
      case Colour.Red   => 1
      case Colour.Green => 2
      case Colour.Blue  => 3
    }
  }

  testDeferred("enum-ordinal") {
    val c = Colour.Blue
    c.ordinal
  }

  testDeferred("enum-equality") {
    val c = Colour.Blue
    if (c == Colour.Blue) 1 else 0
  }

  testDeferred("enum-with-params") {
    val o: Op = Op.Add(3)
    o match {
      case Op.Add(x) => x
      case Op.Neg    => -1
    }
  }

  testDeferred("option-some") {
    val o: Option[Int] = Some(3)
    o match {
      case Some(x) => x
      case None    => 0
    }
  }

  testDeferred("option-none") {
    val o: Option[Int] = None
    o match {
      case Some(x) => x
      case None    => 0
    }
  }

  testDeferred("option-getorelse") {
    val o: Option[Int] = Some(3)
    o.getOrElse(0)
  }

  {
    val capturedSome: Option[Int] = Some(7)
    val capturedNone: Option[Int] = None
    testDeferred("option-captured-some")(capturedSome.getOrElse(0))
    testDeferred("option-captured-none")(capturedNone.getOrElse(-1))
    testDeferred("option-captured-map")(capturedSome.map(_ * 2).getOrElse(0))
  }

  testDeferred("asinstanceof-identity-int") {
    val x = 42
    x.asInstanceOf[Int] + 1
  }

  testDeferred("asinstanceof-identity-double") {
    val x = 1.5
    x.asInstanceOf[Double] * 2
  }

  {
    case class V2(x: Int, y: Int)
    testDeferred("asinstanceof-identity-struct") {
      val v = V2(3, 4)
      v.asInstanceOf[V2].x
    }
  }

  testDeferred("isinstanceof-identity-int") {
    val x = 42
    if (x.isInstanceOf[Int]) 1 else 0
  }

  testDeferred("isinstanceof-identity-double") {
    val x = 1.5
    if (x.isInstanceOf[Double]) 1 else 0
  }

}
