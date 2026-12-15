package polyregion

import scala.annotation.nowarn

class MatchSuite extends BaseSuite {

  testDeferred("int-literal") {
    val x = 2
    x match {
      case 1 => 10
      case 2 => 20
      case _ => 30
    }
  }

  testDeferred("int-literal-default") {
    val x = 7
    x match {
      case 1 => 10
      case 2 => 20
      case _ => 30
    }
  }

  testDeferred("int-literal-first") {
    val x = 1
    x match {
      case 1 => 10
      case _ => 30
    }
  }

  testDeferred("bool-literal") {
    val x = false
    x match {
      case true  => 1
      case false => 2
    }
  }

  testDeferred("char-literal") {
    val x = 'b'
    x match {
      case 'a' => 1
      case 'b' => 2
      case _   => 3
    }
  }

  testDeferred("long-literal") {
    val x = 42L
    x match {
      case 41L => 1L
      case 42L => 2L
      case _   => 3L
    }
  }

  testDeferred("double-literal") {
    val x = 2.5
    x match {
      case 1.5 => 1.0
      case 2.5 => 2.0
      case _   => 3.0
    }
  }

  testDeferred("expr-scrutinee") {
    val a = 2
    val b = 3
    (a * b) match {
      case 5 => 1
      case 6 => 2
      case _ => 3
    }
  }

  testDeferred("wildcard-only") {
    val x = 9
    x match { case _ => 42 }
  }

  testDeferred("bind-wildcard") {
    val x = 9
    x match { case n => n * 2 }
  }

  testDeferred("bind-at") {
    val x = 4
    x match {
      case n @ 4 => n * 2
      case _     => 0
    }
  }

  testDeferred("alternative") {
    val x = 3
    x match {
      case 1 | 2 | 3 => 100
      case _         => 200
    }
  }

  testDeferred("alternative-miss") {
    val x = 5
    x match {
      case 1 | 2 | 3 => 100
      case _         => 200
    }
  }

  testDeferred("guard-first") {
    val x = 1
    x match {
      case n if n < 3 => 1
      case n if n < 9 => 2
      case _          => 3
    }
  }

  testDeferred("guard-second") {
    val x = 5
    x match {
      case n if n < 3 => 1
      case n if n < 9 => 2
      case _          => 3
    }
  }

  testDeferred("guard-fallthrough") {
    val x = 50
    x match {
      case n if n < 3 => 1
      case n if n < 9 => 2
      case _          => 3
    }
  }

  testDeferred("guard-on-literal") {
    val x   = 4
    val lim = 10
    x match {
      case 4 if lim > 5 => 1
      case 4            => 2
      case _            => 3
    }
  }

  testDeferred("guard-captures-outer") {
    val lim = 3
    val x   = 5
    x match {
      case n if n < lim => n
      case n            => n * 10
    }
  }

  testDeferred("nested-match") {
    val x = 2
    val y = 3
    x match {
      case 1 => 0
      case 2 =>
        y match {
          case 3 => 33
          case _ => 44
        }
      case _ => 55
    }
  }

  testDeferred("match-in-expr") {
    val x = 2
    1 + (x match {
      case 2 => 10
      case _ => 20
    }) * 2
  }

  testDeferred("match-side-effects") {
    var acc = 0
    val x   = 2
    x match {
      case 1 => acc += 1
      case 2 => acc += 2
      case _ => acc += 3
    }
    acc
  }

  testDeferred("match-body-block") {
    val x = 2
    x match {
      case 1 =>
        val a = 1
        a + 1
      case 2 =>
        val a = 10
        val b = 20
        a + b
      case _ => 0
    }
  }

  testDeferred("match-in-loop") {
    var acc = 0
    var i   = 0
    while (i < 6) {
      acc += (i match {
        case 0 => 100
        case 1 => 10
        case _ => 1
      })
      i += 1
    }
    acc
  }

  testDeferred("match-widen-num") {
    val x = 2
    val r: Double = x match {
      case 1 => 1.5
      case 2 => 2.5
      case _ => 0.0
    }
    r
  }

  testDeferred("typed-pattern") {
    val x = 42
    x match {
      case i: Int => i * 2
    }
  }

  {
    case class Vec2(x: Int, y: Int)
    testDeferred("case-class-destructure") {
      val v = Vec2(3, 4)
      v match {
        case Vec2(a, b) => a * b
      }
    }

    testDeferred("case-class-literal-field") {
      val v = Vec2(3, 4)
      v match {
        case Vec2(3, b) => b
        case Vec2(_, b) => b * 100
      }
    }

    testDeferred("case-class-guard") {
      val v = Vec2(3, 4)
      v match {
        case Vec2(a, b) if a > b => a
        case Vec2(a, b)          => b
      }
    }

    testDeferred("case-class-bind-whole") {
      val v = Vec2(3, 4)
      v match {
        case w @ Vec2(_, 4) => w.x + w.y
        case _              => 0
      }
    }

    testDeferred("case-class-result") {
      val n = 1
      val v = n match {
        case 1 => Vec2(1, 2)
        case _ => Vec2(3, 4)
      }
      v.x + v.y
    }
  }

  {
    case class Inner(a: Int)
    case class Outer(i: Inner, b: Int)
    testDeferred("case-class-nested") {
      val o = Outer(Inner(7), 9)
      o match {
        case Outer(Inner(a), b) => a + b
      }
    }
  }

  testDeferred("tuple-pattern") {
    val t = (1, 2)
    t match {
      case (a, b) => a + b
    }
  }

  testDeferred("tuple-pattern-literal") {
    val t = (1, 2)
    t match {
      case (1, b) => b
      case (_, b) => b * 10
    }
  }

  testDeferred("val-destructure-tuple") {
    val (a, b) = (3, 4)
    a * b
  }

  {
    case class Vec2(x: Int, y: Int)
    testDeferred("val-destructure-case-class") {
      val Vec2(a, b) = Vec2(3, 4): @nowarn
      a * b
    }
  }

}
