package polyregion

import polyregion.scalalang.*

import scala.collection.mutable

class CollectionLengthSuite extends BaseSuite {

  @SuppressWarnings(Array("bonsai:single-field-wrapper"))
  case class U(a: Int)
  case class V(a: Int, u: U)

  {
    val xs = Buffer[Float](41, 42, 43)

    val v = V(1, U(2))
    testExpr {
      val x = v
      x.a + x.a + x.u.a
    }
    testExpr(xs.length)
  }

  {
    val xs = mutable.ArrayBuffer[Int](1, 2, 3)
    testExpr(xs.size)
    testExpr(xs.length)
    testExpr(xs.length + xs.size + 10)
    testExpr {
      var i = 0;
      while (i < xs.length) { xs(0) = i; i += 1 }
    }
  }

  {
    val i = 0
    testExpr {
      i + 1
    }
  }

}
