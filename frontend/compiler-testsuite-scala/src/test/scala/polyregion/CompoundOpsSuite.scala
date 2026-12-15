package polyregion

import polyregion.scalalang.*

import scala.reflect.ClassTag

class CompoundOpsSuite extends BaseSuite {

  {
    val xs = Buffer.tabulate[Double](100)(_.toDouble)
    val n  = xs.size
    testExpr("max-double") {
      var max = 0.0
      var i   = 0
      while (i < n) {
        max = math.max(max, xs(i))
        i += 1
      }
      max
    }
  }

  {
    val xs = Buffer.tabulate[Float](100)(_.toFloat)
    val n  = xs.size
    testExpr("max-float") {
      var max = 0f
      var i   = 0
      while (i < n) {
        max = math.max(max, xs(i))
        i += 1
      }
      max
    }
  }

  {
    val xs = Buffer.tabulate[Int](100)(identity)
    val n  = xs.size
    testExpr("max-int") {
      var max = 0
      var i   = 0
      while (i < n) {
        max = math.max(max, xs(i))
        i += 1
      }
      max
    }
  }

}
