package polyregion

import scala.reflect.ClassTag

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
object OUT {
  val C: Int = 2
}

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
implicit class RI(val i: Int) {
  //  private val x : Int = 3
  //  val y : Int = 2
  //  println("1")

  @SuppressWarnings(Array("scalafix:RemoveUnused"))
  def max3(j: Int, u: RI): Int = {
    val mm = u.i
    i + j + OUT.C
  }
}

@SuppressWarnings(Array("scalafix:RemoveUnused"))
class ExtensionSuite extends BaseSuite {

  @SuppressWarnings(Array("bonsai:duplicate-shape"))
  case class V3(a: Float, b: Float, c: Float) {
    infix def add(that: V3): V3 = V3(a + that.a, b + that.b, c + that.c)
  }

  {
    val a = 1
    val b = 1
    testExpr {
      val x  = a.toFloat
      val xs = Array.ofDim[Float](3)
      xs(0) = x
      xs(1) = x + 1f
      xs(2) = x + 2f
      val y  = math.abs(x)
      val z  = V3(xs(0), 2f, 3f)
      val aa = z.add(z)
      // val m = (1d,2f)
      a.max3(b, 2) + z.a.toInt
      a.max(a)
      // V3(1,2,2)
    }
  }

}
