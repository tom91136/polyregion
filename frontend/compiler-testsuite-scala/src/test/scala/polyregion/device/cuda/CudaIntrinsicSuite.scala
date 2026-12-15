package polyregion

import polyregion.scalalang.*

@SuppressWarnings(Array("bonsai:forwarded-static"))
class CudaIntrinsicSuite extends CudaIntrinsicBase {

  {
    val d   = 2.25d
    val e   = -2.5d
    val h   = 0.49999999999999994d
    val f   = 2.25f
    val g   = -2.5f
    val nd  = Double.NaN
    val nf  = Float.NaN
    val pz  = 0.0d
    val nz  = -0.0d
    val pzf = 0.0f
    val nzf = -0.0f

    cudaExpr[Double](java.lang.Math.sqrt(d))
    cudaExpr[Double](java.lang.StrictMath.sqrt(d))
    cudaExpr[Double](scala.math.sqrt(d))

    cudaExpr[Int](java.lang.Math.abs(-7))
    cudaExpr[Long](java.lang.Math.abs(-7L))
    cudaExpr[Float](java.lang.Math.abs(g))
    cudaExpr[Double](java.lang.Math.abs(e))

    cudaExpr[Int](java.lang.Math.min(3, -4))
    cudaExpr[Int](java.lang.Math.max(3, -4))
    cudaExpr[Long](java.lang.Math.min(3L, -4L))
    cudaExpr[Long](java.lang.Math.max(3L, -4L))
    cudaExpr[Float](java.lang.Math.min(f, g))
    cudaExpr[Float](java.lang.Math.max(f, g))
    cudaExpr[Double](java.lang.Math.min(d, e))
    cudaExpr[Double](java.lang.Math.max(d, e))
    cudaExpr[Float](java.lang.Math.min(nf, f))
    cudaExpr[Float](java.lang.Math.max(f, nf))
    cudaExpr[Double](java.lang.Math.min(nd, d))
    cudaExpr[Double](java.lang.Math.max(d, nd))
    cudaExpr[Double](1.0d / java.lang.Math.min(pz, nz))
    cudaExpr[Double](1.0d / java.lang.Math.max(pz, nz))
    cudaExpr[Float](1.0f / java.lang.Math.min(pzf, nzf))
    cudaExpr[Float](1.0f / java.lang.Math.max(pzf, nzf))
    cudaExpr[Int](scala.math.max(3, -4))
    cudaExpr[Double](scala.math.min(d, e))

    cudaExpr[Int](java.lang.Math.floorMod(-7, 3))
    cudaExpr[Int](java.lang.Math.floorMod(7, -3))
    cudaExpr[Int](java.lang.Math.floorMod(7, 3))
    cudaExpr[Long](java.lang.Math.floorMod(-7L, 3L))
    cudaExpr[Int](java.lang.Math.floorMod(-7L, 3))
    cudaExpr[Int](java.lang.Math.floorDiv(-7, 3))
    cudaExpr[Long](java.lang.Math.floorDiv(7L, -3L))

    val zero  = 0
    val zeroL = 0L
    testFails("floorDiv by zero")(java.lang.Math.floorDiv(7, zero))
    testFails("floorMod by zero")(java.lang.Math.floorMod(7, zero))
    testFails("long floorDiv by zero")(java.lang.Math.floorDiv(7L, zeroL))
    testFails("long floorMod by zero")(java.lang.Math.floorMod(7L, zeroL))
    testFails("division by zero")(7 / zero)
    testFails("remainder by zero")(7 % zero)
    testFails("long division by zero")(7L / zeroL)
    testFails("long remainder by zero")(7L % zeroL)
    testFails("unused division by zero") { 7 / zero; () }
    testFails("unused remainder by zero") { 7 % zero; () }
    testFails("unused long division by zero") { 7L / zeroL; () }
    testFails("unused long remainder by zero") { 7L % zeroL; () }

    cudaExpr[Double](java.lang.Math.signum(e))
    cudaExpr[Float](java.lang.Math.signum(g))
    cudaExpr[Int](java.lang.Integer.signum(-12))
    cudaExpr[Int](java.lang.Long.signum(-12L))

    cudaExpr[Long](java.lang.Math.round(d))
    cudaExpr[Long](java.lang.Math.round(e))
    cudaExpr[Long](java.lang.Math.round(h))
    cudaExpr[Int](java.lang.Math.round(f))
    cudaExpr[Int](java.lang.Math.round(g))
    cudaExpr[Long](scala.math.round(e))

    cudaExpr[Double](java.lang.Math.copySign(d, e))
    cudaExpr[Double](java.lang.Math.toRadians(d))
    cudaExpr[Double](java.lang.Math.toDegrees(d))

    cudaExpr[Int](java.lang.Integer.bitCount(0x55aa55aa))
    cudaExpr[Int](java.lang.Long.bitCount(0x55aa55aa55aa55aaL))
    cudaExpr[Int](java.lang.Integer.numberOfLeadingZeros(0x00ff0000))
    cudaExpr[Int](java.lang.Integer.numberOfLeadingZeros(0))
    cudaExpr[Int](java.lang.Long.numberOfLeadingZeros(1L << 40))
    cudaExpr[Int](java.lang.Long.numberOfLeadingZeros(0L))
    cudaExpr[Int](java.lang.Integer.numberOfTrailingZeros(0x00ff0000))
    cudaExpr[Int](java.lang.Long.numberOfTrailingZeros(1L << 40))
    cudaExpr[Int](java.lang.Integer.rotateLeft(0x80000001, 5))
    cudaExpr[Int](java.lang.Integer.compare(3, 9))
    cudaExpr[Int](java.lang.Float.floatToRawIntBits(f))
    cudaExpr[Boolean](java.lang.Double.isNaN(nd))
    cudaExpr[Boolean](java.lang.Double.isInfinite(d))

    val iMin = Int.MinValue
    val lMin = Long.MinValue
    val m1   = -1
    val m1l  = -1L
    val nanA = java.lang.Float.intBitsToFloat(0x7fc00001)
    val nanB = java.lang.Float.intBitsToFloat(0x7fc00002)
    val nanC = java.lang.Double.longBitsToDouble(0x7ff8000000000001L)
    val nanD = java.lang.Double.longBitsToDouble(0x7ff8000000000002L)
    val neg3 = -3
    cudaExpr[Int](iMin / m1)
    cudaExpr[Int](iMin % m1)
    cudaExpr[Long](lMin / m1l)
    cudaExpr[Long](lMin % m1l)

    cudaExpr[Int](java.lang.Math.floorDiv(iMin, m1))
    cudaExpr[Int](java.lang.Math.floorMod(iMin, m1))
    cudaExpr[Long](java.lang.Math.floorDiv(lMin, m1l))
    cudaExpr[Long](java.lang.Math.floorMod(lMin, m1l))
    cudaExpr[Long](java.lang.Math.floorDiv(lMin, m1))
    cudaExpr[Int](java.lang.Math.floorMod(lMin, m1))
    cudaExpr[Int](java.lang.Math.abs(iMin))
    cudaExpr[Long](java.lang.Math.abs(lMin))
    cudaExpr[Int](java.lang.Integer.lowestOneBit(iMin))
    cudaExpr[Long](java.lang.Long.lowestOneBit(lMin))

    cudaExpr[Int](java.lang.Integer.bitCount(m1))
    cudaExpr[Int](java.lang.Long.bitCount(m1l))
    cudaExpr[Int](java.lang.Integer.numberOfLeadingZeros(m1))
    cudaExpr[Int](java.lang.Integer.numberOfLeadingZeros(iMin))
    cudaExpr[Int](java.lang.Integer.numberOfTrailingZeros(iMin))
    cudaExpr[Int](java.lang.Long.numberOfTrailingZeros(lMin))
    cudaExpr[Int](java.lang.Long.numberOfLeadingZeros(m1l))
    cudaExpr[Int](java.lang.Integer.rotateLeft(0x80000001, neg3))
    cudaExpr[Int](java.lang.Integer.rotateRight(0x80000001, neg3))
    cudaExpr[Long](java.lang.Long.rotateLeft(lMin, neg3))

    cudaExpr[Int](java.lang.Float.floatToRawIntBits(java.lang.Math.min(nanA, nanB)))
    cudaExpr[Int](java.lang.Float.floatToRawIntBits(java.lang.Math.max(nanA, nanB)))
    cudaExpr[Long](java.lang.Double.doubleToRawLongBits(java.lang.Math.min(nanC, nanD)))
    cudaExpr[Long](java.lang.Double.doubleToRawLongBits(java.lang.Math.max(nanC, nanD)))
    cudaExpr[Boolean](java.lang.Float.isNaN(nanA))
    cudaExpr[Boolean](java.lang.Double.isInfinite(Double.PositiveInfinity))
    cudaExpr[Boolean](java.lang.Double.isFinite(nd))
    cudaExpr[Int](java.lang.Math.round(nf))
    cudaExpr[Long](java.lang.Math.round(nd))
  }
}
