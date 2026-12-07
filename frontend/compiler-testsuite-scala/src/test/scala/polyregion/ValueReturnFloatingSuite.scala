package polyregion

class ValueReturnFloatingSuite extends ValueReturnBase {

  testValueReturn[Float](1.4e-45f)
  testValueReturn[Float](1.17549435e-38f)
  testValueReturn[Float](3.4028235e+38f)
  testValueReturn[Float](0.0f / 0.0f)
  testValueReturn[Float](1)
  testValueReturn[Float](-1)
  testValueReturn[Float](0)
  testValueReturn[Float](42)
  testValueReturn[Float](3.14159265358979323846f)

  testValueReturn[Double](4.9e-324d)
  testValueReturn[Double](2.2250738585072014e-308d)
  testValueReturn[Double](1.7976931348623157e+308d)
  testValueReturn[Double](0.0f / 0.0d)
  testValueReturn[Double](1)
  testValueReturn[Double](-1)
  testValueReturn[Double](0)
  testValueReturn[Double](42)
  testValueReturn[Double](3.14159265358979323846d)

}
