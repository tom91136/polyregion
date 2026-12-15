package polyregion

class ValueReturnFloatingSuite extends ValueReturnBase {

  Fixtures.Floats.foreach(testValueReturn[Float](_))
  Fixtures.Doubles.foreach(testValueReturn[Double](_))

}
