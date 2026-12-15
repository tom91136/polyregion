package polyregion

class ValueReturnIntegerSuite extends ValueReturnBase {

  Fixtures.Ints.foreach(testValueReturn[Int](_))
  Fixtures.Longs.foreach(testValueReturn[Long](_))

}
