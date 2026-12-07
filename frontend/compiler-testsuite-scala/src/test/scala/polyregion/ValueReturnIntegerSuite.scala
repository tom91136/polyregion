package polyregion

class ValueReturnIntegerSuite extends ValueReturnBase {

  testValueReturn[Int](0x80000000)
  testValueReturn[Int](0x7fffffff)
  testValueReturn[Int](1)
  testValueReturn[Int](-1)
  testValueReturn[Int](0)
  testValueReturn[Int](42)

  testValueReturn[Long](0x8000000000000000L)
  testValueReturn[Long](0x7fffffffffffffffL)
  testValueReturn[Long](1)
  testValueReturn[Long](-1)
  testValueReturn[Long](0)
  testValueReturn[Long](42)

}
