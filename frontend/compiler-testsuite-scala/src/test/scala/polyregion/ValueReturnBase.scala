package polyregion

abstract class ValueReturnBase extends BaseSuite {

  inline def testValueReturn[A](inline r: A): Unit = if (Toggles.ValueReturnSuite) {
    test(s"${r.getClass}-const=$r")(assertOffloadValue(offload1(r)))
    val x: A = r
    test(s"${r.getClass}-ref1=$r")(assertOffloadValue(offload1(x)))
    val y: A = x
    test(s"${r.getClass}-ref2=$r")(assertOffloadValue(offload1(y)))
    val z: A = y
    test(s"${r.getClass}-ref3=$r")(assertOffloadValue(offload1(z)))
  }

}
