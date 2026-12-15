package polyregion

import ClosureFixtures.*

class ClosureDeviceSuite extends RangeSuiteBase {

  same("hof-lambda-captures-callable-parameter") {
    def twice(f: Int => Int): Int = f(f(3))
    def quad(g: Int => Int): Int  = twice(y => g(y) + 1)
    quad(_ * 2)
  }
  same("hof-lambda-captures-callable-parameter-and-local") {
    val k                                 = 10
    def twice(f: Int => Int, x: Int): Int = f(f(x))
    def quad(g: Int => Int, x: Int): Int  = twice(y => g(y) + k, x)
    quad(_ * 2, 3) + quad(_ - 1, 4)
  }
  same("this-lambda-field")(Scaler(3).byField())
  same("this-lambda-method")(Scaler(3).byMethod())
  same("this-lambda-field-and-method")(Scaler(3).byBoth())
  same("this-lambda-nested")(Scaler(3).nested())
  same("this-lambda-explicit-this")(Scaler(3).viaThis())
}
