package polyregion

object ClosureFixtures {

  class Scaler(val k: Int) {
    def scale(x: Int): Int                = x * k
    def twice(f: Int => Int, x: Int): Int = f(f(x))
    def byField(): Int                    = twice(y => y * k, 5)
    def byMethod(): Int                   = twice(y => scale(y) + 1, 5)
    def byBoth(): Int                     = twice(y => scale(y) + k, 5)
    def nested(): Int                     = twice(y => twice(z => z + k, y), 5)
    def viaThis(): Int                    = twice(y => this.scale(y), 5)
    def plain(x: Int): Int                = (0 until 3).map(i => i * k).foldLeft(x)(_ + _)
  }
}
