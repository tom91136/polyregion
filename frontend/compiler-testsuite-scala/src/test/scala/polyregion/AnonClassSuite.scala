package polyregion

class AnonClassSuite extends BaseSuite {

  trait Box { def get: Int }

  abstract class Cursor {
    def hasNext: Boolean
    def next(): Int
  }

  testDeferred("anon-const") {
    val b = new Box { def get: Int = 42 }
    b.get
  }

  testDeferred("anon-capture") {
    val k = 7
    val b = new Box { def get: Int = k * 2 }
    b.get
  }

  testDeferred("anon-state") {
    val n = 5
    val it = new Cursor {
      var i           = 0
      def hasNext     = i < n
      def next(): Int = { val r = i; i += 1; r }
    }
    var acc = 0
    while (it.hasNext) acc += it.next()
    acc
  }

  testDeferred("anon-nested") {
    val a = new Box { def get: Int = 3 }
    val b = new Box { def get: Int = a.get + 4 }
    b.get
  }

  testDeferred("anon-wraps-anon") {
    val n = 4
    val inner = new Cursor {
      var i           = 0
      def hasNext     = i < n
      def next(): Int = { val r = i; i += 1; r }
    }
    val outer = new Cursor {
      def hasNext     = inner.hasNext
      def next(): Int = inner.next() * 10
    }
    var acc = 0
    while (outer.hasNext) acc += outer.next()
    acc
  }

  trait Step[A] { def next(): A }

  trait Overloaded {
    def value(x: Int): Int
    def value(x: Double): Double
  }

  testDeferred("anon-generic") {
    def firstOf[A](xs: Array[A]): A = {
      val it = new Step[A] {
        var i         = 0
        def next(): A = { val r = xs(i); i += 1; r }
      }
      it.next()
    }
    firstOf(Array(9, 8, 7))
  }

  testDeferred("anon-generic-two-types") {
    def secondOf[A](xs: Array[A]): A = {
      val it = new Step[A] {
        var i         = 0
        def next(): A = { val r = xs(i); i += 1; r }
      }
      it.next()
      it.next()
    }
    secondOf(Array(9, 8, 7)) + secondOf(Array(0.5, 2.25, 4.0))
  }

  final class Repeat[B](v: B) extends Step[B] { def next(): B = v }

  testDeferred("generic-class-two-types") {
    val a: Step[Int]    = Repeat(3)
    val b: Step[Double] = Repeat(1.5)
    a.next() + b.next()
  }

  test("anon-generic-unfixed-is-refused") {
    val errors = compileErrors(
      "offload1(using AssertTarget.Offload) { def lengthOf[A](xs: Array[A]): Box = new Box { def get: Int = xs.length }; lengthOf(Array(1, 2)).get }"
    )
    assert(errors.contains("Cannot devirtualise generic candidate classes"), errors)
  }

  test("local-class-shadowed-type-parameter-is-refused") {
    val errors = compileErrors(
      "offload1(using AssertTarget.Offload) { def head[A](xs: Array[A]): A = { class Same[A](ys: Array[A]) extends Step[A] { def next(): A = ys(0) }; val s: Step[A] = Same(xs); s.next() }; head(Array(1, 2)) }"
    )
    assert(errors.contains("declared more than once"), errors)
  }

  def upTo(n: Int): Cursor = new Cursor {
    var i           = 0
    def hasNext     = i < n
    def next(): Int = { val r = i; i += 1; r }
  }

  testDeferred("anon-from-factory") {
    val it  = upTo(6)
    var acc = 0
    while (it.hasNext) acc += it.next()
    acc
  }

  testDeferred("anon-overloaded-methods") {
    val x = new Overloaded {
      def value(x: Int): Int       = x + 1
      def value(x: Double): Double = x + 2.0
    }
    x.value(3) + x.value(4.0).toInt
  }

}
