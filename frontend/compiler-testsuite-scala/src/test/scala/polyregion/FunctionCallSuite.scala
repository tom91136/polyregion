package polyregion

import polyregion.scalalang.blocking.Host

// import scala.compiletime.*
import scala.annotation.tailrec
import scala.compiletime.testing.typeCheckErrors
import scala.reflect.ClassTag

object FunctionCallSuite {
  class CallBox(var x: Int) {
    def nested(y: Int): Int = {
      def scaled(by: Int): Int = y * by + x
      scaled(2) + scaled(3)
    }
    @SuppressWarnings(Array("scalafix:PatternShadow.local-shadow"))
    def shadowed(y: Int): Int = {
      def offset(by: Int): Int = y * by - x
      offset(2) * 1000 + this.offset(3)
    }
    def offset(by: Int): Int = by * x
  }
  class CallHolder(var inner: CallBox)
  @SuppressWarnings(Array("scalafix:MutableExposure.exposed-mutable"))
  class CallItems(var xs: Array[Int])

  object Own {
    private val base         = List(1, 2).sum
    val step: Int            = List(3, 4).sum
    var counter: Int         = 9
    def add(x: Int): Int     = x + base
    def addTwo(x: Int): Int  = add(add(x))
    def stepped(x: Int): Int = x + step
    def counted(x: Int): Int = x + counter
    def count(): Unit        = counter += 1
    def nested(x: Int): Int = {
      def scaled(by: Int): Int = x * by + base
      scaled(2) + scaled(3)
    }
    def nestedAgain(x: Int): Int = {
      def scaled(by: Int): Int = x * by - base
      scaled(5) + scaled(7)
    }
    def parity(x: Int): Int = {
      def even(n: Int): Boolean = if (n == 0) true else odd(n - 1)
      def odd(n: Int): Boolean  = if (n == 0) false else even(n - 1)
      if (even(x)) 1 else 2
    }
    def last(xs: Array[Int]): Int             = xs(xs.length - 1)
    def lastPlus(xs: Array[Int], x: Int): Int = last(xs) + x
    @tailrec
    def sumTo(n: Int, total: Int): Int = if (n == 0) total + base else sumTo(n - 1, total + n)

    def launched(x: Int): Int =
      BaseSuite.offloadResult(Host.context)(add(x) + addTwo(x) + nested(x)).fold(throw _, identity)
  }
}

class FunctionCallSuite extends BaseSuite {

  import FunctionCallSuite.*

  {
    object A {
      @SuppressWarnings(Array("scalafix:FinalValPascalCase.final-val-name"))
      val x                          = 42d
      def double(x: Double): Double  = x * 2.0
      def double2(y: Double): Double = x * y * 2.0
      @SuppressWarnings(Array("bonsai:identity-member"))
      def first(a: Int, b: Int) = a

      inline def doubleInline(x: Double)                     = x * 2.0
      inline def doubleInlineAll(inline x: Double)           = x * 2.0
      inline def timesInlineMix(inline x: Double, y: Double) = x * y
    }

    testExpr("module-inline-all-const")(A.doubleInlineAll(1f))
    testExpr("module-inline-all")(A.doubleInlineAll(A.x))
    testExpr("module-inline-all-nest")(A.doubleInlineAll(A.doubleInlineAll(A.doubleInlineAll(A.x))))
    testExpr("module-inline-all-nest")(A.doubleInlineAll(A.doubleInlineAll(A.doubleInlineAll(1f))))

    testExpr("module-inline-const")(A.doubleInline(1f))
    testExpr("module-inline")(A.doubleInline(A.x))
    testExpr("module-inline-nest")(A.doubleInline(A.doubleInline(A.doubleInline(A.x))))
    testExpr("module-inline-nest")(A.doubleInline(A.doubleInline(A.doubleInline(1f))))

    testExpr("module-inlinemix")(A.timesInlineMix(A.x, 2f))
    testExpr("module-inlinemix-nest")(A.timesInlineMix(A.timesInlineMix(A.timesInlineMix(A.x, 2f), 3f), 4f))

    testExpr("module-const-1")(A.double(1.0))
    testExpr("module-const-2")(A.double2(1.0))
    testExpr("module")(A.double(A.x))

    testExpr("module-const-mix")(A.double(1f) * A.double(A.x))
    testExpr("module-nest")(A.double(A.double(A.double(A.x))))

    testExpr("module-named-first")(A.first(a = 1, b = 2))
    testExpr("module-named-first-partial")(A.first(a = 1, 2))
    testExpr("module-named-second")(A.first(b = 1, a = 2))
    testExpr("module-named-second-partial")(A.first(1, b = 2))
  }

  {
    // Local-scope defs, part of this test class.
    // This mainly tests references w.r.t class initialisers (called local dummy).
    val seed                      = 42d
    def doubled(x: Double)        = x * 2.0
    def doubledProduct(y: Double) = seed * y * 2.0
    def firstOf(a: Int, b: Int)   = a

    inline def doubledInline(x: Double)                      = x * 2.0
    inline def doubledInlineAll(inline x: Double)            = x * 2.0
    inline def timesInlineMixed(inline x: Double, y: Double) = x * y

    testExpr("class-init-inline-all-const")(doubledInlineAll(1f))
    testExpr("class-init-inline-all")(doubledInlineAll(seed))
    testExpr("class-init-inline-all-nest")(doubledInlineAll(doubledInlineAll(doubledInlineAll(seed))))
    testExpr("class-init-inline-all-nest")(doubledInlineAll(doubledInlineAll(doubledInlineAll(1f))))

    testExpr("class-init-inline-const")(doubledInline(1f))
    testExpr("class-init-inline")(doubledInline(seed))
    testExpr("class-init-inline-nest")(doubledInline(doubledInline(doubledInline(seed))))
    testExpr("class-init-inline-nest")(doubledInline(doubledInline(doubledInline(1f))))

    testExpr("class-init-inlinemix")(timesInlineMixed(seed, 2f))
    testExpr("class-init-inlinemix-nest")(timesInlineMixed(timesInlineMixed(timesInlineMixed(seed, 2f), 3f), 4f))

    testExpr("class-init-const-1")(doubled(1.0))
    testExpr("class-init-const-2")(doubledProduct(1.0))
    testExpr("class-init")(doubled(seed))

    testExpr("class-init-const-mix")(doubled(1f) * doubled(seed))
    testExpr("class-init-nest")(doubled(doubled(doubled(seed))))

    testExpr("class-init-named-first")(firstOf(a = 1, b = 2))
    testExpr("class-init-named-first-partial")(firstOf(a = 1, 2))
    testExpr("class-init-named-second")(firstOf(b = 1, a = 2))
    testExpr("class-init-named-second-partial")(firstOf(1, b = 2))
  }

  {
    @SuppressWarnings(Array("scalafix:PatternShadow.local-shadow"))
    val x                 = 3d
    def scaled(y: Double) = x * y
    testExpr("class-init-capture-shadowing-member")(scaled(2.0))
  }

  {
    val offset             = 5d
    def shifted(y: Double) = offset + y
    def twice(y: Double)   = shifted(shifted(y))
    testExpr("class-init-capture-unique-name")(shifted(1.0))
    testExpr("class-init-capture-through-def")(twice(1.0))
  }

  private def methodLocalCapture(step: Int): Unit = {
    val base            = 40
    def advance(y: Int) = base + step + y
    assertOffloadValue(offload1(advance(1) * 1000 + step))
  }
  test("method-local-capture")(methodLocalCapture(2))

  test("a local def assigning an enclosing var is refused") {
    val errors = typeCheckErrors("""
      var total = 0
      def bump(): Unit = total += 1
      offload0(using AssertTarget.Offload)(bump())
    """)
    assert(
      errors.exists(_.message.contains("`bump` assigns `total` from an enclosing scope")),
      errors.map(_.message).mkString("\n")
    )
  }

  test("kernel-def-writes-captured-var")(assertOffloadValue {
    var n = 4
    offload1 {
      def bump(): Unit = n += 1
      bump()
      n
    }
  })

  test("kernel-def-with-param-writes-captured-var")(assertOffloadValue {
    var n = 4
    offload1 {
      def add(k: Int): Unit = n += k
      add(3)
      n
    }
  })

  test("kernel-def-writes-captured-var-twice")(assertOffloadValue {
    var n = 4
    offload1 {
      def bump(): Unit = n += 1
      bump()
      bump()
      n
    }
  })

  test("kernel-def-writes-kernel-var")(assertOffloadValue(offload1 {
    var m            = 4
    def bump(): Unit = m += 1
    bump()
    m
  }))

  test("kernel-def-writes-through-nested-def")(assertOffloadValue {
    var n = 4
    offload1 {
      def outer(): Unit = {
        def inner(): Unit = n += 1
        inner()
        inner()
      }
      outer()
      n
    }
  })

  test("kernel-def-keeps-argument-read-before-write")(assertOffloadValue {
    var n = 4
    offload1 {
      def advance(before: Int): Int = {
        n += 1
        before * 100 + n
      }
      advance(n)
    }
  })

  test("kernel-lambda-writes-captured-var")(assertOffloadValue {
    var n = 4
    offload1 {
      val add = (k: Int) => n += k
      add(3)
      n
    }
  })

  test("kernel-lambda-argument-writes-captured-var")(assertOffloadValue {
    var n = 4
    offload1 {
      def run(f: Int => Unit): Unit = {
        f(1)
        f(2)
      }
      run(k => n += k)
      n
    }
  })

  test("kernel-def-keeps-object-argument-across-capture-write")(assertOffloadValue(offload1 {
    var o = CallHolder(CallBox(1))
    def f(i: CallBox): Int = {
      o.inner = CallBox(9)
      i.x
    }
    f(o.inner)
  }))

  test("kernel-def-keeps-array-argument-across-capture-write")(assertOffloadValue {
    val a = CallItems(Array(1))
    val b = CallItems(Array(9))
    offload1 {
      val h = CallItems(a.xs)
      def f(xs: Array[Int]): Int = {
        h.xs = b.xs
        xs(0)
      }
      f(h.xs)
    }
  })

  test("kernel-def-keeps-object-argument-across-nested-write")(assertOffloadValue(offload1 {
    var o = CallHolder(CallBox(1))
    def f(i: CallBox): Int = {
      def replace(): Unit = o.inner = CallBox(9)
      replace()
      i.x
    }
    f(o.inner)
  }))

  test("kernel-def-object-argument-sees-field-write")(assertOffloadValue(offload1 {
    val o = CallHolder(CallBox(1))
    def f(i: CallBox): Int = {
      o.inner.x = 7
      i.x
    }
    f(o.inner)
  }))

  test("kernel-def-object-argument-write-reaches-caller")(assertOffloadValue(offload1 {
    var m = 4
    val o = CallHolder(CallBox(1))
    def f(i: CallBox): Unit = {
      m += 1
      i.x = m
    }
    f(o.inner)
    o.inner.x
  }))

  test("operand-order-block-write")(assertOffloadValue {
    var m = 4
    offload1(m + { m += 1; m })
  })

  test("operand-order-def-write")(assertOffloadValue {
    var m = 4
    offload1 {
      def next(): Int = { m += 1; m }
      m + next()
    }
  })

  test("operand-order-two-writing-calls")(assertOffloadValue(offload1 {
    var m           = 4
    def next(): Int = { m += 1; m }
    next() - next()
  }))

  test("operand-order-writing-receiver")(assertOffloadValue(offload1 {
    var m           = 4
    def next(): Int = { m += 1; m }
    next() - (m + 1)
  }))

  test("operand-order-read-then-write-args")(assertOffloadValue(offload1 {
    var m                      = 4
    def next(): Int            = { m += 1; m }
    def f(a: Int, b: Int): Int = a * 100 + b
    f(m, next())
  }))

  test("operand-order-write-then-read-args")(assertOffloadValue(offload1 {
    var m                      = 4
    def next(): Int            = { m += 1; m }
    def f(a: Int, b: Int): Int = a * 100 + b
    f(next(), m)
  }))

  test("operand-order-read-then-writing-call-with-args")(assertOffloadValue(offload1 {
    var m                      = 5
    def bump(k: Int): Int      = { m += k; m }
    def f(a: Int, b: Int): Int = a * 100 + b
    f(m, bump(1))
  }))

  test("operand-order-read-plus-writing-call-with-args")(assertOffloadValue(offload1 {
    var m                 = 5
    def bump(k: Int): Int = { m += k; m }
    m + bump(1)
  }))

  test("operand-order-write-through-local-alias")(assertOffloadValue(offload1 {
    val o                      = CallBox(1)
    def f(a: Int, b: Int): Int = a * 100 + b
    f(o.x, { val h = o; h.x = 5; 0 })
  }))

  test("operand-order-read-through-local-alias")(assertOffloadValue(offload1 {
    val o                      = CallBox(1)
    def f(a: Int, b: Int): Int = a * 100 + b
    f({ val h = o; h.x }, { o.x = 5; 0 })
  }))

  test("object-alias-write-after-read")(assertOffloadValue(offload1 {
    val o = CallBox(1)
    val h = o
    val a = o.x
    h.x = 5
    a
  }))

  test("object-alias-read-before-write")(assertOffloadValue(offload1 {
    val o = CallBox(1)
    val h = o
    val a = h.x
    o.x = 5
    a
  }))

  test("object-alias-inner-write-after-read")(assertOffloadValue(offload1 {
    val o = CallHolder(CallBox(1))
    val i = o.inner
    val a = o.inner.x
    i.x = 5
    a
  }))

  test("object-alias-expression-reuse")(assertOffloadValue(offload1 {
    val o = CallBox(1)
    val h = o
    val a = o.x + 1
    h.x = 5
    val b = o.x + 1
    a * 100 + b
  }))

  test("object-parameter-write-after-read")(assertOffloadValue(offload1 {
    def set(b: CallBox): Unit = b.x = 5
    val o                     = CallBox(1)
    val a                     = o.x
    set(o)
    a
  }))

  test("object-parameter-inner-write-after-read")(assertOffloadValue(offload1 {
    def set(b: CallHolder): Unit = b.inner.x = 5
    val o                        = CallHolder(CallBox(1))
    val a                        = o.inner.x
    set(o)
    a
  }))

  test("operand-order-nested")(assertOffloadValue(offload1 {
    var m           = 4
    def next(): Int = { m += 1; m }
    (m + next()) * 100 + (m * 10 + next())
  }))

  test("operand-order-curried")(assertOffloadValue(offload1 {
    var m                      = 4
    def next(): Int            = { m += 1; m }
    def f(a: Int)(b: Int): Int = a * 100 + b
    f(m)(next())
  }))

  test("operand-order-curried-writes")(assertOffloadValue(offload1 {
    var m                      = 4
    def next(): Int            = { m += 1; m }
    def f(a: Int)(b: Int): Int = a * 100 + b
    f(next())(next())
  }))

  test("operand-order-lambda-args")(assertOffloadValue(offload1 {
    var m           = 4
    def next(): Int = { m += 1; m }
    val f           = (a: Int, b: Int) => a * 100 + b
    f(m, next())
  }))

  test("operand-order-while-condition")(assertOffloadValue(offload1 {
    var m           = 0
    var k           = 0
    def next(): Int = { m += 1; m }
    while (m + next() < 10) k += 1
    k * 100 + m
  }))

  test("operand-order-callable-parameter")(assertOffloadValue(offload1 {
    var m                     = 4
    def g(f: Int => Int): Int = m + f(1)
    g { k =>
      m += k; m
    }
  }))

  test("operand-order-compound-assign")(assertOffloadValue(offload1 {
    var m           = 4
    def next(): Int = { m += 1; m }
    m += next()
    m
  }))

  test("operand-order-array-element")(assertOffloadValue {
    val h = CallItems(Array(0))
    offload1 {
      h.xs(0) = 3
      h.xs(0) + { h.xs(0) = 5; 1 }
    }
  })

  test("operand-order-array-index")(assertOffloadValue {
    val h = CallItems(Array(0, 0))
    offload1 {
      h.xs(0) = 0
      h.xs(1) = 0
      var i = 0
      h.xs(i) = { i += 1; 7 }
      h.xs(0) * 100 + h.xs(1)
    }
  })

  test("operand-order-field-read")(assertOffloadValue(offload1 {
    val o = CallBox(1)
    o.x + { o.x = 9; 1 }
  }))

  test("operand-order-object-argument")(assertOffloadValue(offload1 {
    val o                          = CallHolder(CallBox(1))
    def f(i: CallBox, z: Int): Int = i.x + z
    f(o.inner, { o.inner = CallBox(9); 0 })
  }))

  test("operand-order-object-argument-def-write")(assertOffloadValue(offload1 {
    var o                          = CallBox(1)
    def replace(): Int             = { o = CallBox(9); 0 }
    def f(i: CallBox, z: Int): Int = i.x + z
    f(o, replace())
  }))

  test("operand-order-object-argument-stays-shared")(assertOffloadValue(offload1 {
    var m                           = 4
    val o                           = CallHolder(CallBox(1))
    def next(): Int                 = { m += 1; m }
    def f(i: CallBox, k: Int): Unit = i.x = k
    f(o.inner, next())
    o.inner.x
  }))

  test("operand-order-assign-target")(assertOffloadValue(offload1 {
    var o = CallBox(1)
    o.x = { o = CallBox(9); 5 }
    o.x
  }))

  test("operand-order-generic-read")(assertOffloadValue(offload1 {
    def pick[A](a: A, b: A): A = {
      var v = a
      val t = (v, { v = b; 0 })
      t._1
    }
    pick(1, 9)
  }))

  // class-scope defs, part of this test class
  val x: Double                  = 42d
  def double(x: Double): Double  = x * 2.0
  def double2(y: Double): Double = x * y * 2.0
  def first(a: Int, b: Int): Int = a

  inline def doubleInline(x: Double): Double                     = x * 2.0
  inline def doubleInlineAll(inline x: Double): Double           = x * 2.0
  inline def timesInlineMix(inline x: Double, y: Double): Double = x * y

  testExpr("class-inline-all-const")(doubleInlineAll(1f))
  testExpr("class-inline-all")(doubleInlineAll(x))
  testExpr("class-inline-all-nest")(doubleInlineAll(doubleInlineAll(doubleInlineAll(x))))
  testExpr("class-inline-all-nest")(doubleInlineAll(doubleInlineAll(doubleInlineAll(1f))))

  testExpr("class-inline-const")(doubleInline(1f))
  testExpr("class-inline")(doubleInline(x))
  testExpr("class-inline-nest")(doubleInline(doubleInline(doubleInline(x))))
  testExpr("class-inline-nest")(doubleInline(doubleInline(doubleInline(1f))))

  testExpr("class-inlinemix")(timesInlineMix(x, 2f))
  testExpr("class-inlinemix-nest")(timesInlineMix(timesInlineMix(timesInlineMix(x, 2f), 3f), 4f))

  testExpr("class-const-1")(double(1.0))
  testExpr("class-const-2")(double2(1.0))
  testExpr("class")(double(x))

  testExpr("class-const-mix")(double(1f) * double(x))
  testExpr("class-nest")(double(double(double(x))))

  testExpr("class-named-first")(first(a = 1, b = 2))
  testExpr("class-named-first-partial")(first(a = 1, 2))
  testExpr("class-named-second")(first(b = 1, a = 2))
  testExpr("class-named-second-partial")(first(1, b = 2))

  test("object-launches-own-methods")(assertEquals(Own.launched(5), Own.add(5) + Own.addTwo(5) + Own.nested(5)))
  testExpr("object-method-reads-val")(Own.stepped(5))
  testExpr("object-method-reads-private-val")(Own.add(5))
  testExpr("object-method-reads-var")(Own.counted(5))
  test("object-method-writes-var") {
    val before = Own.counter
    offload0(using AssertTarget.Offload)(Own.count())
    assertEquals(Own.counter, before + 1)
  }
  testExpr("object-method-local-def")(Own.nested(5))
  testExpr("object-method-tail-recursion")(Own.sumTo(10, 0))
  testExpr("object-methods-same-local-def")(Own.nested(5) * 100 + Own.nestedAgain(5))
  testExpr("class-method-local-def-hides-member")(CallBox(7).shadowed(6))
  testExpr("object-method-mutual-local-defs")(Own.parity(7))
  testExpr("class-method-local-def")(CallBox(4).nested(6))
  testExpr("array-length-of-local-array") {
    val ys = Array.ofDim[Int](4)
    ys(3) = 7
    Own.last(ys) * 100 + Own.lastPlus(ys, 4) + ys.length
  }
  testExpr("array-length-in-local-def") {
    val ys                = Array.ofDim[Int](4)
    def last(i: Int): Int = ys(ys.length - i)
    ys(2) = 5
    ys(3) = 7
    last(1) * 10 + last(2)
  }

  test("an array length that depends on a branch is refused") {
    val errors = typeCheckErrors("""
      offload1(using AssertTarget.Offload) {
        val xs = Array.ofDim[Int](3)
        val ys = Array.ofDim[Int](2)
        (if (xs(0) == 1) xs else ys).length
      }
    """)
    assert(errors.exists(_.message.contains("is not known in")), errors.map(_.message).mkString("\n"))
  }

  // overloading
  def fn(a: Int): Int       = a + a
  def fn(a: Double): Double = a * a
  {
    val x = 2
    val y = 5.0
    testExpr("overload")(fn(x).toDouble + fn(y))
    testExpr("overload-const")(fn(x).toDouble + fn(y))
  }

  def scaled(a: Int): Int         = a + 1
  def scaled(a: Int, b: Int): Int = scaled(a) * b
  @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
  def scaled(a: Int, b: Int, c: Int): Int = if (c <= 0) scaled(a, b) else scaled(a, b, c - 1) + 1
  {
    val x = 4
    val y = 3
    testExpr("overload-by-arity")(scaled(x, y) + scaled(x))
    testExpr("overload-recursive")(scaled(x, y, 5))
  }

  // multiple args
  def a(a: Int)(b: Int): Int = a + b
  {
    val x = 1
    val y = 2
    testExpr("multiple-args")(a(x)(y))
    testExpr("multiple-args-const")(a(1)(2))
  }

}
