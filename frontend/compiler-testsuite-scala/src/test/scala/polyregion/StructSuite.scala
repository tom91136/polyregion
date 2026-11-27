package polyregion

import polyregion.scalalang.*
import polyregion.scalalang.compiletime.*

import polyregion.StructSuiteElements.*

import scala.collection.mutable.ArrayBuffer
import scala.collection.mutable.ListBuffer
import scala.compiletime.*
import scala.compiletime.testing.typeCheckErrors
import scala.reflect.ClassTag

class StructSuite extends BaseSuite {

  // case class T3[A <: AnyVal](val a: A, b: A, c: A)

  case class Char3(a: Char, b: Char, c: Char)
  case class Byte3(a: Byte, b: Byte, c: Byte)
  case class Short3(a: Short, b: Short, c: Short)
  case class Int3(a: Int, b: Int, c: Int)
  case class Long3(a: Long, b: Long, c: Long)
  case class Long2(a: Long, b: Long)
  case class Float3(a: Float, b: Float, c: Float)
  case class Double3(a: Double, b: Double, c: Double)
  case class Boolean3(a: Boolean, b: Boolean, c: Boolean)
  case class Mixture(a: Char, b: Byte, c: Short, d: Int, e: Long, f: Float, g: Double, h: Boolean)

  case class Char3x3(a: Char3, b: Char3, c: Char3)
  case class Byte3x3(a: Byte3, b: Byte3, c: Byte3)
  case class Short3x3(a: Short3, b: Short3, c: Short3)
  case class Int3x3(a: Int3, b: Int3, c: Int3)
  case class Long3x3(a: Long3, b: Long3, c: Long3)
  case class Float3x3(a: Float3, b: Float3, c: Float3)
  case class Double3x3(a: Double3, b: Double3, c: Double3)
  case class Boolean3x3(a: Boolean3, b: Boolean3, c: Boolean3)
  case class MixtureMixture(
      m: Mixture,
      a: Char3,
      b: Byte3,
      c: Short3,
      d: Int3,
      e: Long3,
      f: Float3,
      g: Double3,
      h: Boolean3
  )

  private inline def testExpr[A](inline name: String)(inline r: => A) = if (Toggles.StructSuite) {
    test(name)(assertOffloadValue(offload1(r)))
  }

  // val xs = Buffer.range(0, 10)

  // assertOffload {
  //   val outside = 4
  //   xs.foreach2(i => i + 1 + outside)
  //   // val f =  { (i : Int) => i+1}
  //   // val x = 2
  //   // f(x)
  //   ()

  // }

  //       [_:Range]
  //         | [filter]                                                          ''.map((a, b) => a+b)
  // (0 to 10).withFilter(i => i > 5).map(x => (x, x+1)).flatMap(x => Array(x,x,x)).foreach((a, b) => a+b)
  // var _i = 0
  // while(_i < 10){
  //
  //   if( !( _i > 5 ) ) continue;  # (i => i > 5)(_i)         =:= if(!f(_i))
  //
  //   val _v' = (_i, _i+1)         # (x => (x, x+1))(_i)      =:= val _v' = f(_i)
  //
  //   val _jx = Array(_v',_v',_v') # (x => Array(x,x,x))(_v') =:= val _jx = f(_v')
  //   var _j = 0
  //   while(_j < 10) {
  //     val v2 = jx(_j)
  //     v2.*1 + v2.*2              # ((a,b) => a+b)(_v')      =:= f(_v')
  //   }
  //
  //

  //   _i+=1
  // }

  // assertOffload{
  //   var x = 1
  //   val arr = List[Int](1,2,3)

  //   // withFilter(f) === if(f(x)) continue;
  //   // flatMap(f)    === val x = _; while(true){ f(x) }
  //   // foreach(f)    === f(x)
  //   // map(f)        === val x' = f(x)

  //   arr.withFilter(c => c > 5).flatMap{c => arr.map{d => c+d}}
  //   for{
  //     a <- arr
  //     if a > 5
  //       n = a
  //       o = n
  //     b <- arr
  //   } yield  a+b
  //   1

  // }

  {
    // Top-level `Array[Float3]` captures aren't accepted at the parameter boundary and
    // `Buffer` holds primitives only. Use a
    // `scala.collection.mutable.ListBuffer` - it is reshaped into a MutableSeq as a
    // MutableSeq and marshals as a sized struct capture.
    val xs = scala.collection.mutable.ListBuffer.tabulate[Float3](10)(x =>
      Float3(
        x * math.Pi.toFloat * 1, //
        x * math.Pi.toFloat * 2, //
        x * math.Pi.toFloat * 3  //
      )
    )
    testExpr("buffer-param")(xs(1).a + xs(3).b + xs(5).c)
  }

  {
    val x = Float3(42.0, 1.0, 2.0)
    testExpr("arg-deref-member") {
      val y = x // ref elision
      y.c
    }
  }

  {
    val x = Float3(42.0, 1.0, 2.0)
    testExpr("arg-deref-member-mix") {
      val y = x // ref elision
      y.a + y.b + y.c
    }
  }

  testExpr("deref-member-mix") {
    val x = Float3(42.0, 1.0, 2.0)
    x.a + x.b + x.c
  }

  testExpr("deref-member") {
    val x = Float3(42.0, 1.0, 2.0)
    x.c
  }

  testExpr("deref-member-direct") {
    Float3(42.0, 1.0, 2.0).c
  }

  // ---

  {
    val x = Float3(42.0, 1.0, 2.0)
    testExpr("passthrough") {
      val y = x
      val z = y
      z
    }
  }

  testExpr("return")(Float3(42.0, 1.0, 2.0))

  {
    val a = 0.1f
    val b = 0.2f
    val c = 0.3f
    testExpr("ctor-arg-return")(Float3(a, b, c))
    val x = Float3(a, b, c)
    testExpr("ctor-arg-in") {
      val y = x
      y.a + y.b + y.c
    }
  }

  testExpr("ctor-return") {
    val a = 0.1f
    val b = 0.2f
    val c = 0.3f
    Float3(a, b, c)
  }

  {
    val nested = Int3x3(
      Int3(1, 2, 3),
      Int3(4, 5, 6),
      Int3(7, 8, 9)
    )
    testExpr("nested-buffer-param") {
      nested.a.a + nested.b.b + nested.c.c
    }
  }

  // FIXME `a.field += 1` test assumes JDK and Offload runs see the same starting `a.field`.
  // With class-field write-back enabled, the first run mutates the host's `a.field`, so the
  // second run starts from the post-mutation state; they return different values. The test
  // would only be valid if `a` were re-initialised between runs. Skipped until we have a
  // per-target capture-snapshot.
  // {
  //   class A {
  //     var field = 1
  //   }
  //   val a = A()
  //   testExpr("a") {
  //     a.field += 1
  //     a.field
  //   }
  //   println(a.field)
  // }

  private def elements(): ListBuffer[RC] = ListBuffer.tabulate[RC](2)(i => RC(i + 1))

  private def snapshot(bag: ListBuffer[RC], originals: List[RC]): (List[Int], List[Int], List[Int]) =
    (bag.map(_.x).toList, bag.toList.map(e => originals.indexWhere(_ eq e)), originals.map(_.x))

  private inline def testElements(inline name: String)(inline body: ListBuffer[RC] => Int) =
    if (Toggles.StructSuite) {
      test(name) {
        val actualBag         = elements()
        val actualOriginals   = actualBag.toList
        val actual            = offload1(using AssertTarget.Offload)(body(actualBag))
        val expectedBag       = elements()
        val expectedOriginals = expectedBag.toList
        val expected          = body(expectedBag)
        assertEquals(
          (actual, snapshot(actualBag, actualOriginals)),
          (expected, snapshot(expectedBag, expectedOriginals))
        )
      }
    }

  testElements("object-element-passed-to-def") { bag =>
    bump(bag(0))
    0
  }

  testElements("two-object-elements-passed-to-def") { bag =>
    bump(bag(0))
    bump(bag(1))
    0
  }

  testElements("object-element-helper-returns-value")(bag => bumpGet(bag(0)))

  {
    def boxes(): ListBuffer[RB] = ListBuffer.tabulate[RB](2)(i => RB(RC(i)))
    if (Toggles.StructSuite) test("nested-object-element-passed-to-def") {
      val actual = boxes()
      offload0(using AssertTarget.Offload) {
        bumpBox(actual(0))
        val inner = actual(1).c
        inner.x += 10
      }
      val expected = boxes()
      bumpBox(expected(0))
      val inner = expected(1).c
      inner.x += 10
      assertEquals(actual.map(_.c.x).toList, expected.map(_.c.x).toList)
    }
  }

  {
    val xs = scala.collection.mutable.ListBuffer.tabulate[Int](2)(_ => 0)
    testExpr("primitive-element-swap") {
      xs(0) = 1
      xs(1) = 2
      val t = xs(0)
      val u = xs(1)
      xs(0) = u
      xs(1) = t
      xs(0) * 10 + xs(1)
    }
  }

  testElements("object-element-swap") { bag =>
    val t = bag(0)
    val u = bag(1)
    bag(0) = u
    bag(1) = t
    bag(0).x * 10 + bag(1).x
  }

  testElements("object-element-index-drift") { bag =>
    var i = 0
    val t = bag(i)
    i = 1
    t.x = 7
    bag(0).x * 10 + bag(1).x
  }

  testElements("one-object-in-two-slots") { bag =>
    bag(1) = bag(0)
    bag(1).x = 7
    bag(0).x * 10 + bag(1).x
  }

  testElements("reassigned-slot-leaves-the-surviving-alias") { bag =>
    val a = bag(0)
    bag(0) = bag(1)
    a.x += 10
    bag(0).x += 1
    a.x * 100 + bag(0).x * 10 + bag(1).x
  }

  if (Toggles.StructSuite) test("one-object-captured-in-two-slots") {
    def shared(): ListBuffer[RC] = {
      val c = RC(1)
      ListBuffer(c, c, RC(5))
    }
    val actual = shared()
    val first  = actual(0)
    val actualSum = offload1(using AssertTarget.Offload) {
      actual(0).x += 1
      actual(1).x * 10 + actual(2).x
    }
    assertEquals(actualSum, 25)
    assert(actual(0) eq first)
    assert(actual(1) eq first)
    assertEquals(actual.map(_.x).toList, List(2, 2, 5))
  }

  if (Toggles.StructSuite) test("immutable-elements-stay-packed") {
    def values(): ListBuffer[RV] = ListBuffer.tabulate[RV](2)(i => RV(i + 1))
    val actual                   = values()
    val actualSum = offload1(using AssertTarget.Offload) {
      val a = actual(0)
      actual(0) = actual(1)
      a.x * 10 + actual(0).x
    }
    assertEquals(actualSum, 12)
    assertEquals(actual.map(_.x).toList, List(2, 2))
  }

  {
    val bag = ListBuffer.tabulate[RC](2)(i => RC(i + 1))
    testExpr("element-read-then-fresh-value") {
      val t = bag(0).x
      val f = fresh(3)
      h(f)
    }
  }

  {
    val bag = ListBuffer.tabulate[RC](2)(i => RC(i + 1))
    testExpr("non-mutating-object-element-receiver") {
      bag(0).scaled(3) + bag(1).scaled(5)
    }
  }

  testElements("object-element-mutating-receiver") { bag =>
    bag(0).bumpSelf()
    0
  }

  testElements("object-element-local-mutating-receiver") { bag =>
    val t = bag(0)
    t.bumpSelf()
    0
  }

  testElements("object-element-if-result-argument") { bag =>
    val x = if (bag(0).x > 0) bag(0) else bag(1)
    bump(x)
    0
  }

  testElements("object-element-if-result-field-write") { bag =>
    val x = if (bag(0).x > 0) bag(0) else bag(1)
    x.x = 7
    0
  }

  testElements("object-element-constructor-argument") { bag =>
    val h = new Holder(bag(0))
    h.c.x += 1
    h.c.x
  }

  testElements("object-element-callable-argument") { bag =>
    val f: RC => Int = c => c.x
    f(bag(0))
  }

  testElements("recursive-element-write") { bag =>
    swapWrite(bag(0), RC(9), 1)
    0
  }

  testElements("recursive-element-read")(bag => swapRead(bag(0), RC(9), 1))

  testElements("curried-element-write") { bag =>
    curryCaller(bag(0), RC(9))
    0
  }

  testElements("curried-element-read")(bag => curryReadCaller(bag(0), RC(9)))

  {
    val bs = ListBuffer.tabulate[Bump](2)(_ => BumpSq())
    testElements("override-element-write") { bag =>
      bs(0).bump(bag(0))
      0
    }
  }

  {
    val rs = ListBuffer.tabulate[Read](2)(_ => ReadSq())
    testElements("override-element-read")(bag => rs(0).read(bag(0)))
  }

  testElements("returned-alias-element-write") { bag =>
    val c = id(bag(0))
    c.x = 4
    0
  }

  testElements("returned-alias-element-read")(bag => id(bag(0)).x)

  test("vararg-element-call-is-refused") {
    val errors = typeCheckErrors("""
      import polyregion.scalalang.*
      import polyregion.scalalang.blocking.Host
      import polyregion.StructSuiteElements.*
      compiletime.offload0(Host.context, _ => ()) {
        val bag = scala.collection.mutable.ListBuffer.tabulate[RC](2)(i => RC(i + 1))
        varWrite(bag(0), bag(1))
        ()
      }
    """).map(_.message)
    assert(errors.exists(_.contains("SeqLiteral")), errors.toString)
  }

  test("storing-a-new-object-into-an-element-slot-is-refused") {
    val errors = typeCheckErrors("""
      import polyregion.scalalang.*
      import polyregion.scalalang.blocking.Host
      import polyregion.StructSuiteElements.*
      val bag = scala.collection.mutable.ListBuffer.tabulate[RC](2)(i => RC(i + 1))
      compiletime.offload0(Host.context, _ => ()) {
        bag(0) = RC(5)
      }
    """).map(_.message)
    assert(errors.exists(_.contains("unsupported store into a mutable-element collection")), errors.toString)
  }

  testElements("local-var-element-write") { bag =>
    bumpVar(bag(0), RC(9))
    0
  }

  testElements("local-var-element-read")(bag => readVar(bag(0), RC(9)))

  // Vec3/Vec33 helpers aren't defined; skip the speculative nested-return drafts.

  case class NestedResult(inner: Float3, tag: Int)

  testExpr("nested-result-holder")(NestedResult(Float3(1, 2, 3), 7))

  testExpr("fresh-mutable-return")(RC(37))

  testExpr("fresh-mutable-return-from-local") {
    val c = RC(37)
    c
  }

  test("returning-a-fresh-object-through-a-shared-reference-is-refused") {
    val errors = typeCheckErrors("""
      import polyregion.scalalang.*
      import polyregion.scalalang.blocking.Host
      import polyregion.StructSuiteElements.*
      val out = scala.collection.mutable.ListBuffer.tabulate[RC](1)(_ => RC(0))
      compiletime.offload0(Host.context, _ => ()) {
        out(0) = id(RC(3))
      }
    """).map(_.message)
    assert(
      errors.exists(_.contains("unsupported return of a new object where a shared object may be returned")),
      errors.toString
    )
  }

}

object StructSuiteElements {
  case class RC(var x: Int) {
    def bumpSelf(): Unit    = x += 1
    def scaled(k: Int): Int = x * k
  }
  case class RB(var c: RC)
  case class Holder(c: RC)
  case class RV(x: Int)

  def bump(c: RC): Unit = c.x += 1
  def bumpGet(c: RC): Int = {
    c.x += 1
    c.x
  }
  def bumpBox(b: RB): Unit = b.c.x += 1
  def fresh(n: Int): RC    = RC(n)
  def h(c: RC): Int        = c.x

  def swapWrite(a: RC, b: RC, n: Int): Unit =
    if (n == 0) b.x = 2 else swapWrite(b, a, n - 1)
  def swapRead(a: RC, b: RC, n: Int): Int =
    if (n == 0) b.x else swapRead(b, a, n - 1)
  def curryWrite(p: RC)(q: RC): Unit         = q.x = 1
  def curryCaller(e: RC, other: RC): Unit    = curryWrite(other)(e)
  def curryRead(p: RC)(q: RC): Int           = q.x
  def curryReadCaller(e: RC, other: RC): Int = curryRead(other)(e)

  trait Bump {
    def bump(k: RC): Unit
  }
  case class BumpSq() extends Bump {
    def bump(k: RC): Unit = k.x += 1
  }
  trait Read {
    def read(k: RC): Int
  }
  case class ReadSq() extends Read {
    def read(k: RC): Int = k.x
  }

  def id(c: RC): RC = c
  def varWrite(es: RC*): Unit = {
    es(0).x = 1
    es(1).x = 2
  }
  def bumpVar(e: RC, other: RC): Unit = {
    var c: RC = other
    c = e
    c.x = 1
  }
  def readVar(e: RC, other: RC): Int = {
    var c: RC = other
    c = e
    c.x
  }
}
