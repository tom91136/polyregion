package polyregion

import scala.reflect.ClassTag
import scala.collection.mutable

class ValueReturnSuite extends ValueReturnBase {

  assertOffloadEffect {
    class MyCls {
      var fieldA = 42
      var fieldB = 0.1
    }
    val a = MyCls()
    offload0 {
      a.fieldA += 1
      a.fieldB *= a.fieldA
    }
    assertEquals(a.fieldA, 43)
    assertEquals(a.fieldB, 4.3)
  }

  // FIXME relies on reference identity surviving capture (`b.fieldA = a` assumes b's view of
  // fieldA mutates when a does). The kernel-side capture is value-copied (inline struct
  // layout), so b.fieldA is a snapshot of a: `a.fieldA *= 10` and `b.fieldA.fieldA` see
  // independent storage. Test design needs reference-aware capture or to be rewritten as
  // value semantics.
  // assertOffloadEffect {
  //   class MyClsA {
  //     var fieldA = 10
  //   }
  //   val a = new MyClsA
  //   class MyClsB {
  //     var fieldA = a
  //     var fieldB = 42
  //   }
  //   val b = new MyClsB
  //   val c = new MyClsA
  //   offload0 {
  //     a.fieldA *= 10
  //     b.fieldB += b.fieldA.fieldA
  //     c.fieldA = 20
  //   }
  //   assertEquals(a.fieldA, 100)
  //   assertEquals(b.fieldA.fieldA, 100)
  //   assertEquals(b.fieldB, 142)
  //   assertEquals(c.fieldA, 20)
  // }

  assertOffloadEffect {

    class MyCls {
      var fieldA = 10
    }

    var a = MyCls()

    class MyBox {
      var value = a
    }

    var box = MyBox()

    val m = mutable.ListBuffer(1 , 2 , 3 )
    // val m = new polyregion.ValueReturnSuite#MyCls

    val u = (42,42.0)
    // val v = (41.0,41)

    val vv = (1, 2)

    // val xx = 2
    // offload0 {
    //    val box0 = box

    //   // m(0) =  box0.value.fieldA.toLong

    //    val b = new MyCls
    //    b.fieldA = 42
    //    val b1 = b
    //    // b.fieldA = 42 + m(0)
    //    box0.value.fieldA = 20
      
    //   // // val ua = xx
    //   // // val u0 = u
    //    val u1 = u

    //   // // val xxx = u._1
    //     val v = u1._1 + u1._1
    //   // // val i = vv._1
    //   // m(1) =  123
    //   // m(2) =  456
    //   //  m(1) =     vv._1._1
    //    m(1) = 7
    // }

    // assertEquals(m(0), 10L)
    // assertEquals(m(1), 123L)
    // assertEquals(m(2), 456L)
    // assertEquals(a.fieldA, 20)
    // assertEquals(box.value.fieldA, 20)
    // assertEquals(m.toList, List(42, 2, 3))
  }

  // assert values survives round trip

  testValueReturn[Char](0)
  testValueReturn[Char](255)
  testValueReturn[Char](1)
  testValueReturn[Char](0)
  testValueReturn[Char](42)

  testValueReturn[Byte](-128)
  testValueReturn[Byte](127)
  testValueReturn[Byte](1)
  testValueReturn[Byte](-1)
  testValueReturn[Byte](0)
  testValueReturn[Byte](42)

  testValueReturn[Short](-32768)
  testValueReturn[Short](32767)
  testValueReturn[Short](1)
  testValueReturn[Short](-1)
  testValueReturn[Short](0)
  testValueReturn[Short](42)

  testValueReturn(true)
  testValueReturn(false)

  testValueReturn[Unit](())

}
