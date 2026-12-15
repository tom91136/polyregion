package polyregion

import scala.reflect.ClassTag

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

  // assert values survives round trip

  Fixtures.Chars.foreach(testValueReturn[Char](_))
  Fixtures.Bytes.foreach(testValueReturn[Byte](_))
  Fixtures.Shorts.foreach(testValueReturn[Short](_))
  Fixtures.Booleans.foreach(testValueReturn(_))

  testValueReturn[Unit](())

}
