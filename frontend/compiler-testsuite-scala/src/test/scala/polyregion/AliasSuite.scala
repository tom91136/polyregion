package polyregion

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
class AliasCell(var v: Int)
@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
class CapturedAliasCell(var v: Int)

class AliasSuite extends BaseSuite {

  test("kernel-local aliases of one object") {
    assertEquals(
      offload1(using AssertTarget.Offload) {
        val c = AliasCell(1)
        val a = c
        val b = c
        a.v += 5
        b.v
      },
      6
    )
  }

  test("kernel-local aliases of a captured object") {
    val c = AliasCell(1)
    assertEquals(
      offload1(using AssertTarget.Offload) {
        val a = c
        val b = c
        a.v += 5
        b.v
      },
      6
    )
  }

  test("two captured references alias one object") {
    val c = CapturedAliasCell(1)
    val a = c
    val b = c
    val got = offload1(using AssertTarget.Offload) {
      a.v += 5
      b.v
    }
    assertEquals(got, 6)
    assertEquals(c.v, 6)
  }
}
