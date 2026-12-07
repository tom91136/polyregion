package polyregion

import polyregion.scalalang.*

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
class CudaAliasCell(var v: Int)
@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
class CudaCapturedAliasCell(var v: Int)
@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
case class CudaResult(x: Int, y: Int)

class CudaAliasSuite extends CudaIntrinsicBase {

  test("kernel-local aliases of one object") {
    assume(hasCuda)
    assertEquals(
      onCuda {
        val c = CudaAliasCell(1)
        val a = c
        val b = c
        a.v += 5
        b.v
      },
      6
    )
  }

  test("kernel-local aliases of a captured object") {
    assume(hasCuda)
    val c = CudaAliasCell(1)
    assertEquals(
      onCuda {
        val a = c
        val b = c
        a.v += 5
        b.v
      },
      6
    )
  }

  test("two captured references alias one object") {
    assume(hasCuda)
    val c = CudaCapturedAliasCell(1)
    val a = c
    val b = c
    val expected = {
      a.v += 5
      b.v
    }
    val c2 = CudaCapturedAliasCell(1)
    val a2 = c2
    val b2 = c2
    assertEquals(
      onCuda {
        a2.v += 5
        b2.v
      },
      expected
    )
  }

  test("struct result holder") {
    assume(hasCuda)
    val expected = CudaResult(7, 9)
    assertEquals(
      onCuda {
        val a = 7
        val b = 9
        CudaResult(a, b)
      },
      expected
    )
  }
}
