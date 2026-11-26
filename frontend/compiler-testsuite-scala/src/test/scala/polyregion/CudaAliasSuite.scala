package polyregion

import polyregion.scalalang.*

class CudaAliasCell(var v: Int)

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
}
