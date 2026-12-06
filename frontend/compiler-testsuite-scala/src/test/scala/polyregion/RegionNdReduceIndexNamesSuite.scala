package polyregion

import polyregion.jvm.runtime as rt

class RegionNdReduceIndexNamesSuite extends munit.FunSuite {

  private def context: rt.Context = rt.Context.current()

  test("transform_reduce folds a rank 2 range with i and j") {
    val total =
      offload.transform_reduce(3L, 4L, 0L, (i: Long, j: Long) => i * 4 + j, (l: Long, r: Long) => l + r)
    assertEquals(total, 66L)
  }

  test("transform_reduce folds a rank 3 range with i, j, and k") {
    val total = offload.transform_reduce(
      2L,
      3L,
      4L,
      0.0,
      (i: Long, j: Long, k: Long) => (i + j + k).toDouble,
      (l: Double, r: Double) => l + r
    )
    assertEquals(total, 72.0)
  }

  test("transform_reduce folds a rank 2 range on a context with i and j") {
    val total =
      offload.transform_reduce(context, 2L, 3L, 0L, (i: Long, j: Long) => i * 3 + j, (l: Long, r: Long) => l + r)
    assertEquals(total, 15L)
  }

  test("transform_reduce folds a rank 3 range on a context with i, j, and k") {
    val total = offload.transform_reduce(
      context,
      2L,
      3L,
      4L,
      0.0,
      (i: Long, j: Long, k: Long) => (i + j + k).toDouble,
      (l: Double, r: Double) => l + r
    )
    assertEquals(total, 72.0)
  }

  test("transform_reduce_unordered folds a rank 2 range with i and j") {
    val total =
      offload.transform_reduce_unordered(3L, 4L, 0, (i: Long, j: Long) => (i + j).toInt, (l: Int, r: Int) => l + r)
    assertEquals(total, 30)
  }

  test("transform_reduce_unordered folds a rank 3 range with i, j, and k") {
    val total = offload.transform_reduce_unordered(
      2L,
      3L,
      4L,
      0,
      (i: Long, j: Long, k: Long) => (i + j + k).toInt,
      (l: Int, r: Int) => l + r
    )
    assertEquals(total, 72)
  }

  test("transform_reduce_unordered folds a rank 2 range on a context with i and j") {
    val total = offload.transform_reduce_unordered(
      context,
      2L,
      3L,
      0,
      (i: Long, j: Long) => (i * 3 + j).toInt,
      (l: Int, r: Int) => l + r
    )
    assertEquals(total, 15)
  }

  test("transform_reduce_unordered folds a rank 3 range on a context with i, j, and k") {
    val total = offload.transform_reduce_unordered(
      context,
      2L,
      3L,
      4L,
      0,
      (i: Long, j: Long, k: Long) => (i + j + k).toInt,
      (l: Int, r: Int) => l + r
    )
    assertEquals(total, 72)
  }
}
