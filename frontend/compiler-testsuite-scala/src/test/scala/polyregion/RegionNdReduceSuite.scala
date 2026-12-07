package polyregion

import polyregion.jvm.runtime as rt

class RegionNdReduceSuite extends munit.FunSuite {

  private def context: rt.Context = rt.Context.current()

  test("transform_reduce folds a rank 2 range") {
    val total =
      offload.transform_reduce(3L, 4L, 0L, (row: Long, col: Long) => row * 4 + col, (l: Long, r: Long) => l + r)
    assertEquals(total, 66L)
  }

  test("transform_reduce folds a rank 3 range") {
    val total = offload.transform_reduce(
      2L,
      3L,
      4L,
      0.0,
      (plane: Long, row: Long, col: Long) => (plane + row + col).toDouble,
      (l: Double, r: Double) => l + r
    )
    assertEquals(total, 72.0)
  }

  test("transform_reduce folds a rank 2 range on a context") {
    val total =
      offload.transform_reduce(
        context,
        2L,
        3L,
        0L,
        (row: Long, col: Long) => row * 3 + col,
        (l: Long, r: Long) => l + r
      )
    assertEquals(total, 15L)
  }

  test("transform_reduce folds a rank 3 range on a context") {
    val total = offload.transform_reduce(
      context,
      2L,
      3L,
      4L,
      0.0,
      (plane: Long, row: Long, col: Long) => (plane + row + col).toDouble,
      (l: Double, r: Double) => l + r
    )
    assertEquals(total, 72.0)
  }

  test("transform_reduce_unordered folds a rank 2 range") {
    val total =
      offload.transform_reduce_unordered(
        3L,
        4L,
        0,
        (row: Long, col: Long) => (row + col).toInt,
        (l: Int, r: Int) => l + r
      )
    assertEquals(total, 30)
  }

  test("transform_reduce_unordered folds a rank 3 range") {
    val total = offload.transform_reduce_unordered(
      2L,
      3L,
      4L,
      0,
      (plane: Long, row: Long, col: Long) => (plane + row + col).toInt,
      (l: Int, r: Int) => l + r
    )
    assertEquals(total, 72)
  }

  test("transform_reduce_unordered folds a rank 2 range on a context") {
    val total = offload.transform_reduce_unordered(
      context,
      2L,
      3L,
      0,
      (row: Long, col: Long) => (row * 3 + col).toInt,
      (l: Int, r: Int) => l + r
    )
    assertEquals(total, 15)
  }

  test("transform_reduce_unordered folds a rank 3 range on a context") {
    val total = offload.transform_reduce_unordered(
      context,
      2L,
      3L,
      4L,
      0,
      (plane: Long, row: Long, col: Long) => (plane + row + col).toInt,
      (l: Int, r: Int) => l + r
    )
    assertEquals(total, 72)
  }
}
