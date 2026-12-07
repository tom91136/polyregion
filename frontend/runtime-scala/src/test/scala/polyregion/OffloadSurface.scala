package polyregion

import polyregion.jvm.runtime.Context

object OffloadSurface {
  def compile(context: Context): Unit = {
    Part0.compile(context)
    Part1.compile(context)
  }

  private object Part0 {
    def compile(context: Context): Unit = InterfaceSurfaceCheck.erase {
      // for_each
      offload.for_each(0L, (_: Long) => ())

      // for_each: context
      offload.for_each(context, 0L, (_: Long) => ())

      // transform_reduce: T=Int
      offload.transform_reduce(0L, 0, (_: Long) => 0, (_: Int, _: Int) => 0)

      // transform_reduce: T=Int: context
      offload.transform_reduce(context, 0L, 0, (_: Long) => 0, (_: Int, _: Int) => 0)

      // transform_reduce: T=Long
      offload.transform_reduce(0L, 0L, (_: Long) => 0L, (_: Long, _: Long) => 0L)

      // transform_reduce: T=Long: context
      offload.transform_reduce(context, 0L, 0L, (_: Long) => 0L, (_: Long, _: Long) => 0L)

      // transform_reduce: T=Float
      offload.transform_reduce(0L, 0.0f, (_: Long) => 0.0f, (_: Float, _: Float) => 0.0f)

      // transform_reduce: T=Float: context
      offload.transform_reduce(context, 0L, 0.0f, (_: Long) => 0.0f, (_: Float, _: Float) => 0.0f)

      // transform_reduce: T=Double
      offload.transform_reduce(0L, 0.0, (_: Long) => 0.0, (_: Double, _: Double) => 0.0)

      // transform_reduce: T=Double: context
      offload.transform_reduce(context, 0L, 0.0, (_: Long) => 0.0, (_: Double, _: Double) => 0.0)

      // transform_reduce_unordered: T=Int
      offload.transform_reduce_unordered(0L, 0, (_: Long) => 0, (_: Int, _: Int) => 0)

      // transform_reduce_unordered: T=Int: context
      offload.transform_reduce_unordered(context, 0L, 0, (_: Long) => 0, (_: Int, _: Int) => 0)

      // transform_reduce_unordered: T=Long
      offload.transform_reduce_unordered(0L, 0L, (_: Long) => 0L, (_: Long, _: Long) => 0L)

      // transform_reduce_unordered: T=Long: context
      offload.transform_reduce_unordered(context, 0L, 0L, (_: Long) => 0L, (_: Long, _: Long) => 0L)

      // transform_reduce_unordered: T=Float
      offload.transform_reduce_unordered(0L, 0.0f, (_: Long) => 0.0f, (_: Float, _: Float) => 0.0f)

      // transform_reduce_unordered: T=Float: context
      offload.transform_reduce_unordered(context, 0L, 0.0f, (_: Long) => 0.0f, (_: Float, _: Float) => 0.0f)

      // transform_reduce_unordered: T=Double
      offload.transform_reduce_unordered(0L, 0.0, (_: Long) => 0.0, (_: Double, _: Double) => 0.0)

      // transform_reduce_unordered: T=Double: context
      offload.transform_reduce_unordered(context, 0L, 0.0, (_: Long) => 0.0, (_: Double, _: Double) => 0.0)

      // for_each: rank 2
      offload.for_each(0L, 0L, (_: Long, _: Long) => ())

      // for_each: rank 2
      offload.for_each(context, 0L, 0L, (_: Long, _: Long) => ())

      // for_each: rank 3
      offload.for_each(0L, 0L, 0L, (_: Long, _: Long, _: Long) => ())

      // for_each: rank 3
      offload.for_each(context, 0L, 0L, 0L, (_: Long, _: Long, _: Long) => ())

      // transform_reduce: rank 2
      offload.transform_reduce(0L, 0L, 0, (_: Long, _: Long) => 0, (_: Int, _: Int) => 0)

      // transform_reduce: rank 2
      offload.transform_reduce(context, 0L, 0L, 0, (_: Long, _: Long) => 0, (_: Int, _: Int) => 0)
    }
  }

  private object Part1 {
    def compile(context: Context): Unit = InterfaceSurfaceCheck.erase {
      // transform_reduce: rank 3
      offload.transform_reduce(0L, 0L, 0L, 0, (_: Long, _: Long, _: Long) => 0, (_: Int, _: Int) => 0)

      // transform_reduce: rank 3
      offload.transform_reduce(context, 0L, 0L, 0L, 0, (_: Long, _: Long, _: Long) => 0, (_: Int, _: Int) => 0)

      // transform_reduce_unordered: rank 2
      offload.transform_reduce_unordered(0L, 0L, 0, (_: Long, _: Long) => 0, (_: Int, _: Int) => 0)

      // transform_reduce_unordered: rank 2
      offload.transform_reduce_unordered(context, 0L, 0L, 0, (_: Long, _: Long) => 0, (_: Int, _: Int) => 0)

      // transform_reduce_unordered: rank 3
      offload.transform_reduce_unordered(0L, 0L, 0L, 0, (_: Long, _: Long, _: Long) => 0, (_: Int, _: Int) => 0)

      // transform_reduce_unordered: rank 3
      offload.transform_reduce_unordered(
        context,
        0L,
        0L,
        0L,
        0,
        (_: Long, _: Long, _: Long) => 0,
        (_: Int, _: Int) => 0
      )

      // task
      offload.task(() => ())

      // task
      offload.task(context, () => ())
    }
  }
}
