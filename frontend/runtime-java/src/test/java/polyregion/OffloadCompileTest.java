package polyregion;

public final class OffloadCompileTest {

  private static final class Value {}

  private static final int n = 4;
  private static final int[] ints = new int[n];
  private static final long[] longs = new long[n];
  private static final float[] floats = new float[n];
  private static final double[] doubles = new double[n];
  private static final Value[] values = new Value[n];
  private static final polyregion.jvm.runtime.Context context = null;

  public static void compile() {
    Part0.compile();
    Part1.compile();
    Part2.compile();
    Part3.compile();
  }

  private static final class Part0 {
    public static void compile() {
      // for_each
      Offload.for_each(0L, (arg0) -> { });

      // for_each: context
      Offload.for_each(context, 0L, (arg0) -> { });

      // transform_reduce: T=int
      Offload.transform_reduce(0L, 0, (arg0) -> 0, (arg0, arg1) -> 0);

      // transform_reduce: T=int: context
      Offload.transform_reduce(context, 0L, 0, (arg0) -> 0, (arg0, arg1) -> 0);

      // transform_reduce: T=long
      Offload.transform_reduce(0L, 0L, (arg0) -> 0L, (arg0, arg1) -> 0L);

      // transform_reduce: T=long: context
      Offload.transform_reduce(context, 0L, 0L, (arg0) -> 0L, (arg0, arg1) -> 0L);

      // transform_reduce: T=float
      Offload.transform_reduce(0L, 0.0f, (arg0) -> 0.0f, (arg0, arg1) -> 0.0f);

      // transform_reduce: T=float: context
      Offload.transform_reduce(context, 0L, 0.0f, (arg0) -> 0.0f, (arg0, arg1) -> 0.0f);

      // transform_reduce: T=double
      Offload.transform_reduce(0L, 0.0, (arg0) -> 0.0, (arg0, arg1) -> 0.0);

      // transform_reduce: T=double: context
      Offload.transform_reduce(context, 0L, 0.0, (arg0) -> 0.0, (arg0, arg1) -> 0.0);

      // transform_reduce_unordered: T=int
      Offload.transform_reduce_unordered(0L, 0, (arg0) -> 0, (arg0, arg1) -> 0);

      // transform_reduce_unordered: T=int: context
      Offload.transform_reduce_unordered(context, 0L, 0, (arg0) -> 0, (arg0, arg1) -> 0);

      // transform_reduce_unordered: T=long
      Offload.transform_reduce_unordered(0L, 0L, (arg0) -> 0L, (arg0, arg1) -> 0L);

      // transform_reduce_unordered: T=long: context
      Offload.transform_reduce_unordered(context, 0L, 0L, (arg0) -> 0L, (arg0, arg1) -> 0L);

      // transform_reduce_unordered: T=float
      Offload.transform_reduce_unordered(0L, 0.0f, (arg0) -> 0.0f, (arg0, arg1) -> 0.0f);

      // transform_reduce_unordered: T=float: context
      Offload.transform_reduce_unordered(context, 0L, 0.0f, (arg0) -> 0.0f, (arg0, arg1) -> 0.0f);
    }
  }

  private static final class Part1 {
    public static void compile() {
      // transform_reduce_unordered: T=double
      Offload.transform_reduce_unordered(0L, 0.0, (arg0) -> 0.0, (arg0, arg1) -> 0.0);

      // transform_reduce_unordered: T=double: context
      Offload.transform_reduce_unordered(context, 0L, 0.0, (arg0) -> 0.0, (arg0, arg1) -> 0.0);

      // for_each: rank 2
      Offload.for_each(0L, 0L, (arg0, arg1) -> { });

      // for_each: rank 3
      Offload.for_each(0L, 0L, 0L, (arg0, arg1, arg2) -> { });

      // for_each: context: rank 2
      Offload.for_each(context, 0L, 0L, (arg0, arg1) -> { });

      // for_each: context: rank 3
      Offload.for_each(context, 0L, 0L, 0L, (arg0, arg1, arg2) -> { });

      // transform_reduce: T=int: rank 2
      Offload.transform_reduce(0L, 0L, 0, (arg0, arg1) -> 0, (arg0, arg1) -> 0);

      // transform_reduce: T=int: rank 3
      Offload.transform_reduce(0L, 0L, 0L, 0, (arg0, arg1, arg2) -> 0, (arg0, arg1) -> 0);

      // transform_reduce: T=int: context: rank 2
      Offload.transform_reduce(context, 0L, 0L, 0, (arg0, arg1) -> 0, (arg0, arg1) -> 0);

      // transform_reduce: T=int: context: rank 3
      Offload.transform_reduce(context, 0L, 0L, 0L, 0, (arg0, arg1, arg2) -> 0, (arg0, arg1) -> 0);

      // transform_reduce: T=long: rank 2
      Offload.transform_reduce(0L, 0L, 0L, (arg0, arg1) -> 0L, (arg0, arg1) -> 0L);

      // transform_reduce: T=long: rank 3
      Offload.transform_reduce(0L, 0L, 0L, 0L, (arg0, arg1, arg2) -> 0L, (arg0, arg1) -> 0L);

      // transform_reduce: T=long: context: rank 2
      Offload.transform_reduce(context, 0L, 0L, 0L, (arg0, arg1) -> 0L, (arg0, arg1) -> 0L);

      // transform_reduce: T=long: context: rank 3
      Offload.transform_reduce(context, 0L, 0L, 0L, 0L, (arg0, arg1, arg2) -> 0L, (arg0, arg1) -> 0L);

      // transform_reduce: T=float: rank 2
      Offload.transform_reduce(0L, 0L, 0.0f, (arg0, arg1) -> 0.0f, (arg0, arg1) -> 0.0f);

      // transform_reduce: T=float: rank 3
      Offload.transform_reduce(0L, 0L, 0L, 0.0f, (arg0, arg1, arg2) -> 0.0f, (arg0, arg1) -> 0.0f);
    }
  }

  private static final class Part2 {
    public static void compile() {
      // transform_reduce: T=float: context: rank 2
      Offload.transform_reduce(context, 0L, 0L, 0.0f, (arg0, arg1) -> 0.0f, (arg0, arg1) -> 0.0f);

      // transform_reduce: T=float: context: rank 3
      Offload.transform_reduce(
          context,
          0L,
          0L,
          0L,
          0.0f,
          (arg0, arg1, arg2) -> 0.0f,
          (arg0, arg1) -> 0.0f);

      // transform_reduce: T=double: rank 2
      Offload.transform_reduce(0L, 0L, 0.0, (arg0, arg1) -> 0.0, (arg0, arg1) -> 0.0);

      // transform_reduce: T=double: rank 3
      Offload.transform_reduce(0L, 0L, 0L, 0.0, (arg0, arg1, arg2) -> 0.0, (arg0, arg1) -> 0.0);

      // transform_reduce: T=double: context: rank 2
      Offload.transform_reduce(context, 0L, 0L, 0.0, (arg0, arg1) -> 0.0, (arg0, arg1) -> 0.0);

      // transform_reduce: T=double: context: rank 3
      Offload.transform_reduce(
          context,
          0L,
          0L,
          0L,
          0.0,
          (arg0, arg1, arg2) -> 0.0,
          (arg0, arg1) -> 0.0);

      // transform_reduce_unordered: T=int: rank 2
      Offload.transform_reduce_unordered(0L, 0L, 0, (arg0, arg1) -> 0, (arg0, arg1) -> 0);

      // transform_reduce_unordered: T=int: rank 3
      Offload.transform_reduce_unordered(0L, 0L, 0L, 0, (arg0, arg1, arg2) -> 0, (arg0, arg1) -> 0);

      // transform_reduce_unordered: T=int: context: rank 2
      Offload.transform_reduce_unordered(context, 0L, 0L, 0, (arg0, arg1) -> 0, (arg0, arg1) -> 0);

      // transform_reduce_unordered: T=int: context: rank 3
      Offload.transform_reduce_unordered(
          context,
          0L,
          0L,
          0L,
          0,
          (arg0, arg1, arg2) -> 0,
          (arg0, arg1) -> 0);

      // transform_reduce_unordered: T=long: rank 2
      Offload.transform_reduce_unordered(0L, 0L, 0L, (arg0, arg1) -> 0L, (arg0, arg1) -> 0L);

      // transform_reduce_unordered: T=long: rank 3
      Offload.transform_reduce_unordered(
          0L,
          0L,
          0L,
          0L,
          (arg0, arg1, arg2) -> 0L,
          (arg0, arg1) -> 0L);

      // transform_reduce_unordered: T=long: context: rank 2
      Offload.transform_reduce_unordered(context, 0L, 0L, 0L, (arg0, arg1) -> 0L, (arg0, arg1) -> 0L);

      // transform_reduce_unordered: T=long: context: rank 3
      Offload.transform_reduce_unordered(
          context,
          0L,
          0L,
          0L,
          0L,
          (arg0, arg1, arg2) -> 0L,
          (arg0, arg1) -> 0L);

      // transform_reduce_unordered: T=float: rank 2
      Offload.transform_reduce_unordered(0L, 0L, 0.0f, (arg0, arg1) -> 0.0f, (arg0, arg1) -> 0.0f);

      // transform_reduce_unordered: T=float: rank 3
      Offload.transform_reduce_unordered(
          0L,
          0L,
          0L,
          0.0f,
          (arg0, arg1, arg2) -> 0.0f,
          (arg0, arg1) -> 0.0f);
    }
  }

  private static final class Part3 {
    public static void compile() {
      // transform_reduce_unordered: T=float: context: rank 2
      Offload.transform_reduce_unordered(
          context,
          0L,
          0L,
          0.0f,
          (arg0, arg1) -> 0.0f,
          (arg0, arg1) -> 0.0f);

      // transform_reduce_unordered: T=float: context: rank 3
      Offload.transform_reduce_unordered(
          context,
          0L,
          0L,
          0L,
          0.0f,
          (arg0, arg1, arg2) -> 0.0f,
          (arg0, arg1) -> 0.0f);

      // transform_reduce_unordered: T=double: rank 2
      Offload.transform_reduce_unordered(0L, 0L, 0.0, (arg0, arg1) -> 0.0, (arg0, arg1) -> 0.0);

      // transform_reduce_unordered: T=double: rank 3
      Offload.transform_reduce_unordered(
          0L,
          0L,
          0L,
          0.0,
          (arg0, arg1, arg2) -> 0.0,
          (arg0, arg1) -> 0.0);

      // transform_reduce_unordered: T=double: context: rank 2
      Offload.transform_reduce_unordered(
          context,
          0L,
          0L,
          0.0,
          (arg0, arg1) -> 0.0,
          (arg0, arg1) -> 0.0);

      // transform_reduce_unordered: T=double: context: rank 3
      Offload.transform_reduce_unordered(
          context,
          0L,
          0L,
          0L,
          0.0,
          (arg0, arg1, arg2) -> 0.0,
          (arg0, arg1) -> 0.0);

      // task
      Offload.task(() -> { });

      // task: context
      Offload.task(context, () -> { });
    }
  }
}
