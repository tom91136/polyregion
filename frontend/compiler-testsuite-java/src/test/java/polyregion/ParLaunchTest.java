package polyregion;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static polyregion.TestSupport.launchesDuring;
import static polyregion.TestSupport.randomDoubles;
import static polyregion.TestSupport.randomInts;
import static polyregion.TestSupport.randomLongs;
import static polyregion.TestSupport.ulpBound;

import java.util.Arrays;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import java.util.OptionalLong;
import java.util.stream.IntStream;
import java.util.stream.LongStream;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TestRule;
import polyregion.javalang.Par;
import polyregion.jvm.runtime.Context;

public class ParLaunchTest {

  private static final int N = 5000;

  @Rule public final TestRule kernels = LaunchRule.requireLaunch();

  @Test
  public void sumsAMappedRange() {
    int k = 7;
    assertEquals(
        IntStream.range(0, N).map(i -> i * 3 + k).sum(), Par.range(0, N).map(i -> i * 3 + k).sum());
    assertEquals(IntStream.rangeClosed(1, N).sum(), Par.rangeClosed(1, N).sum());
    assertEquals(LongStream.rangeClosed(1, N).sum(), Par.rangeClosed(1L, N).sum());
  }

  @Test
  public void sumsAnArrayThroughMapAndFilter() {
    int[] xs = randomInts(1, N);
    int bias = 5;
    assertEquals(
        Arrays.stream(xs).map(x -> x * 2 + bias).filter(x -> x % 3 == 0).sum(),
        Par.ints(xs).map(x -> x * 2 + bias).filter(x -> x % 3 == 0).sum());
    long[] ls = randomLongs(2, N);
    assertEquals(Arrays.stream(ls).map(x -> x * x).sum(), Par.longs(ls).map(x -> x * x).sum());
    double[] ds = randomDoubles(3, N);
    double[] halved = Arrays.stream(ds).map(x -> x * 0.5).toArray();
    assertEquals(
        Arrays.stream(halved).sum(), Par.doubles(ds).map(x -> x * 0.5).sum(), ulpBound(halved));
  }

  @Test
  public void convertsBetweenElementTypes() {
    int[] xs = randomInts(4, N);
    assertEquals(
        Arrays.stream(xs).mapToLong(x -> (long) x * 1000000L).sum(),
        Par.ints(xs).mapToLong(x -> (long) x * 1000000L).sum());
    double[] halves = Arrays.stream(xs).mapToDouble(x -> x / 2.0).toArray();
    assertEquals(
        Arrays.stream(halves).sum(),
        Par.ints(xs).mapToDouble(x -> x / 2.0).sum(),
        ulpBound(halves));
    assertEquals(
        LongStream.range(0, N).mapToInt(i -> (int) (i % 17)).sum(),
        Par.range(0L, N).mapToInt(i -> (int) (i % 17)).sum());
  }

  @Test
  public void countsAndExtremes() {
    int[] xs = randomInts(5, N);
    assertEquals(N, Par.ints(xs).count());
    assertEquals(
        Arrays.stream(xs).filter(x -> x > 100).count(), Par.ints(xs).filter(x -> x > 100).count());
    assertEquals(Arrays.stream(xs).min(), Par.ints(xs).min());
    assertEquals(Arrays.stream(xs).max(), Par.ints(xs).max());
    assertEquals(OptionalInt.empty(), Par.ints(xs).filter(x -> x > 5000).max());
    assertEquals(OptionalLong.empty(), Par.range(5L, 5L).min());
    assertEquals(OptionalDouble.empty(), Par.doubles(new double[0]).max());
    assertEquals(Arrays.stream(xs).average(), Par.ints(xs).average());
    assertEquals(OptionalDouble.empty(), Par.ints(xs).filter(x -> x > 5000).average());
  }

  @Test
  public void matchesPredicates() {
    int[] xs = randomInts(6, N);
    assertEquals(Arrays.stream(xs).anyMatch(x -> x == 17), Par.ints(xs).anyMatch(x -> x == 17));
    assertEquals(Arrays.stream(xs).allMatch(x -> x > -2000), Par.ints(xs).allMatch(x -> x > -2000));
    assertEquals(Arrays.stream(xs).noneMatch(x -> x > 0), Par.ints(xs).noneMatch(x -> x > 0));
  }

  @Test
  public void reduces() {
    int[] xs = randomInts(7, N);
    assertEquals(
        Arrays.stream(xs).reduce(Integer.MIN_VALUE, Math::max),
        Par.ints(xs).reduce(Integer.MIN_VALUE, Math::max));
    assertEquals(Arrays.stream(xs).reduce(Integer::sum), Par.ints(xs).reduce(Integer::sum));
    assertEquals(OptionalInt.empty(), Par.ints(xs).filter(x -> x > 5000).reduce(Integer::sum));
  }

  @Test
  public void collectsToAnArray() {
    int[] xs = randomInts(8, N);
    int k = 3;
    assertArrayEquals(
        Arrays.stream(xs).map(x -> x * k).toArray(), Par.ints(xs).map(x -> x * k).toArray());
    assertArrayEquals(
        Arrays.stream(xs).filter(x -> x > 0).map(x -> x + 1).toArray(),
        Par.ints(xs).filter(x -> x > 0).map(x -> x + 1).toArray());
    assertArrayEquals(
        IntStream.range(0, N).map(i -> i * i).toArray(), Par.range(0, N).map(i -> i * i).toArray());
    assertArrayEquals(
        IntStream.range(0, N).filter(i -> i % 3 == 1).toArray(),
        Par.range(0, N).filter(i -> i % 3 == 1).toArray());
    assertArrayEquals(Arrays.stream(xs).sorted().toArray(), Par.ints(xs).sorted().toArray());
    assertArrayEquals(new int[0], Par.ints(xs).filter(x -> x > 5000).toArray());
  }

  @Test
  public void runsForEach() {
    int[] in = randomInts(9, N);
    int[] out = new int[N];
    int add = 11;
    Par.range(0, N).forEach(i -> out[i] = in[i] + add);
    int[] expected = new int[N];
    IntStream.range(0, N).forEach(i -> expected[i] = in[i] + add);
    assertArrayEquals(expected, out);
  }

  @Test
  public void setsPrefixesAndSorts() {
    int[] a = new int[N];
    int[] b = new int[N];
    int k = 9;
    Par.setAll(a, i -> i * k);
    Arrays.setAll(b, i -> i * k);
    assertArrayEquals(b, a);
    int[] p = randomInts(10, N);
    int[] q = p.clone();
    Par.prefix(p, (x, y) -> x + y);
    for (int i = 1; i < q.length; i++) q[i] += q[i - 1];
    assertArrayEquals(q, p);
    double[] d = randomDoubles(11, N);
    double[] e = d.clone();
    Par.sort(d);
    Arrays.sort(e);
    assertArrayEquals(e, d, 0.0);
    float[] f = {Float.NaN, 2f, -0f, 0f, 1f};
    float[] g = f.clone();
    Par.sort(f);
    Arrays.sort(g);
    assertEquals(Arrays.toString(g), Arrays.toString(f));
  }

  @Test
  public void selectsAnExplicitContext() {
    Context context = Context.current();
    int[] xs = randomInts(12, N);
    assertEquals(
        Arrays.stream(xs).map(x -> x + 1).sum(), Par.ints(xs).on(context).map(x -> x + 1).sum());
    int[] a = new int[N];
    Par.setAll(context, a, i -> i);
    assertArrayEquals(IntStream.range(0, N).toArray(), a);
    long before = context.stats().launches;
    assertEquals(Arrays.stream(xs).sum(), Par.ints(xs).on(context).sum());
    assertTrue(context.stats().launches > before);
  }

  @Test
  public void fusesStagesIntoOneLaunch() {
    int[] xs = randomInts(13, N);
    int[] sink = new int[1];
    long plain = launchesDuring(() -> sink[0] = Par.ints(xs).sum());
    assertTrue("a reduction launches a kernel", plain > 0);
    long fused =
        launchesDuring(
            () -> sink[0] = Par.ints(xs).map(x -> x + 1).map(x -> x * 2).filter(x -> x > 0).sum());
    assertEquals("map, map, filter and sum are one launch", plain, fused);
    long range = launchesDuring(() -> sink[0] = Par.range(0, N).sum());
    long rangeFused =
        launchesDuring(() -> sink[0] = Par.range(0, N).map(i -> i + 1).filter(i -> i > 3).sum());
    assertEquals("a range chain is one launch", range, rangeFused);
  }
}
