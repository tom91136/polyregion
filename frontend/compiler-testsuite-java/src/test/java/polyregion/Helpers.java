package polyregion;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;
import static polyregion.javalang.Runtime.offload;

import java.nio.file.Path;
import java.util.Random;
import java.util.function.BooleanSupplier;
import javax.tools.JavaCompiler;
import javax.tools.ToolProvider;
import polyregion.javalang.OffloadFunction;
import polyregion.jvm.runtime.Context;

public final class Helpers {

  public static final int CONSTANT = 10;

  public static int counter = 0;

  public static int triple(int x) {
    return x * 3;
  }

  public static int sumRange(int[] xs, int n) {
    int acc = 0;
    for (int i = 0; i < n; i++) acc += xs[i];
    return acc;
  }

  public static void scale(int[] xs, int n, int by) {
    for (int i = 0; i < n; i++) xs[i] = xs[i] * by;
  }

  public static int viaAnotherHelper(int x) {
    return triple(x) + CONSTANT;
  }

  public static int[] randomInts(long seed, int n) {
    Random random = new Random(seed);
    int[] xs = new int[n];
    for (int i = 0; i < n; i++) xs[i] = random.nextInt(2000) - 1000;
    return xs;
  }

  public static long[] randomLongs(long seed, int n) {
    Random random = new Random(seed);
    long[] xs = new long[n];
    for (int i = 0; i < n; i++) xs[i] = random.nextInt(2000) - 1000;
    return xs;
  }

  public static double[] randomDoubles(long seed, int n) {
    Random random = new Random(seed);
    double[] xs = new double[n];
    for (int i = 0; i < n; i++) xs[i] = random.nextInt(2000) / 8.0 - 100.0;
    return xs;
  }

  public static double absSum(double[] terms) {
    double magnitude = 0;
    for (double term : terms) magnitude += Math.abs(term);
    return magnitude;
  }

  public static double ulpBound(double[] terms) {
    return terms.length * Math.ulp(absSum(terms));
  }

  public static void assertEveryHit(int[] hits) {
    for (int i = 0; i < hits.length; i++) assertEquals("element " + i, 1, hits[i]);
  }

  public static long launchesDuring(Runnable body) {
    Context context = Context.current();
    long before = context.stats().launches;
    body.run();
    return context.stats().launches - before;
  }

  public static String backend() {
    return System.getProperty("polyregion.platform", "").split("[@!]", 2)[0];
  }

  public static <R> String refusal(String construct, OffloadFunction<R> f) {
    try {
      offload(f);
    } catch (UnsupportedOperationException e) {
      String message = String.valueOf(e.getMessage());
      assertTrue(
          "Rejected, but the diagnostic does not name `" + construct + "`: " + message,
          message.contains(construct));
      return message;
    }
    throw new AssertionError("Expected offloading to be refused because of " + construct);
  }

  public static void collectUntil(BooleanSupplier done, long timeoutNanos) throws InterruptedException {
    long deadline = System.nanoTime() + timeoutNanos;
    while (!done.getAsBoolean() && System.nanoTime() < deadline) {
      System.gc();
      Thread.sleep(20);
    }
  }

  public static void compileWithoutProcessor(Path source, Path classes) {
    JavaCompiler javac = ToolProvider.getSystemJavaCompiler();
    assertNotNull("No system Java compiler", javac);
    int status =
        javac.run(
            null,
            null,
            null,
            "-proc:none",
            "-nowarn",
            "-cp",
            System.getProperty("polyregion.hostClasspath"),
            "-d",
            classes.toString(),
            source.toString());
    assertEquals("javac failed", 0, status);
  }
}
