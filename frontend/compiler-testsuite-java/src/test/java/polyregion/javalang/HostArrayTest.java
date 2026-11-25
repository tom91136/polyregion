package polyregion.javalang;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import java.util.Arrays;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.After;
import org.junit.BeforeClass;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TestRule;
import polyregion.LaunchRule;
import polyregion.Spectra;
import polyregion.jvm.runtime.Context;
import polyregion.jvm.runtime.HostArray;
import polyregion.jvm.runtime.IntHostArray;
import polyregion.jvm.runtime.PlatformInfo;

public class HostArrayTest {

  private static final int SMALL = 1024;
  private static final int LARGE = 1 << 18;

  @Rule
  public final TestRule kernels =
      LaunchRule.requireLaunch(name -> name.equals("accessAfterCloseFails"));

  private final Context context = Context.current();

  @BeforeClass
  public static void logPlatform() {
    for (PlatformInfo platform : Context.platforms())
      System.out.println("CL1 platform=" + platform.name + " devices=" + Arrays.toString(platform.devices));
  }

  @After
  public void clearHook() {
    Launch.afterPack = null;
  }

  private static int[] expected(int n, int base) {
    int[] out = new int[n];
    for (int i = 0; i < n; i++) out[i] = base + i;
    return out;
  }

  private static void fill(HostArray<Integer> xs, int base) {
    for (int i = 0; i < xs.length(); i++) xs.set(i, base + i);
  }

  private static void assertEagerMatchesPlatform(HostArray<Integer> xs) {
    String os = System.getProperty("os.name", "").toLowerCase();
    boolean eagerExpected = os.contains("mac") || os.contains("windows");
    assertEquals("eager mode on " + os, eagerExpected, xs.eager());
  }

  @Test
  public void aHostWriteBetweenLaunchesReachesTheDeviceWithoutANewMirror() {
    int[] out = new int[LARGE];
    HostArray<Integer> xs = HostArray.ofInt(context, LARGE);
    try {
      fill(xs, 1);
      HostArrayOps.copy(xs, LARGE, out);
      assertArrayEquals(expected(LARGE, 1), out);
      long mirrors = context.stats().mirrorAllocations;

      fill(xs, 1000);
      HostArrayOps.copy(xs, LARGE, out);
      assertEquals("a second launch allocated another mirror", mirrors, context.stats().mirrorAllocations);
      assertArrayEquals(expected(LARGE, 1000), out);
      assertEagerMatchesPlatform(xs);
    } finally {
      xs.close();
    }
  }

  @Test
  public void deviceResultsAreVisibleThroughHostReads() {
    int[] source = expected(LARGE, 7);
    HostArray<Integer> out = HostArray.ofInt(context, LARGE);
    try {
      HostArrayOps.copy(source, LARGE, out);
      for (int i = 0; i < LARGE; i += 1024) assertEquals(7 + i, (int) out.get(i));
      assertEquals(7 + LARGE - 1, (int) out.get(LARGE - 1));
    } finally {
      out.close();
    }
  }

  @Test
  public void aHostWriteAfterADeviceResultUploadsOnTheNextLaunch() {
    int[] source = expected(LARGE, 3);
    HostArray<Integer> between = HostArray.ofInt(context, LARGE);
    int[] out = new int[LARGE];
    try {
      HostArrayOps.copy(source, LARGE, between);
      assertEquals(3, (int) between.get(0));
      fill(between, 55);
      HostArrayOps.copy(between, LARGE, out);
      assertArrayEquals(expected(LARGE, 55), out);
    } finally {
      between.close();
    }
  }

  @Test
  public void aCallableCaptureUsesTheSameHostBlock() {
    int[] in = new int[LARGE];
    for (int i = 0; i < LARGE; i++) in[i] = i + 1;
    IntHostArray keys = HostArray.ofInt(context, LARGE);
    try {
      for (int i = 0; i < LARGE; i++) keys.set(i, 1);
      int count = HostArrayOps.countIf(in, LARGE, x -> keys.getInt(0) > 0);
      assertEquals("the captured host block did not reach the kernel", LARGE, count);
      assertEquals("the tail of the captured host block is stale", 1, (int) keys.getInt(LARGE - 1));
    } finally {
      keys.close();
    }
  }

  @Test
  public void aForeignArrayStillTakesTheCopyPath() {
    int[] in = expected(LARGE, 11);
    int[] out = new int[LARGE];
    Spectra.copy(in, LARGE, out);
    assertArrayEquals(in, out);
  }

  @Test
  public void smallAndLargeArraysBothWork() {
    for (int n : new int[] {SMALL, LARGE}) {
      HostArray<Integer> xs = HostArray.ofInt(context, n);
      int[] out = new int[n];
      try {
        fill(xs, 4);
        HostArrayOps.copy(xs, n, out);
        assertArrayEquals(expected(n, 4), out);
        fill(xs, 5);
        HostArrayOps.copy(xs, n, out);
        assertArrayEquals(expected(n, 5), out);
        assertEagerMatchesPlatform(xs);
      } finally {
        xs.close();
      }
    }
  }

  @Test
  public void closeFreesTheHostBlockOnce() {
    long blocks = context.stats().hostBlocks;
    HostArray<Integer> xs = HostArray.ofInt(context, SMALL);
    fill(xs, 1);
    int[] out = new int[SMALL];
    HostArrayOps.copy(xs, SMALL, out);
    assertEquals("allocation did not register a block", blocks + 1, context.stats().hostBlocks);
    xs.close();
    assertEquals("close did not free the block", blocks, context.stats().hostBlocks);
    xs.close();
    assertEquals("a second close freed again", blocks, context.stats().hostBlocks);
  }

  @Test
  public void anUnreachableArrayIsFreedByTheCleaner() throws InterruptedException {
    long blocks = context.stats().hostBlocks;
    allocateAndDrop();
    assertEquals("allocation did not register a block", blocks + 1, context.stats().hostBlocks);
    long deadline = System.nanoTime() + 10_000_000_000L;
    while (context.stats().hostBlocks > blocks && System.nanoTime() < deadline) {
      System.gc();
      Thread.sleep(20);
    }
    assertEquals("the cleaner did not free the array", blocks, context.stats().hostBlocks);
  }

  private static void allocateAndDrop() {
    Context ctx = Context.current();
    HostArray<Integer> xs = HostArray.ofInt(ctx, SMALL);
    fill(xs, 1);
    int[] out = new int[SMALL];
    HostArrayOps.copy(xs, SMALL, out);
  }

  @Test
  public void accessAfterCloseFails() {
    HostArray<Integer> xs = HostArray.ofInt(context, SMALL);
    xs.close();
    try {
      xs.get(0);
      fail("a closed HostArray allowed access");
    } catch (IllegalStateException expected) {
      assertTrue(expected.getMessage().contains("closed"));
    }
  }

  @Test
  public void droppingTheLastUserReferenceDuringALaunchKeepsTheStorageAlive() throws InterruptedException {
    long blocks = context.stats().hostBlocks;
    AtomicReference<HostArray<Integer>> held =
        new AtomicReference<>(HostArray.ofInt(context, LARGE));
    fill(held.get(), 9);
    int[] out = new int[LARGE];
    Launch.afterPack = () -> held.set(null);
    HostArrayOps.copy(held.get(), LARGE, out);
    assertArrayEquals(expected(LARGE, 9), out);
    long deadline = System.nanoTime() + 10_000_000_000L;
    while (context.stats().hostBlocks > blocks && System.nanoTime() < deadline) {
      System.gc();
      Thread.sleep(20);
    }
    assertEquals("the storage was not freed after the launch", blocks, context.stats().hostBlocks);
  }

  private static void assertArrayEquals(int[] expected, int[] actual) {
    assertEquals(expected.length, actual.length);
    for (int i = 0; i < expected.length; i++)
      if (expected[i] != actual[i]) fail("index " + i + ": expected " + expected[i] + " got " + actual[i]);
  }
}
