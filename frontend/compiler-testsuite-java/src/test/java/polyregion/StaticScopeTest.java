package polyregion;

import static org.junit.Assert.assertEquals;

import org.junit.Before;
import org.junit.Test;
import polyregion.javalang.OffloadRunnable;

public class StaticScopeTest extends BaseSuite {

  static int counter = 0;
  static long ticks = 0;

  @Before
  public void reset() {
    counter = 0;
    ticks = 0;
    StaticTotal.total = 0;
  }

  static int readCounter() {
    return counter;
  }

  static void bumpCounter() {
    counter = counter + 1;
  }

  static int mix() {
    return counter * 10 + StaticTotal.total;
  }

  static int outer() {
    return inner() + 1;
  }

  static int inner() {
    return counter * 2;
  }

  static void addTicks(long n) {
    ticks = ticks + n;
  }

  @Test
  public void calleeReadsStatic() {
    counter = 5;
    assertMatchesJdk(() -> readCounter());
  }

  @Test
  public void calleeWritesStatic() {
    OffloadRunnable r = () -> bumpCounter();
    polyregion.javalang.Offloads.offload(r);
    assertEquals(1, counter);
  }

  @Test
  public void calleeInAnotherClassWritesStatic() {
    OffloadRunnable r = () -> StaticTotal.accumulate(4);
    polyregion.javalang.Offloads.offload(r);
    assertEquals(4, StaticTotal.total);
  }

  @Test
  public void calleeReadsStaticsOfTwoClasses() {
    counter = 3;
    StaticTotal.total = 7;
    assertMatchesJdk("each static keeps its own buffer", () -> mix());
  }

  @Test
  public void staticReachedThroughTwoCallees() {
    counter = 4;
    assertMatchesJdk(() -> outer());
  }

  @Test
  public void entryAndCalleeShareOneBuffer() {
    counter = 2;
    OffloadRunnable r =
        () -> {
          counter = counter + 3;
          bumpCounter();
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(6, counter);
  }

  @Test
  public void calleeWritesStaticTwice() {
    OffloadRunnable r =
        () -> {
          StaticTotal.accumulate(4);
          StaticTotal.accumulate(5);
        };
    polyregion.javalang.Offloads.offload(r);
    assertEquals(9, StaticTotal.total);
  }

  @Test
  public void calleeWritesWideStatic() {
    ticks = 1L;
    OffloadRunnable r = () -> addTicks(1L << 40);
    polyregion.javalang.Offloads.offload(r);
    assertEquals((1L << 40) + 1L, ticks);
  }
}
