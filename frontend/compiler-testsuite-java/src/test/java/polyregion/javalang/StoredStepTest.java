package polyregion.javalang;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import java.io.Serializable;
import java.util.Arrays;
import java.util.function.IntPredicate;
import org.junit.BeforeClass;
import org.junit.Test;
import polyregion.jvm.runtime.Context;
import polyregion.jvm.runtime.PolyregionRuntimeException;

public class StoredStepTest {

  interface Even extends IntPredicate, Serializable {}

  interface Divisible extends IntPredicate, Serializable {}

  static final class Box {
    final int v;

    Box(int v) {
      this.v = v;
    }
  }

  interface Boxed extends IntPredicate, Serializable {}

  @BeforeClass
  public static void reportPlatform() {
    System.out.println("B2PLATFORM selection=" + System.getenv("POLYRT_PLATFORM") + " platforms=" + java.util.Arrays.toString(Context.platforms()));
  }

  private static Divisible divisible(int k) {
    return x -> x % k == 0;
  }

  private static Boxed boxed(Box box) {
    return x -> x % box.v == 0;
  }

  @Test
  public void aStoredStreamStepIsLoweredAtRunTime() {
    Even even = x -> x % 2 == 0;
    int[] xs = {1, 2, 3, 4, 5, 6};
    long beforeLaunches = Context.current().stats().launches;
    long beforeLowerings = Launch.LOWERINGS.get();
    int sum = Arrays.stream(xs).parallel().filter(even).sum();
    assertEquals(12, sum);
    assertTrue("the chain ran no kernel", Context.current().stats().launches > beforeLaunches);
    assertTrue("the stored step was not lowered at run time", Launch.LOWERINGS.get() > beforeLowerings);
  }

  @Test
  public void aStoredStepIsLoweredOnceAndSeesNewCaptures() {
    int[] xs = {1, 2, 3, 4, 5, 6};
    long before = Launch.LOWERINGS.get();
    assertEquals(12, Arrays.stream(xs).parallel().filter(divisible(2)).sum());
    assertEquals(9, Arrays.stream(xs).parallel().filter(divisible(3)).sum());
    assertEquals("one lowering for two capture sets", 1, Launch.LOWERINGS.get() - before);
  }

  @Test
  public void anUnsupportedStoredCaptureIsRefusedWithADiagnostic() {
    Box box = new Box(2);
    int[] xs = {1, 2, 3, 4};
    try {
      Arrays.stream(xs).parallel().filter(boxed(box)).sum();
      fail("an object capture should be refused");
    } catch (PolyregionRuntimeException e) {
      assertTrue(e.getMessage(), e.getMessage().contains("not supported at run time"));
      assertTrue(e.getMessage(), e.getMessage().contains("filter"));
    }
  }
}
