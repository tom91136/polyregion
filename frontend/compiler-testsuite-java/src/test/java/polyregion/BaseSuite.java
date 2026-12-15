package polyregion;

import static org.junit.Assert.assertEquals;
import static polyregion.TestSupport.refusal;
import static polyregion.javalang.Offloads.offload;

import polyregion.javalang.OffloadFunction;

public abstract class BaseSuite {

  protected static <R> void assertMatchesJdk(OffloadFunction<R> f) {
    assertEquals(f.run(), offload(f));
  }

  protected static <R> void assertMatchesJdk(String what, OffloadFunction<R> f) {
    assertEquals(what, f.run(), offload(f));
  }

  protected static <R> void assertRejected(String construct, OffloadFunction<R> f) {
    refusal(construct, f);
  }

  protected static void assertWithinUlps(String what, int maxUlps, OffloadFunction<Double> f) {
    double expected = f.run();
    double actual = offload(f);
    if (Double.compare(expected, actual) == 0) return;
    long diff = Math.abs(Double.doubleToLongBits(expected) - Double.doubleToLongBits(actual));
    assertEquals(
        what + " differed by " + diff + " ulp (max " + maxUlps + ")", true, diff <= maxUlps);
  }

  protected static <R> void assertTraps(String message, OffloadFunction<R> f) {
    String seen = null;
    try {
      offload(f);
    } catch (AssertionError e) {
      seen = String.valueOf(e.getMessage());
    }
    assertEquals("the device should have trapped", message, seen);
  }
}
