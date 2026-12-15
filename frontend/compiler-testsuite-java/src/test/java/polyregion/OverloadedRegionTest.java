package polyregion;

import static org.junit.Assert.assertEquals;

import org.junit.Test;
import polyregion.javalang.OffloadFunction;

public class OverloadedRegionTest {

  static final class Left {
    int v = 3;
  }

  static final class Right {
    int w = 5;
  }

  static int run(Left c) {
    OffloadFunction<Integer> f = () -> c.v + 1;
    return polyregion.javalang.Offloads.offload(f);
  }

  static int run(Right o) {
    OffloadFunction<Integer> f = () -> o.w + 2;
    return polyregion.javalang.Offloads.offload(f);
  }

  @Test
  public void overloadsCapturingDifferentClasses() {
    assertEquals(4, run(new Left()));
    assertEquals(7, run(new Right()));
  }

  // Statics sorts after this suite, so javac reaches it after the caller
  @Test
  public void calleeAttributedOnDemand() {
    assertEquals(6, (int) polyregion.javalang.Offloads.offload(() -> Statics.triple(2)));
  }

  @Test
  public void overloadedCalleeKeepsItsOwnBody() {
    assertEquals(6, (int) polyregion.javalang.Offloads.offload(() -> Statics.scaled(3)));
  }

  @Test
  public void overloadedCalleeCallsItsOverload() {
    assertEquals(9, (int) polyregion.javalang.Offloads.offload(() -> Statics.scaled(2, 5)));
  }
}
