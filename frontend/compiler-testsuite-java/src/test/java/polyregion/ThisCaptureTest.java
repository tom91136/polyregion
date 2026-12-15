package polyregion;

import static org.junit.Assert.assertEquals;

import org.junit.Test;
import polyregion.javalang.OffloadRunnable;

public class ThisCaptureTest extends BaseSuite {

  int field = 7;
  int[] data = {1, 2, 3};

  int callee(int x) {
    return x + field;
  }

  @Test
  public void readsInstanceField() {
    assertMatchesJdk(() -> field * 2);
  }

  @Test
  public void writesInstanceField() {
    OffloadRunnable r = () -> field = 99;
    polyregion.javalang.Offloads.offload(r);
    assertEquals(99, field);
  }

  @Test
  public void readsInstanceArrayField() {
    assertMatchesJdk(() -> data[0] + data[2]);
  }

  @Test
  public void callsInstanceMethod() {
    assertMatchesJdk(() -> callee(3));
  }

  @Test
  public void explicitThis() {
    assertMatchesJdk(() -> this.field + 1);
  }

  @Test
  public void receiverWithATrappingAssertion() {
    assertTraps(
        "field is 7",
        () -> {
          if (field == 7) throw new AssertionError("field is 7");
          return field;
        });
  }
}
