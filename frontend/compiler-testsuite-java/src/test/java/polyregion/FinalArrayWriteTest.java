package polyregion;

import static org.junit.Assert.assertArrayEquals;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TestRule;
import polyregion.javalang.Offloads;

public class FinalArrayWriteTest {

  @Rule public final TestRule kernels = LaunchRule.requireLaunch();

  static final class Holder {
    final int[] data = new int[4];
  }

  @Test
  public void finalArrayElementsAreWrittenBack() {
    Holder h = new Holder();
    Offloads.offload(
        () -> {
          for (int i = 0; i < 4; i++) h.data[i] = i + 1;
        });
    assertArrayEquals(new int[] {1, 2, 3, 4}, h.data);
  }
}
