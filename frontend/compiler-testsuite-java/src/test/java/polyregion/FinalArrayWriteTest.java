package polyregion;

import static org.junit.Assert.assertArrayEquals;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TestRule;
import polyregion.javalang.Runtime;

public class FinalArrayWriteTest {

  @Rule public final TestRule kernels = LaunchRule.requireLaunch(name -> false);

  static final class Holder {
    final int[] data = new int[4];
  }

  @Test
  public void finalArrayElementsAreWrittenBack() {
    Holder h = new Holder();
    Runtime.offload(
        () -> {
          for (int i = 0; i < 4; i++) h.data[i] = i + 1;
        });
    assertArrayEquals(new int[] {1, 2, 3, 4}, h.data);
  }
}
