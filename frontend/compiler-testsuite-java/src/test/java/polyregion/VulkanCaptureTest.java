package polyregion;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assume.assumeTrue;

import org.junit.AfterClass;
import org.junit.BeforeClass;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TestRule;
import polyregion.jvm.runtime.Context;
import polyregion.jvm.runtime.DeviceInfo;
import polyregion.jvm.runtime.PlatformInfo;

public class VulkanCaptureTest {

  @Rule public final TestRule kernels = LaunchRule.skipOnGap();

  private static final int SPIRV_GLCOMPUTE = 7;

  private static Context context;

  @BeforeClass
  public static void selectVulkan() {
    assumeTrue(
        "spirv_glcompute row",
        System.getProperty("polyregion.platform", "").startsWith("spirv_glcompute"));
    for (PlatformInfo platform : Context.platforms())
      for (DeviceInfo device : platform.devices)
        if (device.moduleFormat == SPIRV_GLCOMPUTE) {
          context = Context.create(platform.index, device.index);
          return;
        }
    assumeTrue("a Vulkan device", false);
  }

  @AfterClass
  public static void closeVulkan() {
    if (context != null) context.close();
  }

  @Test
  public void arrayArgumentsStayPointersOnVulkan() {
    int[] xs = {1, 2, 3};
    int[] out = new int[3];
    long before = context.stats().launches;
    Offload.for_each(context, 3, i -> out[(int) i] = xs[(int) i] + 1);
    assertTrue("the kernel ran on the host", context.stats().launches > before);
    assertEquals(2, out[0]);
    assertEquals(3, out[1]);
    assertEquals(4, out[2]);
  }

  @Test
  public void nonVoidReturnUsesTheResultSlotOnVulkan() {
    int[] xs = {1, 2, 3};
    long before = context.stats().launches;
    int total = Offload.transform_reduce(context, 3, 0, i -> xs[(int) i], (a, b) -> a + b);
    assertTrue("the kernel ran on the host", context.stats().launches > before);
    assertEquals(6, total);
  }
}
