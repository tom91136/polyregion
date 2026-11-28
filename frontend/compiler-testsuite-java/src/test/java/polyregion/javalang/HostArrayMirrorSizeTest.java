package polyregion.javalang;

import static org.junit.Assert.assertEquals;

import org.junit.Assume;
import org.junit.Test;
import polyregion.jvm.runtime.Context;
import polyregion.jvm.runtime.IntHostArray;
import polyregion.jvm.runtime.PlatformInfo;

public class HostArrayMirrorSizeTest {

  private final Context context = Context.current();

  @Test
  public void aSmallHostBlockUploadsOnlyItsLogicalBytes() {
    IntHostArray xs8 = IntHostArray.ofInt(context, 8);
    IntHostArray xs16 = IntHostArray.ofInt(context, 16);
    int[] out = new int[16];
    try {
      long uploaded8 = upload(xs8, 8, out);
      Assume.assumeTrue(
          "current context does not copy on " + platformLabel(),
          !context.sharedAddressSpace() && uploaded8 > 0);
      long uploaded16 = upload(xs16, 16, out);
      assertEquals(
          "the upload did not grow with the logical block size",
          xs16.bytes() - xs8.bytes(),
          uploaded16 - uploaded8);
    } finally {
      xs16.close();
      xs8.close();
    }
  }

  private static String platformLabel() {
    String selected = System.getenv("POLYRT_PLATFORM");
    if (selected != null && !selected.isEmpty()) return selected;
    StringBuilder names = new StringBuilder();
    for (PlatformInfo platform : Context.platforms())
      if (platform.devices.length > 0) {
        if (names.length() > 0) names.append(", ");
        names.append(platform.name);
      }
    return names.length() == 0 ? "the current context" : names.toString();
  }

  private long upload(IntHostArray xs, int n, int[] out) {
    for (int i = 0; i < n; i++) xs.set(i, 2 + i);
    Context.Stats before = context.stats();
    HostArrayOps.copy(xs, n, out);
    Context.Stats after = context.stats();
    for (int i = 0; i < n; i++) assertEquals(2 + i, out[i]);
    return after.hostToDeviceBytes - before.hostToDeviceBytes;
  }
}
