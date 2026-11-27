package polyregion.javalang;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.io.IOException;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import javax.tools.JavaCompiler;
import javax.tools.ToolProvider;
import org.junit.AfterClass;
import org.junit.BeforeClass;
import org.junit.Test;
import polyregion.jvm.runtime.Context;
import polyregion.jvm.runtime.IntHostArray;

public class RuntimeHostArrayTest {

  private static final String SOURCE =
      String.join(
          "\n",
          "package external;",
          "import polyregion.javalang.OffloadRunnable;",
          "import polyregion.jvm.runtime.IntHostArray;",
          "public final class HostKernels {",
          "  public static OffloadRunnable copy(IntHostArray xs, int[] out, int n) {",
          "    return () -> { for (int i = 0; i < n; i++) out[i] = xs.getInt(i); };",
          "  }",
          "  public static OffloadRunnable fill(IntHostArray xs, int n, int base) {",
          "    return () -> { for (int i = 0; i < n; i++) xs.set(i, base + i); };",
          "  }",
          "  public static OffloadRunnable sum(IntHostArray xs, int[] out, int[] heap, int n) {",
          "    return () -> { for (int i = 0; i < n; i++) out[i] = xs.getInt(i) + heap[i]; };",
          "  }",
          "  public static OffloadRunnable paired(IntHostArray xs, int[] out, int n) {",
          "    return () -> { for (int i = 0; i < n; i++) out[i] = xs.getInt(i) * 2; };",
          "  }",
          "}",
          "");

  private static Path work;
  private static URLClassLoader loader;

  @BeforeClass
  public static void compileWithoutTheProcessor() throws IOException {
    work = Files.createTempDirectory("polyregion-runtime-host-array");
    Path source = work.resolve("external").resolve("HostKernels.java");
    Files.createDirectories(source.getParent());
    Files.write(source, SOURCE.getBytes("UTF-8"));
    Path classes = Files.createDirectory(work.resolve("classes"));
    JavaCompiler javac = ToolProvider.getSystemJavaCompiler();
    int status =
        javac.run(
            null,
            null,
            null,
            "-proc:none",
            "-nowarn",
            "-cp",
            System.getProperty("polyregion.hostClasspath"),
            "-d",
            classes.toString(),
            source.toString());
    assertEquals("javac failed", 0, status);
    loader = new URLClassLoader(new URL[] {classes.toUri().toURL()}, RuntimeHostArrayTest.class.getClassLoader());
  }

  @AfterClass
  public static void cleanUp() throws IOException {
    loader.close();
  }

  private static OffloadRunnable runnable(String method, Class<?>[] types, Object... args) throws Exception {
    return (OffloadRunnable)
        loader.loadClass("external.HostKernels").getDeclaredMethod(method, types).invoke(null, args);
  }

  @Test
  public void aStoredLambdaCapturingAHostArrayLaunches() throws Exception {
    IntHostArray xs = IntHostArray.ofInt(8);
    int[] out = new int[8];
    try {
      for (int i = 0; i < 8; i++) xs.set(i, 1);
      OffloadRunnable copy =
          runnable("copy", new Class<?>[] {IntHostArray.class, int[].class, int.class}, xs, out, 8);
      long launches = Context.current().stats().launches;
      Runtime.offload(copy);
      for (int i = 0; i < 8; i++) assertEquals("first launch missed the host write", 1, out[i]);

      for (int i = 0; i < 8; i++) xs.set(i, 4);
      Runtime.offload(copy);
      for (int i = 0; i < 8; i++) assertEquals("second launch missed the host write", 4, out[i]);

      OffloadRunnable fill =
          runnable("fill", new Class<?>[] {IntHostArray.class, int.class, int.class}, xs, 8, 100);
      Runtime.offload(fill);
      for (int i = 0; i < 8; i++) assertEquals("device write was not visible on the host", 100 + i, xs.getInt(i));

      assertTrue("no kernel launch", Context.current().stats().launches - launches >= 3);
    } finally {
      xs.close();
    }
  }

  @Test
  public void residencyCopiesFollowTheHostBlock() throws Exception {
    IntHostArray xs = IntHostArray.ofInt(8);
    int[] out = new int[8];
    int[] heap = new int[8];
    try {
      for (int i = 0; i < 8; i++) {
        xs.set(i, 2);
        heap[i] = 10;
      }
      OffloadRunnable sum =
          runnable(
              "sum",
              new Class<?>[] {IntHostArray.class, int[].class, int[].class, int.class},
              xs,
              out,
              heap,
              8);
      Context ctx = Context.current();
      Context.Stats before = ctx.stats();
      Runtime.offload(sum);
      Context.Stats after = ctx.stats();
      System.out.println(
          "BT1-D outside resident: h2d="
              + (after.hostToDevice - before.hostToDevice)
              + " d2h="
              + (after.deviceToHost - before.deviceToHost)
              + " mirrors="
              + (after.mirrorAllocations - before.mirrorAllocations));
      for (int i = 0; i < 8; i++) assertEquals(12, out[i]);
      assertEquals(before.launches + 1, after.launches);
      assertEquals(before.mirrorAllocations, after.mirrorAllocations);
      assertEquals("host write uploaded more than once", 1, after.hostToDevice - before.hostToDevice);
      assertEquals("a read-only kernel wrote back", 0, after.deviceToHost - before.deviceToHost);

      Context.Stats residentBefore = ctx.stats();
      ctx.resident(new Object[] {heap}, scope -> Runtime.offload(sum));
      Context.Stats residentAfter = ctx.stats();
      System.out.println(
          "BT1-D inside resident: h2d="
              + (residentAfter.hostToDevice - residentBefore.hostToDevice)
              + " d2h="
              + (residentAfter.deviceToHost - residentBefore.deviceToHost)
              + " mirrors="
              + (residentAfter.mirrorAllocations - residentBefore.mirrorAllocations));
      assertEquals(residentBefore.launches + 1, residentAfter.launches);
      assertEquals(residentBefore.mirrorAllocations, residentAfter.mirrorAllocations);
      assertEquals("resident upload missing", 1, residentAfter.hostToDevice - residentBefore.hostToDevice);
      assertEquals("resident write-back unexpected", 0, residentAfter.deviceToHost - residentBefore.deviceToHost);

      OffloadRunnable fill =
          runnable("fill", new Class<?>[] {IntHostArray.class, int.class, int.class}, xs, 8, 77);
      Context.Stats writeBefore = ctx.stats();
      Runtime.offload(fill);
      Context.Stats writeAfter = ctx.stats();
      assertEquals(writeBefore.launches + 1, writeAfter.launches);
      assertEquals(writeBefore.mirrorAllocations, writeAfter.mirrorAllocations);
      for (int i = 0; i < 8; i++) assertEquals(77 + i, xs.getInt(i));
      System.out.println(
          "BT1-D device write: h2d="
              + (writeAfter.hostToDevice - writeBefore.hostToDevice)
              + " d2h="
              + (writeAfter.deviceToHost - writeBefore.deviceToHost)
              + " shared="
              + ctx.sharedAddressSpace());
    } finally {
      xs.close();
    }
  }

  @Test
  public void oneElementCodeCompilesOnceForTwoHostBlocks() throws Exception {
    IntHostArray first = IntHostArray.ofInt(8);
    IntHostArray second = IntHostArray.ofInt(8);
    int[] out = new int[8];
    try {
      for (int i = 0; i < 8; i++) {
        first.set(i, 1);
        second.set(i, 3);
      }
      Class<?>[] types = new Class<?>[] {IntHostArray.class, int[].class, int.class};
      OffloadRunnable left = runnable("paired", types, first, out, 8);
      OffloadRunnable right = runnable("paired", types, second, out, 8);
      long before = Launch.LOWERINGS.get();
      Runtime.offload(left);
      for (int i = 0; i < 8; i++) assertEquals(2, out[i]);
      Runtime.offload(right);
      for (int i = 0; i < 8; i++) assertEquals(6, out[i]);
      assertEquals("one lowering per element code", 1, Launch.LOWERINGS.get() - before);
    } finally {
      first.close();
      second.close();
    }
  }
}
