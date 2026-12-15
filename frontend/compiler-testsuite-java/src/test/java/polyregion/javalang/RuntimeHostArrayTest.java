package polyregion.javalang;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;
import static polyregion.TestSupport.compileWithoutProcessor;

import java.io.IOException;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.AfterClass;
import org.junit.Assume;
import org.junit.BeforeClass;
import org.junit.Test;
import polyregion.jvm.runtime.Context;
import polyregion.jvm.runtime.DoubleHostArray;
import polyregion.jvm.runtime.FloatHostArray;
import polyregion.jvm.runtime.IntHostArray;
import polyregion.jvm.runtime.LongHostArray;
import polyregion.jvm.runtime.PolyregionRuntimeException;

public class RuntimeHostArrayTest {

  private static final String SOURCE =
      String.join(
          "\n",
          "package external;",
          "import polyregion.javalang.OffloadRunnable;",
          "import polyregion.jvm.runtime.IntHostArray;",
          "import polyregion.jvm.runtime.LongHostArray;",
          "import polyregion.jvm.runtime.FloatHostArray;",
          "import polyregion.jvm.runtime.DoubleHostArray;",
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
          "  public static OffloadRunnable mark(int[] heap, int[] out, int n) {",
          "    return () -> {",
          "      for (int i = 0; i < n; i++) {",
          "        heap[i] = i + 7;",
          "        out[i] = heap[i];",
          "      }",
          "    };",
          "  }",
          "  public static OffloadRunnable mixed(int[] heap, int[] scratch, int[] out, int n) {",
          "    return () -> {",
          "      for (int i = 0; i < n; i++) {",
          "        heap[i] += scratch[i];",
          "        out[i] = heap[i];",
          "      }",
          "    };",
          "  }",
          "  public static OffloadRunnable inc(int[] in, int[] out, int n) {",
          "    return () -> {",
          "      for (int i = 0; i < n; i++) {",
          "        int v = in[i];",
          "        out[i] = v + 1;",
          "      }",
          "    };",
          "  }",
          "  public static OffloadRunnable paired(IntHostArray xs, int[] out, int n) {",
          "    return () -> { for (int i = 0; i < n; i++) out[i] = xs.getInt(i) * 2; };",
          "  }",
          "  public static int read(IntHostArray xs, int i) { return xs.getInt(i); }",
          "  public static void write(IntHostArray xs, int i, int v) { xs.set(i, v); }",
          "  public static OffloadRunnable viaCallee(IntHostArray xs, int[] out, int n) {",
          "    return () -> {",
          "      for (int i = 0; i < n; i++) write(xs, i, i + 5);",
          "      for (int i = 0; i < n; i++) out[i] = read(xs, i);",
          "    };",
          "  }",
          "  public static OffloadRunnable viaLocal(IntHostArray xs, int[] out, int n) {",
          "    return () -> {",
          "      IntHostArray local = xs;",
          "      for (int i = 0; i < n; i++) out[i] = local.getInt(i);",
          "    };",
          "  }",
          "  public static OffloadRunnable factory(int[] out, int n) {",
          "    return () -> {",
          "      IntHostArray made = IntHostArray.ofInt(n);",
          "      for (int i = 0; i < n; i++) made.set(i, i);",
          "      for (int i = 0; i < n; i++) out[i] = made.getInt(i);",
          "    };",
          "  }",
          "  static IntHostArray shared = IntHostArray.ofInt(8);",
          "  public static OffloadRunnable field(int[] out, int n) {",
          "    return () -> { for (int i = 0; i < n; i++) out[i] = shared.getInt(i); };",
          "  }",
          "  public static OffloadRunnable length(IntHostArray xs, int[] out) {",
          "    return () -> { out[0] = xs.length(); };",
          "  }",
          "  public static OffloadRunnable close(IntHostArray xs, int[] out) {",
          "    return () -> { xs.close(); out[0] = 1; };",
          "  }",
          "  public static OffloadRunnable longs(LongHostArray xs, long[] out, int n) {",
          "    return () -> {",
          "      for (int i = 0; i < n; i++) xs.set(i, 10L + i);",
          "      for (int i = 0; i < n; i++) out[i] = xs.getLong(i);",
          "    };",
          "  }",
          "  public static OffloadRunnable floats(FloatHostArray xs, float[] out, int n) {",
          "    return () -> {",
          "      for (int i = 0; i < n; i++) xs.set(i, 2.5f + i);",
          "      for (int i = 0; i < n; i++) out[i] = xs.getFloat(i);",
          "    };",
          "  }",
          "  public static OffloadRunnable doubles(DoubleHostArray xs, double[] out, int n) {",
          "    return () -> {",
          "      for (int i = 0; i < n; i++) xs.set(i, 3.5 + i);",
          "      for (int i = 0; i < n; i++) out[i] = xs.getDouble(i);",
          "    };",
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
    compileWithoutProcessor(source, classes);
    loader =
        new URLClassLoader(
            new URL[] {classes.toUri().toURL()}, RuntimeHostArrayTest.class.getClassLoader());
  }

  @AfterClass
  public static void cleanUp() throws IOException {
    loader.close();
  }

  private static OffloadRunnable runnable(String method, Class<?>[] types, Object... args)
      throws Exception {
    return (OffloadRunnable)
        loader
            .loadClass("external.HostKernels")
            .getDeclaredMethod(method, types)
            .invoke(null, args);
  }

  private static void refused(String method, Class<?>[] types, Object[] args, String... fragments)
      throws Exception {
    OffloadRunnable f = runnable(method, types, args);
    try {
      Offloads.offload(f);
      fail("a HostArray origin outside a capture must be refused");
    } catch (PolyregionRuntimeException e) {
      String message = e.getMessage();
      for (String fragment : fragments) assertTrue(message, message.contains(fragment));
    }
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
      Offloads.offload(copy);
      for (int i = 0; i < 8; i++) assertEquals("first launch missed the host write", 1, out[i]);

      for (int i = 0; i < 8; i++) xs.set(i, 4);
      Offloads.offload(copy);
      for (int i = 0; i < 8; i++) assertEquals("second launch missed the host write", 4, out[i]);

      OffloadRunnable fill =
          runnable("fill", new Class<?>[] {IntHostArray.class, int.class, int.class}, xs, 8, 100);
      Offloads.offload(fill);
      for (int i = 0; i < 8; i++)
        assertEquals("device write was not visible on the host", 100 + i, xs.getInt(i));

      assertTrue("no kernel launch", Context.current().stats().launches - launches >= 3);
    } finally {
      xs.close();
    }
  }

  @Test
  public void aHostBlockUploadsOnlyAfterAHostWrite() throws Exception {
    IntHostArray xs8 = IntHostArray.ofInt(8);
    IntHostArray xs16 = IntHostArray.ofInt(16);
    int[] out = new int[16];
    int[] heap = new int[16];
    try {
      for (int i = 0; i < 8; i++) {
        xs8.set(i, 2);
        xs16.set(i, 2);
      }
      for (int i = 8; i < 16; i++) xs16.set(i, 2);
      for (int i = 0; i < 16; i++) heap[i] = 10;
      Class<?>[] types = new Class<?>[] {IntHostArray.class, int[].class, int[].class, int.class};
      OffloadRunnable sum8 = runnable("sum", types, xs8, out, heap, 8);
      OffloadRunnable sum16 = runnable("sum", types, xs16, out, heap, 8);
      Context ctx = Context.current();
      Offloads.offload(sum8);
      Offloads.offload(sum16);

      Context.Stats clean8Before = ctx.stats();
      Offloads.offload(sum8);
      Context.Stats clean8After = ctx.stats();
      for (int i = 0; i < 8; i++) assertEquals(12, out[i]);

      Context.Stats clean16Before = ctx.stats();
      Offloads.offload(sum16);
      Context.Stats clean16After = ctx.stats();
      for (int i = 0; i < 8; i++) assertEquals(12, out[i]);

      for (int i = 0; i < 8; i++) xs8.set(i, 3);
      Context.Stats dirtyBefore = ctx.stats();
      Offloads.offload(sum8);
      Context.Stats dirtyAfter = ctx.stats();
      for (int i = 0; i < 8; i++) assertEquals(13, out[i]);

      assertEquals(clean8Before.launches + 1, clean8After.launches);
      assertEquals(clean16Before.launches + 1, clean16After.launches);
      assertEquals(dirtyBefore.launches + 1, dirtyAfter.launches);
      assertEquals(clean8Before.mirrorAllocations, clean8After.mirrorAllocations);
      assertEquals(clean16Before.mirrorAllocations, clean16After.mirrorAllocations);
      assertEquals(dirtyBefore.mirrorAllocations, dirtyAfter.mirrorAllocations);
      if (ctx.sharedAddressSpace()) {
        System.out.println("upload expectations do not apply to a shared address space");
      } else {
        long cleanBytes8 = clean8After.hostToDeviceBytes - clean8Before.hostToDeviceBytes;
        long cleanBytes16 = clean16After.hostToDeviceBytes - clean16Before.hostToDeviceBytes;
        assertEquals("an unchanged relaunch re-uploaded the host block", cleanBytes8, cleanBytes16);
        assertEquals(
            "a host write did not add exactly one upload",
            clean8After.hostToDevice - clean8Before.hostToDevice + 1,
            dirtyAfter.hostToDevice - dirtyBefore.hostToDevice);
        assertEquals(
            "a host write did not upload exactly the host block",
            cleanBytes8 + xs8.bytes(),
            dirtyAfter.hostToDeviceBytes - dirtyBefore.hostToDeviceBytes);
      }
    } finally {
      xs16.close();
      xs8.close();
    }
  }

  @Test
  public void aResidentArrayUploadsOnceOnEntryAndNotPerLaunch() throws Exception {
    IntHostArray xs = IntHostArray.ofInt(8);
    int[] out = new int[8];
    int[] heap = new int[8];
    try {
      for (int i = 0; i < 8; i++) {
        xs.set(i, 2);
        heap[i] = 10;
      }
      Class<?>[] types = new Class<?>[] {IntHostArray.class, int[].class, int[].class, int.class};
      OffloadRunnable sum = runnable("sum", types, xs, out, heap, 8);
      Context ctx = Context.current();
      Offloads.offload(sum);
      Context.Stats warmBefore = ctx.stats();
      Offloads.offload(sum);
      Context.Stats warmAfter = ctx.stats();
      long warmBytes = warmAfter.hostToDeviceBytes - warmBefore.hostToDeviceBytes;

      long[] entry = new long[2];
      long[] scoped = new long[2];
      Context.Stats before = ctx.stats();
      ctx.resident(
          new Object[] {heap},
          scope -> {
            Context.Stats entered = ctx.stats();
            entry[0] = entered.hostToDevice - before.hostToDevice;
            entry[1] = entered.hostToDeviceBytes - before.hostToDeviceBytes;

            Context.Stats scopedBefore = ctx.stats();
            Offloads.offload(sum);
            Context.Stats scopedAfter = ctx.stats();
            scoped[0] = scopedAfter.hostToDevice - scopedBefore.hostToDevice;
            scoped[1] = scopedAfter.hostToDeviceBytes - scopedBefore.hostToDeviceBytes;
          });
      Context.Stats after = ctx.stats();
      for (int i = 0; i < 8; i++) assertEquals(12, out[i]);
      assertEquals(before.launches + 1, after.launches);
      if (ctx.sharedAddressSpace()) {
        System.out.println("upload expectations do not apply to a shared address space");
      } else {
        assertEquals("resident scope did not upload once on entry", 1, entry[0]);
        assertEquals(
            "resident scope did not upload the resident array",
            heap.length * Integer.BYTES,
            entry[1]);
        assertEquals(
            "resident array re-uploaded per launch",
            warmBytes - heap.length * Integer.BYTES,
            scoped[1]);
      }
    } finally {
      xs.close();
    }
  }

  @Test
  public void aResidentCaptureWriteBackWaitsForScopeExit() throws Exception {
    int[] heap = new int[8];
    int[] out = new int[8];
    for (int i = 0; i < 8; i++) heap[i] = 1;
    Class<?>[] types = new Class<?>[] {int[].class, int[].class, int.class};
    OffloadRunnable mark = runnable("mark", types, heap, out, 8);
    Context ctx = Context.current();
    ctx.resident(
        new Object[] {heap},
        scope -> {
          Offloads.offload(mark);
          for (int i = 0; i < 8; i++) assertEquals(i + 7, out[i]);
          for (int i = 0; i < 8; i++)
            assertEquals("device write reached the host before scope exit", 1, heap[i]);
        });
    for (int i = 0; i < 8; i++)
      assertEquals("scope exit did not write back the device state", i + 7, heap[i]);
  }

  @Test
  public void aResidentCaptureSyncMakesDeviceWritesVisible() throws Exception {
    int[] heap = new int[8];
    int[] out = new int[8];
    for (int i = 0; i < 8; i++) heap[i] = 1;
    Class<?>[] types = new Class<?>[] {int[].class, int[].class, int.class};
    OffloadRunnable mark = runnable("mark", types, heap, out, 8);
    Context ctx = Context.current();
    ctx.resident(
        new Object[] {heap},
        scope -> {
          Offloads.offload(mark);
          for (int i = 0; i < 8; i++)
            assertEquals("device write reached the host before sync", 1, heap[i]);
          scope.download(heap);
          for (int i = 0; i < 8; i++)
            assertEquals("sync did not write back the device state", i + 7, heap[i]);
        });
    for (int i = 0; i < 8; i++) assertEquals("scope exit lost the synced state", i + 7, heap[i]);
  }

  @Test
  public void aNonResidentCaptureStillUploadsAndReadsBackInAResidentLaunch() throws Exception {
    int[] heap = new int[8];
    int[] scratch = new int[8];
    int[] out = new int[8];
    for (int i = 0; i < 8; i++) {
      heap[i] = 10;
      scratch[i] = i + 1;
    }
    Class<?>[] types = new Class<?>[] {int[].class, int[].class, int[].class, int.class};
    OffloadRunnable mixed = runnable("mixed", types, heap, scratch, out, 8);
    Context.current()
        .resident(
            new Object[] {heap},
            scope -> {
              Offloads.offload(mixed);
              for (int i = 0; i < 8; i++)
                assertEquals(
                    "a non-resident capture was not uploaded or read back", 11 + i, out[i]);
              for (int i = 0; i < 8; i++)
                assertEquals(
                    "the resident capture was overwritten on the host before scope exit",
                    10,
                    heap[i]);
            });
    for (int i = 0; i < 8; i++)
      assertEquals("scope exit did not write the resident capture back", 11 + i, heap[i]);
  }

  @Test
  public void aHostWriteInsideTheResidentScopeNeedsInvalidate() throws Exception {
    int[] heap = new int[8];
    int[] zero = new int[8];
    int[] out = new int[8];
    for (int i = 0; i < 8; i++) heap[i] = 2;
    Class<?>[] types = new Class<?>[] {int[].class, int[].class, int[].class, int.class};
    OffloadRunnable mixed = runnable("mixed", types, heap, zero, out, 8);
    Context.current()
        .resident(
            new Object[] {heap},
            scope -> {
              for (int i = 0; i < 8; i++) heap[i] = 5;
              Offloads.offload(mixed);
              for (int i = 0; i < 8; i++)
                assertEquals("an untracked host write reached the device", 2, out[i]);
              scope.upload(heap);
              Offloads.offload(mixed);
              for (int i = 0; i < 8; i++)
                assertEquals("invalidate did not upload the host write", 5, out[i]);
            });
  }

  @Test
  public void aKernelLeavesItsInputsUnchanged() throws Exception {
    IntHostArray xs = IntHostArray.ofInt(8);
    int[] out = new int[8];
    int[] heap = new int[8];
    try {
      for (int i = 0; i < 8; i++) {
        xs.set(i, 2);
        heap[i] = 10;
      }
      Class<?>[] types = new Class<?>[] {IntHostArray.class, int[].class, int[].class, int.class};
      OffloadRunnable sum = runnable("sum", types, xs, out, heap, 8);
      Context ctx = Context.current();
      Offloads.offload(sum);

      Context.Stats before = ctx.stats();
      Offloads.offload(sum);
      Context.Stats after = ctx.stats();
      assertEquals(before.launches + 1, after.launches);
      assertEquals(before.mirrorAllocations, after.mirrorAllocations);
      for (int i = 0; i < 8; i++) {
        assertEquals(12, out[i]);
        assertEquals(2, xs.getInt(i));
        assertEquals(10, heap[i]);
      }

      OffloadRunnable fill =
          runnable("fill", new Class<?>[] {IntHostArray.class, int.class, int.class}, xs, 8, 77);
      Context.Stats writeBefore = ctx.stats();
      Offloads.offload(fill);
      Context.Stats writeAfter = ctx.stats();
      assertEquals(writeBefore.launches + 1, writeAfter.launches);
      for (int i = 0; i < 8; i++) assertEquals(77 + i, xs.getInt(i));
    } finally {
      xs.close();
    }
  }

  @Test
  public void aReadOnlyCaptureAddsNoWriteBack() throws Exception {
    IntHostArray xs = IntHostArray.ofInt(8);
    int[] out = new int[8];
    int[] heap = new int[8];
    try {
      for (int i = 0; i < 8; i++) {
        xs.set(i, 2);
        heap[i] = 10;
      }
      Class<?>[] types = new Class<?>[] {IntHostArray.class, int[].class, int[].class, int.class};
      OffloadRunnable sum = runnable("sum", types, xs, out, heap, 8);
      OffloadRunnable copy =
          runnable("copy", new Class<?>[] {IntHostArray.class, int[].class, int.class}, xs, out, 8);
      Context ctx = Context.current();
      Assume.assumeTrue(
          "write-back expectations do not apply to a shared address space",
          !ctx.sharedAddressSpace());
      Offloads.offload(sum);
      Offloads.offload(copy);

      Context.Stats sumBefore = ctx.stats();
      Offloads.offload(sum);
      Context.Stats sumAfter = ctx.stats();
      Context.Stats copyBefore = ctx.stats();
      Offloads.offload(copy);
      Context.Stats copyAfter = ctx.stats();
      assertEquals(
          "a read-only captured array adds no write-back",
          copyAfter.deviceToHost - copyBefore.deviceToHost,
          sumAfter.deviceToHost - sumBefore.deviceToHost);
    } finally {
      xs.close();
    }
  }

  @Test
  public void anArrayCapturedAsInputAndOutputKeepsItsWrites() throws Exception {
    int[] xs = new int[8];
    OffloadRunnable inc =
        runnable("inc", new Class<?>[] {int[].class, int[].class, int.class}, xs, xs, 8);
    for (int round = 1; round <= 2; round++) {
      Offloads.offload(inc);
      for (int i = 0; i < 8; i++) assertEquals(round, xs[i]);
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
      Offloads.offload(left);
      for (int i = 0; i < 8; i++) assertEquals(2, out[i]);
      Offloads.offload(right);
      for (int i = 0; i < 8; i++) assertEquals(6, out[i]);
      assertEquals("one lowering per element code", 1, Launch.LOWERINGS.get() - before);
    } finally {
      first.close();
      second.close();
    }
  }

  @Test
  public void aCapturedHostArrayReachesACalleeAndALocal() throws Exception {
    IntHostArray xs = IntHostArray.ofInt(8);
    int[] out = new int[8];
    try {
      for (int i = 0; i < 8; i++) xs.set(i, 1);
      Class<?>[] types = new Class<?>[] {IntHostArray.class, int[].class, int.class};
      long launches = Context.current().stats().launches;
      Offloads.offload(runnable("viaCallee", types, xs, out, 8));
      for (int i = 0; i < 8; i++) assertEquals(5 + i, out[i]);
      for (int i = 0; i < 8; i++) xs.set(i, 1);
      Offloads.offload(runnable("viaLocal", types, xs, out, 8));
      for (int i = 0; i < 8; i++) assertEquals(1, out[i]);
      assertEquals("two launches expected", 2, Context.current().stats().launches - launches);
    } finally {
      xs.close();
    }
  }

  @Test
  public void aHostArrayMadeInsideTheLambdaIsRefused() throws Exception {
    int[] out = new int[8];
    refused(
        "factory",
        new Class<?>[] {int[].class, int.class},
        new Object[] {out, 8},
        "ofInt",
        "not supported at run time",
        "capture it instead");
  }

  @Test
  public void aHostArrayReadFromAFieldIsRefused() throws Exception {
    int[] out = new int[8];
    refused(
        "field",
        new Class<?>[] {int[].class, int.class},
        new Object[] {out, 8},
        "shared",
        "field",
        "not supported at run time");
  }

  @Test
  public void unsupportedHostArrayMethodsAreRefused() throws Exception {
    IntHostArray xs = IntHostArray.ofInt(8);
    int[] out = new int[8];
    try {
      refused(
          "length",
          new Class<?>[] {IntHostArray.class, int[].class},
          new Object[] {xs, out},
          "length",
          "not supported at run time");
      refused(
          "close",
          new Class<?>[] {IntHostArray.class, int[].class},
          new Object[] {xs, out},
          "close",
          "not supported at run time");
    } finally {
      xs.close();
    }
  }

  @Test
  public void aLongHostArrayCaptureKeepsItsWidth() throws Exception {
    LongHostArray xs = LongHostArray.ofLong(8);
    long[] out = new long[8];
    try {
      long launches = Context.current().stats().launches;
      Offloads.offload(
          runnable(
              "longs", new Class<?>[] {LongHostArray.class, long[].class, int.class}, xs, out, 8));
      for (int i = 0; i < 8; i++) assertEquals(10L + i, xs.getLong(i));
      for (int i = 0; i < 8; i++) assertEquals(10L + i, out[i]);
      assertEquals("one launch expected", 1, Context.current().stats().launches - launches);
    } finally {
      xs.close();
    }
  }

  @Test
  public void aFloatHostArrayCaptureKeepsItsWidth() throws Exception {
    FloatHostArray xs = FloatHostArray.ofFloat(8);
    float[] out = new float[8];
    try {
      long launches = Context.current().stats().launches;
      Offloads.offload(
          runnable(
              "floats",
              new Class<?>[] {FloatHostArray.class, float[].class, int.class},
              xs,
              out,
              8));
      for (int i = 0; i < 8; i++) assertEquals(2.5f + i, xs.getFloat(i), 0.0f);
      for (int i = 0; i < 8; i++) assertEquals(2.5f + i, out[i], 0.0f);
      assertEquals("one launch expected", 1, Context.current().stats().launches - launches);
    } finally {
      xs.close();
    }
  }

  @Test
  public void aDoubleHostArrayCaptureKeepsItsWidth() throws Exception {
    DoubleHostArray xs = DoubleHostArray.ofDouble(8);
    double[] out = new double[8];
    try {
      long launches = Context.current().stats().launches;
      Offloads.offload(
          runnable(
              "doubles",
              new Class<?>[] {DoubleHostArray.class, double[].class, int.class},
              xs,
              out,
              8));
      for (int i = 0; i < 8; i++) assertEquals(3.5 + i, xs.getDouble(i), 0.0);
      for (int i = 0; i < 8; i++) assertEquals(3.5 + i, out[i], 0.0);
      assertEquals("one launch expected", 1, Context.current().stats().launches - launches);
    } finally {
      xs.close();
    }
  }
}
