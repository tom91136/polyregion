package polyregion.jvm.runtime;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.lang.ref.Reference;
import java.nio.ByteBuffer;
import java.nio.file.Paths;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;
import java.util.function.Function;
import polyregion.jvm.Loader;
import polyregion.jvm.NativeLibrary;

@SuppressWarnings("unused")
public final class Context implements AutoCloseable {

  static native int platformCount0();

  static native long[] platformInfo0(int platform);

  static native String platformName0(int platform);

  static native long[] deviceInfo0(int platform, int device);

  static native String deviceName0(int platform, int device);

  static native long create0(int platform, int device);

  static native void destroy0(long context);

  static native long current0();

  static native long malloc0(long context, long bytes);

  static native void free0(long context, long pointer);

  static native void copyToDevice0(long context, ByteBuffer src, long dst, long bytes);

  static native void copyFromDevice0(long context, long src, ByteBuffer dst, long bytes);

  static native void copyToDeviceAsync0(
      long context, ByteBuffer src, long dst, long bytes, Runnable completion);

  static native void copyFromDeviceAsync0(
      long context, long src, ByteBuffer dst, long bytes, Runnable completion);

  static native long address0(ByteBuffer buffer);

  static native void recordHost0(long address, long bytes);

  static native void releaseHost0(long context, long address);

  static native long hostAlloc0(long bytes);

  static native void hostFree0(long address);

  static native boolean hostEager0(long address);

  static native void prepareHost0(long context, long address, long bytes);

  static native void readHost0(long context, long address);

  static native boolean sharedAddressSpace0(long context);

  static native long[] stats0(long context);

  static native boolean libjsigLoaded0();

  static native int select0(
      long context,
      String[] imageNames,
      byte[] imageTargets,
      String[][] imageFeatures,
      byte[][] images);

  static native void launch0(
      long context,
      String[] imageNames,
      byte[] imageTargets,
      String[][] imageFeatures,
      byte[][] images,
      String moduleName,
      String kernel,
      byte[] argTypes,
      byte[] argData,
      long[] dims);

  static native void launchMarshalled0(
      long context,
      String[] imageNames,
      byte[] imageTargets,
      String[][] imageFeatures,
      byte[][] images,
      String moduleName,
      String kernel,
      byte[] argTypes,
      byte[] argData,
      long[] dims,
      String layouts,
      String captureLayout,
      int captureIndex,
      java.nio.ByteBuffer captureBuffer);

  static native void loadHostProgram0(String name, byte[] image);

  static native boolean hostProgramLoaded0(String name);

  static native void callHost0(
      long context,
      String[] imageNames,
      byte[] imageTargets,
      String[][] imageFeatures,
      byte[][] images,
      String programName,
      String entry,
      byte[] argTypes,
      byte[] argData);

  private static final class Library {
    static final NativeLibrary INSTANCE = load();

    private static NativeLibrary load() {
      Loader.touch();
      String name = System.mapLibraryName("polyrt-JNI");
      return NativeLibrary.load(
          Loader.searchAndCopyResourceIfNeeded(name, Paths.get("."))
              .orElseThrow(() -> new RuntimeException("Cannot find library: " + name))
              .toAbsolutePath()
              .toString());
    }
  }

  public static final class Stats {
    public final long launches, hostToDevice, deviceToHost, remoteMallocs, remoteAllocations;
    public final long mirrorAllocations, hostReleaseWaits, hostBlocks, hostRecords, hostForgets, hostToDeviceBytes;

    Stats(
        long launches,
        long hostToDevice,
        long deviceToHost,
        long remoteMallocs,
        long remoteAllocations,
        long mirrorAllocations,
        long hostReleaseWaits,
        long hostBlocks,
        long hostRecords,
        long hostForgets,
        long hostToDeviceBytes) {
      this.launches = launches;
      this.hostToDevice = hostToDevice;
      this.deviceToHost = deviceToHost;
      this.remoteMallocs = remoteMallocs;
      this.remoteAllocations = remoteAllocations;
      this.mirrorAllocations = mirrorAllocations;
      this.hostReleaseWaits = hostReleaseWaits;
      this.hostBlocks = hostBlocks;
      this.hostRecords = hostRecords;
      this.hostForgets = hostForgets;
      this.hostToDeviceBytes = hostToDeviceBytes;
    }
  }

  private static final class Fence {
    static final MethodHandle HANDLE = lookup();
    static volatile Object last;

    private static MethodHandle lookup() {
      try {
        return MethodHandles.lookup()
            .findStatic(
                Reference.class, "reachabilityFence", MethodType.methodType(void.class, Object.class));
      } catch (ReflectiveOperationException e) {
        return null;
      }
    }
  }

  // Reference.reachabilityFence is JDK 9+, and this class loads on JDK 8
  public static void reachable(Object o) {
    if (Fence.HANDLE == null) {
      Fence.last = o;
      return;
    }
    try {
      Fence.HANDLE.invokeExact(o);
    } catch (Throwable t) {
      throw new AssertionError(t);
    }
  }

  private static void ensureLoaded() {
    if (Library.INSTANCE == null) throw new AssertionError();
  }

  private static volatile Context current;

  private final long handle;
  private final boolean owned;
  private final AtomicBoolean closed = new AtomicBoolean();
  private final Queue queue = new Queue(this);

  private Context(long handle, boolean owned) {
    this.handle = handle;
    this.owned = owned;
  }

  public static boolean libjsigLoaded() {
    ensureLoaded();
    return libjsigLoaded0();
  }

  public static PlatformInfo[] platforms() {
    ensureLoaded();
    PlatformInfo[] platforms = new PlatformInfo[platformCount0()];
    for (int p = 0; p < platforms.length; ++p) {
      long[] info = platformInfo0(p);
      DeviceInfo[] devices = new DeviceInfo[(int) info[2]];
      for (int d = 0; d < devices.length; ++d) {
        long[] device = deviceInfo0(p, d);
        devices[d] =
            new DeviceInfo(
                p,
                d,
                (int) device[0],
                (int) device[1],
                (int) device[2],
                (int) device[3],
                (int) device[4],
                (int) device[5],
                device[6] != 0,
                device[7],
                device[8],
                device[9],
                deviceName0(p, d));
      }
      platforms[p] = new PlatformInfo(p, (int) info[0], (int) info[1], platformName0(p), devices);
    }
    return platforms;
  }

  public static Context create(int platform, int device) {
    ensureLoaded();
    return new Context(create0(platform, device), true);
  }

  public static Context create(DeviceInfo device) {
    return create(device.platform, device.index);
  }

  public static Context current() {
    ensureLoaded();
    Context context = current;
    if (context == null)
      synchronized (Context.class) {
        context = current;
        if (context == null) {
          long handle = current0();
          if (handle == 0) throw new PolyregionRuntimeException("The default context has no device");
          current = context = new Context(handle, false);
        }
      }
    return context;
  }

  public static long addressOf(ByteBuffer buffer) {
    ensureLoaded();
    return address0(buffer);
  }

  /**
   * Makes a host buffer known to the runtime, which sizes what a capture points at by the buffers
   * recorded here. A launch on the default context that passes a host pointer needs it recorded.
   */
  public static void recordHost(ByteBuffer buffer) {
    ensureLoaded();
    recordHost0(address0(buffer), buffer.capacity());
  }

  static long hostAlloc(long bytes) {
    ensureLoaded();
    return hostAlloc0(bytes);
  }

  static void hostFree(long address) {
    ensureLoaded();
    hostFree0(address);
  }

  static boolean hostEager(long address) {
    ensureLoaded();
    return hostEager0(address);
  }

  /** Opens a reflected host block for host access and drops the launch's mirror visit set. */
  public void prepareHost(long address, long bytes) {
    requireOpen();
    prepareHost0(handle, address, bytes);
  }

  /** Marks a reflected host block Stale after a launch that may have written it. */
  public void readHost(long address) {
    requireOpen();
    readHost0(handle, address);
  }

  /** Waits for this context's device work, then forgets one recording of {@link #recordHost}. */
  public void releaseHost(ByteBuffer buffer) {
    ensureLoaded();
    requireOpen();
    releaseHost0(handle, address0(buffer));
  }

  void requireOpen() {
    if (closed.get()) throw new PolyregionRuntimeException("Context " + handle + " is closed");
  }

  public long malloc(long bytes) {
    requireOpen();
    return malloc0(handle, bytes);
  }

  void freeRaw(long pointer) {
    free0(handle, pointer);
  }

  public void free(long pointer) {
    requireOpen();
    free0(handle, pointer);
  }

  public void copyToDevice(ByteBuffer src, long dst, long bytes) {
    requireOpen();
    copyToDevice0(handle, src.slice(), dst, bytes);
  }

  public void copyFromDevice(long src, ByteBuffer dst, long bytes) {
    requireOpen();
    copyFromDevice0(handle, src, dst.slice(), bytes);
  }

  void copyToDeviceDirect(ByteBuffer src, long dst, long bytes, Completion cb) {
    requireOpen();
    ByteBuffer region = src.slice();
    copyToDeviceAsync0(
        handle,
        region,
        dst,
        bytes,
        () -> {
          try {
            Queue.hook.at("copy.completing");
            cb.complete(null);
          } finally {
            reachable(region);
          }
        });
  }

  void copyFromDeviceDirect(long src, ByteBuffer dst, long bytes, Completion cb) {
    requireOpen();
    ByteBuffer region = dst.slice();
    copyFromDeviceAsync0(
        handle,
        src,
        region,
        bytes,
        () -> {
          try {
            Queue.hook.at("copy.completing");
            cb.complete(null);
          } finally {
            reachable(region);
          }
        });
  }

  /** The completion runs once on the queue's completion thread, never on a driver thread. */
  public void copyToDevice(ByteBuffer src, long dst, long bytes, Completion cb) {
    Objects.requireNonNull(cb, "cb");
    ByteBuffer keep = src;
    copyToDeviceDirect(
        src,
        dst,
        bytes,
        failure -> {
          queue.dispatch(cb, failure);
          reachable(keep);
        });
  }

  public void copyFromDevice(long src, ByteBuffer dst, long bytes, Completion cb) {
    Objects.requireNonNull(cb, "cb");
    ByteBuffer keep = dst;
    copyFromDeviceDirect(
        src,
        dst,
        bytes,
        failure -> {
          queue.dispatch(cb, failure);
          reachable(keep);
        });
  }

  public boolean sharedAddressSpace() {
    requireOpen();
    return sharedAddressSpace0(handle);
  }

  public Queue queue() {
    return queue;
  }

  public <R> R residentValue(Object[] residents, Function<Queue.Scope, R> body) {
    return queue.resident(residents, body);
  }

  public void resident(Object[] residents, Consumer<Queue.Scope> body) {
    queue.resident(
        residents,
        scope -> {
          body.accept(scope);
          return null;
        });
  }

  public Stats stats() {
    requireOpen();
    long[] values = stats0(handle);
    return new Stats(
        values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7], values[8], values[9], values[10]);
  }

  /**
   * Loads the first image the device accepts.
   *
   * @return the index of the loaded image, or the negated {@link LoadOutcome} value of the most
   *     severe refusal when no image loads
   */
  public int select(ModuleImage[] images) {
    requireOpen();
    return select0(
        handle,
        ModuleImage.names(images),
        ModuleImage.targets(images),
        ModuleImage.features(images),
        ModuleImage.bytes(images));
  }

  public void launch(
      ModuleImage[] images,
      String moduleName,
      String kernel,
      byte[] argTypes,
      byte[] argData,
      Policy policy) {
    requireOpen();
    Objects.requireNonNull(policy);
    Dim3 local = policy.local;
    long[] dims = {
      policy.global.x,
      policy.global.y,
      policy.global.z,
      local == null ? 0 : local.x,
      local == null ? 0 : local.y,
      local == null ? 0 : local.z,
      policy.localMemoryBytes
    };
    launch0(
        handle,
        ModuleImage.names(images),
        ModuleImage.targets(images),
        ModuleImage.features(images),
        ModuleImage.bytes(images),
        moduleName,
        kernel,
        argTypes,
        argData,
        dims);
  }

  /** Launch an entry whose capture is staged by polyrt's arena marshaller. */
  public void launchMarshalled(
      ModuleImage[] images,
      String moduleName,
      String kernel,
      byte[] argTypes,
      byte[] argData,
      Policy policy,
      String layouts,
      String captureLayout,
      int captureIndex,
      java.nio.ByteBuffer captureBuffer) {
    requireOpen();
    Objects.requireNonNull(policy);
    Dim3 local = policy.local;
    long[] dims = {
      policy.global.x,
      policy.global.y,
      policy.global.z,
      local == null ? 0 : local.x,
      local == null ? 0 : local.y,
      local == null ? 0 : local.z,
      policy.localMemoryBytes
    };
    launchMarshalled0(
        handle,
        ModuleImage.names(images),
        ModuleImage.targets(images),
        ModuleImage.features(images),
        ModuleImage.bytes(images),
        moduleName,
        kernel,
        argTypes,
        argData,
        dims,
        layouts,
        captureLayout,
        captureIndex,
        captureBuffer);
  }

  public static void loadHostProgram(String name, byte[] image) {
    ensureLoaded();
    loadHostProgram0(name, image);
  }

  public static boolean hostProgramLoaded(String name) {
    ensureLoaded();
    return hostProgramLoaded0(name);
  }

  public void callHost(
      ModuleImage[] images, String programName, String entry, byte[] argTypes, byte[] argData) {
    requireOpen();
    callHost0(
        handle,
        ModuleImage.names(images),
        ModuleImage.targets(images),
        ModuleImage.features(images),
        ModuleImage.bytes(images),
        programName,
        entry,
        argTypes,
        argData);
  }

  @Override
  public void close() {
    if (owned && closed.compareAndSet(false, true)) {
      try {
        queue.close();
      } finally {
        destroy0(handle);
      }
    }
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) return true;
    if (o == null || getClass() != o.getClass()) return false;
    return handle == ((Context) o).handle;
  }

  @Override
  public int hashCode() {
    return Long.hashCode(handle);
  }

  @Override
  public String toString() {
    return "Context{handle=" + handle + ", owned=" + owned + '}';
  }
}
