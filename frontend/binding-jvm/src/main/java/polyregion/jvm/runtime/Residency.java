package polyregion.jvm.runtime;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;

// host writes after upload() are not tracked: they reach the device only through another upload()
// completions run in settling order on one residency thread and must not wait for another
// completion
public final class Residency implements AutoCloseable {

  public static final class Stats {
    public final long uploads, downloads, releases, stagedIn, stagedOut;

    Stats(long uploads, long downloads, long releases, long stagedIn, long stagedOut) {
      this.uploads = uploads;
      this.downloads = downloads;
      this.releases = releases;
      this.stagedIn = stagedIn;
      this.stagedOut = stagedOut;
    }

    @Override
    public String toString() {
      return "Stats{uploads="
          + uploads
          + ", downloads="
          + downloads
          + ", releases="
          + releases
          + ", stagedIn="
          + stagedIn
          + ", stagedOut="
          + stagedOut
          + '}';
    }
  }

  // the write-back on exit overwrites host writes made inside the scope
  public static final class Scope {
    private final Residency residency;

    private Scope(Residency residency) {
      this.residency = residency;
    }

    public long pointer(Object resident) {
      long pointer = residency.devicePointer(resident);
      if (pointer == 0) throw new IllegalArgumentException("Not resident: " + resident);
      return pointer;
    }

    public void upload(Object... residents) {
      for (Object resident : residents) {
        ByteBuffer buffer = residency.stagingOf(resident);
        if (resident != buffer) {
          residency.encode(resident, buffer);
          residency.stagedIn.incrementAndGet();
        }
        residency.await(done -> residency.start(buffer, true, done, false));
      }
    }

    public void download(Object... residents) {
      for (Object resident : residents) {
        ByteBuffer buffer = residency.stagingOf(resident);
        residency.await(done -> residency.start(buffer, false, done, false));
        if (resident != buffer) {
          residency.decode(buffer, resident);
          residency.stagedOut.incrementAndGet();
        }
      }
    }
  }

  private static final class Entry {
    final ByteBuffer region;
    final long bytes;
    final long pointer;
    final boolean shared;
    int pending;

    Entry(ByteBuffer region, long bytes, long pointer, boolean shared) {
      this.region = region;
      this.bytes = bytes;
      this.pointer = pointer;
      this.shared = shared;
    }
  }

  private static final class Owned {
    final Object resident;
    final ByteBuffer buffer;
    boolean uploaded;

    Owned(Object resident, ByteBuffer buffer) {
      this.resident = resident;
      this.buffer = buffer;
    }
  }

  interface Hook {
    void at(String point);
  }

  static volatile Hook hook = point -> {};

  private static final IdentityHashMap<ByteBuffer, Residency> OWNERS = new IdentityHashMap<>();

  private static final class CompletionThread extends Thread {
    CompletionThread(Runnable task) {
      super(task, "polyregion-residency");
      setDaemon(true);
    }
  }

  private final Context context;
  private final Object lock = new Object();
  private final IdentityHashMap<ByteBuffer, Entry> entries = new IdentityHashMap<>();
  private final IdentityHashMap<Object, ByteBuffer> staging = new IdentityHashMap<>();
  private final ThreadPoolExecutor completions;
  private final AtomicLong uploads = new AtomicLong();
  private final AtomicLong downloads = new AtomicLong();
  private final AtomicLong releases = new AtomicLong();
  private final AtomicLong stagedIn = new AtomicLong();
  private final AtomicLong stagedOut = new AtomicLong();

  Residency(Context context) {
    this.context = context;
    this.completions =
        new ThreadPoolExecutor(
            1, 1, 5, TimeUnit.SECONDS, new LinkedBlockingQueue<>(), CompletionThread::new);
    this.completions.allowCoreThreadTimeOut(true);
  }

  private static void requireDirect(ByteBuffer buffer) {
    Objects.requireNonNull(buffer, "buffer");
    if (!buffer.isDirect()) throw new IllegalArgumentException("Expected a direct buffer");
    if (!buffer.hasRemaining()) throw new IllegalArgumentException("Expected a non-empty buffer");
  }

  private Entry entryOf(ByteBuffer buffer) {
    synchronized (lock) {
      Entry entry = entries.get(buffer);
      if (entry == null) throw new IllegalArgumentException("Not resident: " + buffer);
      return entry;
    }
  }

  private ByteBuffer stagingOf(Object resident) {
    synchronized (lock) {
      ByteBuffer buffer =
          resident instanceof ByteBuffer ? (ByteBuffer) resident : staging.get(resident);
      if (buffer == null || !entries.containsKey(buffer))
        throw new IllegalArgumentException("Not resident: " + resident);
      return buffer;
    }
  }

  private Entry acquire(ByteBuffer host, boolean upload) {
    synchronized (lock) {
      Entry found = entries.get(host);
      if (found != null) {
        hook.at("acquire.found");
        found.pending++;
        return found;
      }
    }
    if (!upload) throw new IllegalArgumentException("Not resident: " + host);
    requireUnowned(host);
    context.requireOpen();
    hook.at("allocate");
    ByteBuffer region = host.slice();
    long bytes = region.capacity();
    boolean shared = context.sharedAddressSpace();
    Entry fresh =
        new Entry(
            region, bytes, shared ? Context.addressOf(region) : context.malloc(bytes), shared);
    Entry winner = null;
    synchronized (OWNERS) {
      Residency owner = OWNERS.get(host);
      if (owner == null || owner == this)
        synchronized (lock) {
          winner = entries.get(host);
          if (winner == null) {
            OWNERS.put(host, this);
            entries.put(host, fresh);
            winner = fresh;
          }
          winner.pending++;
        }
    }
    if (winner != fresh && !shared) context.freeRaw(fresh.pointer);
    if (winner == null)
      throw new IllegalArgumentException("Already resident on another context: " + host);
    return winner;
  }

  private void requireUnowned(ByteBuffer host) {
    Residency owner = ownerOf(host);
    if (owner != null && owner != this)
      throw new IllegalArgumentException("Already resident on another context: " + host);
  }

  private Entry register(ByteBuffer host) {
    Entry entry = acquire(host, true);
    settle(entry);
    return entry;
  }

  private void settle(Entry entry) {
    synchronized (lock) {
      entry.pending--;
      lock.notifyAll();
    }
  }

  static void report(Throwable failure) {
    Thread thread = Thread.currentThread();
    thread.getUncaughtExceptionHandler().uncaughtException(thread, failure);
  }

  void dispatch(Completion cb, Throwable failure) {
    completions.execute(
        () -> {
          try {
            cb.complete(failure);
          } catch (Throwable t) {
            report(t);
          }
        });
  }

  public static void requireNotCompletionThread() {
    if (Thread.currentThread() instanceof CompletionThread)
      throw new IllegalStateException(
          "Cannot wait on the residency from one of its completions: the wait would block the"
              + " thread that runs it");
  }

  private long start(ByteBuffer host, boolean upload, Completion cb, boolean dispatched) {
    Completion settled = dispatched ? failure -> dispatch(cb, failure) : cb;
    Entry entry;
    try {
      entry = acquire(host, upload);
    } catch (PolyregionRuntimeException e) {
      settled.complete(e);
      return 0;
    }
    (upload ? uploads : downloads).incrementAndGet();
    Completion done =
        failure -> {
          settle(entry);
          hook.at("settled");
          settled.complete(failure);
        };
    hook.at("copy.begin");
    if (entry.shared) done.complete(null);
    else
      try {
        if (upload) context.copyToDeviceDirect(entry.region, entry.pointer, entry.bytes, done);
        else context.copyFromDeviceDirect(entry.pointer, entry.region, entry.bytes, done);
      } catch (RuntimeException e) {
        done.complete(e);
      }
    hook.at("copy.end");
    return entry.pointer;
  }

  private void await(java.util.function.Consumer<Completion> start) {
    Settled settled = new Settled();
    start.accept(settled);
    settled.await();
  }

  public static final class Settled implements Completion {
    private final CountDownLatch latch = new CountDownLatch(1);
    private final AtomicReference<Throwable> failure = new AtomicReference<>();

    @Override
    public void complete(Throwable failure) {
      this.failure.set(failure);
      latch.countDown();
    }

    public void await() {
      try {
        latch.await();
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        throw new PolyregionRuntimeException("Interrupted while waiting for the device");
      }
      rethrow(failure.get());
    }
  }

  private static void rethrow(Throwable failure) {
    if (failure == null) return;
    if (failure instanceof RuntimeException) throw (RuntimeException) failure;
    if (failure instanceof Error) throw (Error) failure;
    throw new PolyregionRuntimeException(failure.toString());
  }

  public long upload(ByteBuffer host, Completion cb) {
    Objects.requireNonNull(cb, "cb");
    requireDirect(host);
    return start(host, true, cb, true);
  }

  public void download(ByteBuffer host, Completion cb) {
    Objects.requireNonNull(cb, "cb");
    requireDirect(host);
    entryOf(host);
    start(host, false, cb, true);
  }

  public void release(ByteBuffer host) {
    requireDirect(host);
    Entry entry;
    synchronized (lock) {
      entry = entries.get(host);
      if (entry == null) throw new IllegalArgumentException("Not resident: " + host);
      while (entry.pending > 0) {
        try {
          lock.wait();
        } catch (InterruptedException e) {
          Thread.currentThread().interrupt();
          throw new PolyregionRuntimeException("Interrupted while waiting for the device");
        }
      }
      if (entries.get(host) != entry) throw new IllegalArgumentException("Not resident: " + host);
      entries.remove(host);
      staging.values().removeIf(b -> b == host);
    }
    synchronized (OWNERS) {
      OWNERS.remove(host);
    }
    releases.incrementAndGet();
    if (!entry.shared) context.freeRaw(entry.pointer);
  }

  private ByteBuffer[] residentsOf(ByteBuffer[] hosts) {
    synchronized (lock) {
      return hosts.length == 0 ? entries.keySet().toArray(new ByteBuffer[0]) : hosts;
    }
  }

  private void all(boolean upload, Completion cb, ByteBuffer[] hosts) {
    Objects.requireNonNull(cb, "cb");
    ByteBuffer[] targets = residentsOf(hosts);
    for (ByteBuffer host : targets) {
      requireDirect(host);
      if (!upload) entryOf(host);
    }
    if (targets.length == 0) {
      dispatch(cb, null);
      return;
    }
    AtomicInteger remaining = new AtomicInteger(targets.length);
    AtomicReference<Throwable> first = new AtomicReference<>();
    Completion each =
        failure -> {
          if (failure != null) first.compareAndSet(null, failure);
          if (remaining.decrementAndGet() == 0) cb.complete(first.get());
        };
    for (ByteBuffer host : targets) start(host, upload, each, true);
  }

  public void uploadAll(Completion cb, ByteBuffer... hosts) {
    all(true, cb, hosts);
  }

  public void downloadAll(Completion cb, ByteBuffer... hosts) {
    all(false, cb, hosts);
  }

  public void releaseAll(ByteBuffer... hosts) {
    for (ByteBuffer host : residentsOf(hosts)) release(host);
  }

  public static Residency ownerOf(ByteBuffer buffer) {
    synchronized (OWNERS) {
      return OWNERS.get(buffer);
    }
  }

  public Context context() {
    return context;
  }

  public long devicePointer(Object resident) {
    synchronized (lock) {
      ByteBuffer buffer =
          resident instanceof ByteBuffer ? (ByteBuffer) resident : staging.get(resident);
      Entry entry = buffer == null ? null : entries.get(buffer);
      return entry == null ? 0 : entry.pointer;
    }
  }

  public Stats stats() {
    return new Stats(
        uploads.get(), downloads.get(), releases.get(), stagedIn.get(), stagedOut.get());
  }

  private static int elementSize(Object array) {
    if (array instanceof byte[]) return 1;
    if (array instanceof short[]) return Short.BYTES;
    if (array instanceof char[]) return Character.BYTES;
    if (array instanceof int[]) return Integer.BYTES;
    if (array instanceof long[]) return Long.BYTES;
    if (array instanceof float[]) return Float.BYTES;
    if (array instanceof double[]) return Double.BYTES;
    throw new IllegalArgumentException(
        "Expected a direct buffer or an array of a primitive type other than boolean, got "
            + array);
  }

  private static int length(Object array) {
    return java.lang.reflect.Array.getLength(array);
  }

  private void encode(Object array, ByteBuffer target) {
    ByteBuffer view = target.duplicate().order(ByteOrder.nativeOrder());
    if (array instanceof byte[]) view.put((byte[]) array);
    else if (array instanceof short[]) view.asShortBuffer().put((short[]) array);
    else if (array instanceof char[]) view.asCharBuffer().put((char[]) array);
    else if (array instanceof int[]) view.asIntBuffer().put((int[]) array);
    else if (array instanceof long[]) view.asLongBuffer().put((long[]) array);
    else if (array instanceof float[]) view.asFloatBuffer().put((float[]) array);
    else view.asDoubleBuffer().put((double[]) array);
  }

  private void decode(ByteBuffer source, Object array) {
    ByteBuffer view = source.duplicate().order(ByteOrder.nativeOrder());
    if (array instanceof byte[]) view.get((byte[]) array);
    else if (array instanceof short[]) view.asShortBuffer().get((short[]) array);
    else if (array instanceof char[]) view.asCharBuffer().get((char[]) array);
    else if (array instanceof int[]) view.asIntBuffer().get((int[]) array);
    else if (array instanceof long[]) view.asLongBuffer().get((long[]) array);
    else if (array instanceof float[]) view.asFloatBuffer().get((float[]) array);
    else view.asDoubleBuffer().get((double[]) array);
  }

  private void enter(Object[] residents, List<Owned> owned) {
    for (Object resident : residents) {
      Objects.requireNonNull(resident, "resident");
      boolean known;
      synchronized (lock) {
        known =
            resident instanceof ByteBuffer
                ? entries.containsKey(resident)
                : staging.containsKey(resident);
      }
      if (known) continue;
      ByteBuffer buffer;
      if (resident instanceof ByteBuffer) {
        buffer = (ByteBuffer) resident;
        requireDirect(buffer);
      } else {
        int bytes = Math.multiplyExact(elementSize(resident), length(resident));
        if (bytes == 0) throw new IllegalArgumentException("Expected a non-empty array");
        buffer = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder());
        encode(resident, buffer);
        stagedIn.incrementAndGet();
      }
      register(buffer);
      Owned entry = new Owned(resident, buffer);
      owned.add(entry);
      if (resident != buffer)
        synchronized (lock) {
          staging.put(resident, buffer);
        }
      await(done -> start(buffer, true, done, false));
      entry.uploaded = true;
    }
  }

  private Throwable leave(List<Owned> owned) {
    Throwable failure = null;
    for (Owned entry : owned) {
      try {
        if (entry.uploaded) {
          await(done -> start(entry.buffer, false, done, false));
          if (entry.resident != entry.buffer) {
            decode(entry.buffer, entry.resident);
            stagedOut.incrementAndGet();
          }
        }
      } catch (Throwable t) {
        if (failure == null) failure = t;
        else failure.addSuppressed(t);
      }
      try {
        release(entry.buffer);
      } catch (Throwable t) {
        if (failure == null) failure = t;
        else failure.addSuppressed(t);
      }
    }
    return failure;
  }

  public <R> R resident(Object[] residents, Function<Scope, R> body) {
    Objects.requireNonNull(body, "body");
    List<Owned> owned = new ArrayList<>();
    R result = null;
    Throwable failure = null;
    try {
      enter(residents, owned);
      result = body.apply(new Scope(this));
    } catch (Throwable t) {
      failure = t;
    }
    Throwable exit = leave(owned);
    if (failure != null) {
      if (exit != null) failure.addSuppressed(exit);
      rethrow(failure);
    }
    rethrow(exit);
    return result;
  }

  @Override
  public void close() {
    releaseAll();
  }
}
