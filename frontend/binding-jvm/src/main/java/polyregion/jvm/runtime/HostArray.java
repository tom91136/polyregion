package polyregion.jvm.runtime;

import java.lang.ref.PhantomReference;
import java.lang.ref.Reference;
import java.lang.ref.ReferenceQueue;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import polyregion.jvm.Prim;

// page-aligned so that polyrt can guard the pages and upload again only after a host write
public class HostArray<A> implements ReflectedArray, AutoCloseable {

  private static final class State {
    final long address;
    final long bytes;
    final AtomicBoolean freed = new AtomicBoolean();

    State(long address, long bytes) {
      this.address = address;
      this.bytes = bytes;
    }

    void free() {
      if (freed.compareAndSet(false, true)) Context.hostFree(address);
    }
  }

  private static final class Pending extends PhantomReference<HostArray<?>> {
    final State state;

    Pending(HostArray<?> array, State state, ReferenceQueue<Object> queue) {
      super(array, queue);
      this.state = state;
    }
  }

  private static final ReferenceQueue<Object> PENDING = new ReferenceQueue<>();
  private static final Set<Pending> LIVE = ConcurrentHashMap.newKeySet();

  static {
    Thread cleaner =
        new Thread("polyregion-host-array-cleaner") {
          @Override
          public void run() {
            for (; ; ) {
              try {
                Reference<? extends Object> ref = PENDING.remove();
                Pending pending = (Pending) ref;
                LIVE.remove(pending);
                pending.state.free();
              } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
              }
            }
          }
        };
    cleaner.setDaemon(true);
    cleaner.start();
  }

  private static final class Buffers {
    static final Platforms PLATFORMS = Platforms.create();
  }

  private final State state;
  private final Pending pending;
  private final Context context;
  private final Prim element;
  private final int length;
  private final ByteBuffer view;

  protected HostArray(Context context, Prim element, int length) {
    if (length < 0) throw new IllegalArgumentException("Negative length: " + length);
    this.context = context;
    this.element = element;
    this.length = length;
    long bytes = (long) length * element.size;
    this.state = new State(Context.hostAlloc(bytes), bytes);
    this.pending = new Pending(this, state, PENDING);
    LIVE.add(this.pending);
    this.view =
        Buffers.PLATFORMS
            .directBufferFromPointer(state.address, bytes)
            .duplicate()
            .order(ByteOrder.nativeOrder());
  }

  public static IntHostArray ofInt(int length) {
    return new IntHostArray(Context.current(), length);
  }

  public static IntHostArray ofInt(Context context, int length) {
    return new IntHostArray(context, length);
  }

  public static LongHostArray ofLong(int length) {
    return new LongHostArray(Context.current(), length);
  }

  public static LongHostArray ofLong(Context context, int length) {
    return new LongHostArray(context, length);
  }

  public static FloatHostArray ofFloat(int length) {
    return new FloatHostArray(Context.current(), length);
  }

  public static FloatHostArray ofFloat(Context context, int length) {
    return new FloatHostArray(context, length);
  }

  public static DoubleHostArray ofDouble(int length) {
    return new DoubleHostArray(Context.current(), length);
  }

  public static DoubleHostArray ofDouble(Context context, int length) {
    return new DoubleHostArray(context, length);
  }

  @Override
  public void requireOpen() {
    if (state.freed.get()) throw new IllegalStateException("HostArray is closed");
  }

  @Override
  public long address() {
    requireOpen();
    return state.address;
  }

  public long bytes() {
    requireOpen();
    return state.bytes;
  }

  public ByteBuffer view() {
    requireOpen();
    return view.duplicate().order(ByteOrder.nativeOrder());
  }

  public boolean eager() {
    requireOpen();
    return Context.hostEager(state.address);
  }

  @Override
  public int length() {
    return length;
  }

  @Override
  public char elementCode() {
    return element.code;
  }

  @Override
  public void requireContext(Context context) {
    if (this.context != null && !this.context.equals(context))
      throw new IllegalStateException(
          "HostArray belongs to " + this.context + " but the launch uses " + context);
  }

  @SuppressWarnings("unchecked")
  public A get(int index) {
    return (A) element.get(view, offsetOf(index));
  }

  public void set(int index, A value) {
    element.put(view, offsetOf(index), value);
  }

  private int offsetOf(int index) {
    requireOpen();
    if (index < 0 || index >= length) throw new IndexOutOfBoundsException(Integer.toString(index));
    return index * element.size;
  }

  public void putAll(A[] values) {
    if (values.length > length) throw new IllegalArgumentException("Too many values");
    for (int i = 0; i < values.length; i++) set(i, values[i]);
  }

  @SuppressWarnings("unchecked")
  public A[] copyToArray() {
    Object result = java.lang.reflect.Array.newInstance(element.type, length);
    for (int i = 0; i < length; i++) java.lang.reflect.Array.set(result, i, get(i));
    return (A[]) result;
  }

  // the cleaner may run on another thread before the launch returns
  public static void reachable(Object argument) {
    if (argument instanceof ReflectedArray) Context.reachable(argument);
  }

  @Override
  public void close() {
    LIVE.remove(pending);
    pending.clear();
    state.free();
  }

  @Override
  public String toString() {
    return "HostArray[" + element.code + "](" + length + ")";
  }
}
