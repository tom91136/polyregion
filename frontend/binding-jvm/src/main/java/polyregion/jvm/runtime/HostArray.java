package polyregion.jvm.runtime;

import java.lang.ref.PhantomReference;
import java.lang.ref.Reference;
import java.lang.ref.ReferenceQueue;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * A primitive array whose storage is page-aligned host memory registered with polyrt.
 *
 * <p>A launch that captures one of these passes the host address through polyrt's mirror, so the first
 * launch uploads it, later launches find it resident, and host writes between launches are uploaded
 * again. On platforms without atomic page publication the block is eager: the mirror copies it on
 * every launch instead of relying on a fault. The logical length is exact; the allocation is rounded
 * up to whole pages.
 */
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
    Thread cleaner = new Thread("polyregion-host-array-cleaner") {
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
  private final char code;
  private final int length;
  private final ByteBuffer view;

  protected HostArray(Context context, char code, int length) {
    if (length < 0) throw new IllegalArgumentException("Negative length: " + length);
    this.context = context;
    this.code = code;
    this.length = length;
    long bytes = (long) length * elementBytes(code);
    this.state = new State(Context.hostAlloc(bytes), bytes);
    this.pending = new Pending(this, state, PENDING);
    LIVE.add(this.pending);
    this.view =
        Buffers.PLATFORMS
            .directBufferFromPointer(state.address, bytes)
            .duplicate()
            .order(ByteOrder.nativeOrder());
  }

  private static int elementBytes(char code) {
    switch (code) {
      case 'B':
      case 'Z':
        return 1;
      case 'S':
      case 'C':
        return 2;
      case 'I':
      case 'F':
        return 4;
      case 'J':
      case 'D':
        return 8;
      default:
        throw new IllegalArgumentException("Unsupported element code: " + code);
    }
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

  /** The exact logical size in bytes; the mapping is rounded up and has a trailing page. */
  public long bytes() {
    requireOpen();
    return state.bytes;
  }

  /** A native-order view of the whole logical block, for collection wrappers on the host. */
  public ByteBuffer view() {
    requireOpen();
    return view.duplicate().order(ByteOrder.nativeOrder());
  }

  /** True where residency uses eager copies instead of guarded pages. */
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
    return code;
  }

  @Override
  public void requireContext(Context context) {
    if (this.context != null && !this.context.equals(context))
      throw new IllegalStateException(
          "HostArray belongs to " + this.context + " but the launch uses " + context);
  }

  @SuppressWarnings("unchecked")
  public A get(int index) {
    requireOpen();
    if (index < 0 || index >= length) throw new IndexOutOfBoundsException(Integer.toString(index));
    switch (code) {
      case 'I':
        return (A) (Integer) view.getInt(index * 4);
      case 'J':
        return (A) (Long) view.getLong(index * 8);
      case 'F':
        return (A) (Float) view.getFloat(index * 4);
      case 'D':
        return (A) (Double) view.getDouble(index * 8);
      case 'S':
        return (A) (Short) view.getShort(index * 2);
      case 'C':
        return (A) (Character) view.getChar(index * 2);
      case 'B':
        return (A) (Byte) view.get(index);
      case 'Z':
        return (A) (Boolean) (view.get(index) != 0);
      default:
        throw new AssertionError(code);
    }
  }

  public void set(int index, A value) {
    requireOpen();
    if (index < 0 || index >= length) throw new IndexOutOfBoundsException(Integer.toString(index));
    switch (code) {
      case 'I':
        view.putInt(index * 4, (Integer) value);
        break;
      case 'J':
        view.putLong(index * 8, (Long) value);
        break;
      case 'F':
        view.putFloat(index * 4, (Float) value);
        break;
      case 'D':
        view.putDouble(index * 8, (Double) value);
        break;
      case 'S':
        view.putShort(index * 2, (Short) value);
        break;
      case 'C':
        view.putChar(index * 2, (Character) value);
        break;
      case 'B':
        view.put(index, (Byte) value);
        break;
      case 'Z':
        view.put(index, (byte) ((Boolean) value ? 1 : 0));
        break;
      default:
        throw new AssertionError(code);
    }
  }

  public void putAll(A[] values) {
    if (values.length > length) throw new IllegalArgumentException("Too many values");
    for (int i = 0; i < values.length; i++) set(i, values[i]);
  }

  @SuppressWarnings("unchecked")
  public A[] copyToArray() {
    Object result = java.lang.reflect.Array.newInstance(arrayComponent(), length);
    for (int i = 0; i < length; i++) java.lang.reflect.Array.set(result, i, get(i));
    return (A[]) result;
  }

  private Class<?> arrayComponent() {
    switch (code) {
      case 'I':
        return int.class;
      case 'J':
        return long.class;
      case 'F':
        return float.class;
      case 'D':
        return double.class;
      case 'S':
        return short.class;
      case 'C':
        return char.class;
      case 'B':
        return byte.class;
      case 'Z':
        return boolean.class;
      default:
        throw new AssertionError(code);
    }
  }

  /** Keeps an argument alive until the launch has returned; the cleaner may run on another thread. */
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
    return "HostArray[" + code + "](" + length + ")";
  }
}
