package polyregion.jvm.twin;

import java.lang.reflect.Array;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Function;
import java.util.function.LongConsumer;
import polyregion.jvm.runtime.Completion;
import polyregion.jvm.runtime.Context;
import polyregion.jvm.runtime.PolyregionRuntimeException;
import polyregion.jvm.runtime.Queue;

/**
 * The device image of one launch: every buffer staged through a {@link Queue}, so the pointers
 * written into structs are device pointers, and the identity maps that keep an object reachable
 * twice staged once.
 *
 * <p>Typical use: write the captures through {@link #instance} and {@link #array}, launch, then
 * {@link #settle} to copy the device state back into the host objects and {@link #close} to release
 * the buffers. Generated code that picks its own layout calls {@link #stage}, {@link #sync} and
 * {@link #host} directly and keeps its objects in {@link #bind}.
 */
public final class Marshal implements AutoCloseable {

  /** Views memory the marshal did not stage, e.g. an object the kernel allocated on the host. */
  public interface HostView {
    ByteBuffer view(long pointer, long size);
  }

  /** Device pointer of an object already resident in this context, or zero when it is copied. */
  @FunctionalInterface
  public interface ResidentPointer {
    long pointerOf(Object root);
  }

  private static final class Staged {
    final ByteBuffer buffer;
    final long pointer;

    Staged(ByteBuffer buffer, long pointer) {
      this.buffer = buffer;
      this.pointer = pointer;
    }
  }

  private interface ReadBack {
    void run();
  }

  private final Queue queue;
  private final Context context;
  private Boolean shared;
  private boolean closed;
  private final Twins twins;
  private final HostView foreign;
  private final ResidentPointer residentPointer;
  private final List<Staged> staged = new ArrayList<>();
  private final TreeMap<Long, Staged> byPointer = new TreeMap<>();
  private final IdentityHashMap<Object, Long> pointers = new IdentityHashMap<>();
  private final IdentityHashMap<Object, Long> dataPointers = new IdentityHashMap<>();
  private final Map<Long, Object> objects = new HashMap<>();
  private final IdentityHashMap<Object, ReadBack> readBacks = new IdentityHashMap<>();
  private final IdentityHashMap<Object, byte[]> snapshots = new IdentityHashMap<>();
  private final IdentityHashMap<Object, String> writing = new IdentityHashMap<>();
  private final IdentityHashMap<Object, Boolean> inlined = new IdentityHashMap<>();
  private final IdentityHashMap<Object, Map<String, Object>> children = new IdentityHashMap<>();

  public Marshal(Queue queue) {
    this(queue, queue.context(), null, null, null);
  }

  public Marshal(Queue queue, Twins twins) {
    this(queue, queue.context(), twins, null, null);
  }

  public Marshal(Queue queue, Twins twins, HostView foreign) {
    this(queue, queue.context(), twins, foreign, null);
  }

  public Marshal(Queue queue, Twins twins, HostView foreign, ResidentPointer residentPointer) {
    this(queue, queue.context(), twins, foreign, residentPointer);
  }

  private Marshal(
      Queue queue, Context context, Twins twins, HostView foreign, ResidentPointer residentPointer) {
    this.queue = queue;
    this.context = context;
    this.twins = twins;
    this.foreign = foreign;
    this.residentPointer = residentPointer;
  }

  /** A marshal whose pointers are host addresses: nothing is uploaded and no queue is involved. */
  public static Marshal inPlace(Context context, Twins twins, HostView foreign) {
    return inPlace(context, twins, foreign, null);
  }

  /** An in-place marshal that reuses device copies already held by a queue's residents. */
  public static Marshal inPlace(Context context, Twins twins, HostView foreign, ResidentPointer residentPointer) {
    Marshal m = new Marshal(null, context, twins, foreign, residentPointer);
    m.shared = Boolean.TRUE;
    return m;
  }

  public Queue queue() {
    return queue;
  }

  private boolean shared() {
    if (shared == null) shared = queue.context().sharedAddressSpace();
    return shared;
  }

  private void requireOpen() {
    if (closed) throw new IllegalStateException("This marshal is closed");
  }

  private static final class Settled implements Completion {
    private final CountDownLatch latch = new CountDownLatch(1);
    private final AtomicReference<Throwable> failure = new AtomicReference<>();

    @Override
    public void complete(Throwable failure) {
      this.failure.set(failure);
      latch.countDown();
    }

    void await() {
      try {
        latch.await();
      } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        throw new PolyregionRuntimeException("Interrupted while waiting for the device");
      }
      Throwable t = failure.get();
      if (t instanceof RuntimeException) throw (RuntimeException) t;
      if (t instanceof Error) throw (Error) t;
      if (t != null) throw new PolyregionRuntimeException(t.toString());
    }
  }

  /** A direct buffer the queue accepts: native order and never empty. */
  public static ByteBuffer allocate(int bytes) {
    return ByteBuffer.allocateDirect(Math.max(bytes, 1)).order(ByteOrder.nativeOrder());
  }

  /**
   * Uploads a finished buffer and returns the device pointer of its first byte. A device that
   * shares the host address space reads the buffer in place, so nothing is registered with the
   * queue. Must not be called from a queue completion, which cannot wait for itself.
   */
  public long stage(ByteBuffer host) {
    requireOpen();
    Queue.requireNotCompletionThread();
    if (shared()) {
      Context.recordHost(host);
      return register(host, Context.addressOf(host));
    }
    Settled settled = new Settled();
    long pointer = register(host, queue.invalidate(host, settled));
    settled.await();
    return pointer;
  }

  private long register(ByteBuffer host, long pointer) {
    Staged s = new Staged(host, pointer);
    staged.add(s);
    byPointer.put(pointer, s);
    return pointer;
  }

  /** The number of buffers staged and not yet released. */
  public int stagedBuffers() {
    return staged.size();
  }

  /** Re-uploads a buffer already staged here after it was filled on the host. */
  public void refresh(ByteBuffer host) {
    requireOpen();
    Queue.requireNotCompletionThread();
    if (shared()) return;
    Settled settled = new Settled();
    queue.invalidate(host, settled);
    settled.await();
  }

  /** Copies every staged buffer back to the host. */
  public void sync() {
    requireOpen();
    Queue.requireNotCompletionThread();
    if (shared()) return;
    for (Staged s : staged) {
      Settled settled = new Settled();
      queue.sync(s.buffer, settled);
      settled.await();
    }
  }

  /**
   * The host image of {@code size} bytes at a device pointer: a view into the staged buffer that
   * contains it, or the {@link HostView} for memory outside any.
   */
  public ByteBuffer host(long pointer, long size) {
    requireOpen();
    Map.Entry<Long, Staged> e = byPointer.floorEntry(pointer);
    if (e != null) {
      Staged s = e.getValue();
      long offset = pointer - s.pointer;
      if (offset + size <= s.buffer.capacity()) {
        ByteBuffer view = s.buffer.duplicate().order(ByteOrder.nativeOrder());
        view.position((int) offset).limit((int) (offset + size));
        return view.slice().order(ByteOrder.nativeOrder());
      }
    }
    if (foreign == null)
      throw new TwinException(
          "Device pointer 0x" + Long.toHexString(pointer) + " is not inside any staged buffer");
    return foreign.view(pointer, size);
  }

  /** Records the staged bytes of {@code root} for this launch only. */
  public byte[] snapshot(Object root, ByteBuffer buffer) {
    byte[] before = new byte[buffer.capacity()];
    ByteBuffer copy = buffer.duplicate();
    copy.clear();
    copy.get(before);
    snapshots.put(root, before);
    return before;
  }

  /** The staged bytes of {@code root} in this launch, or null when none were recorded. */
  public byte[] snapshot(Object root) {
    return snapshots.get(root);
  }

  /** The device pointer {@code root} was written at, or {@code absent}. */
  public long pointerOf(Object root, long absent) {
    Long p = pointers.get(root);
    return p == null ? absent : p;
  }

  public void bind(Object root, long pointer) {
    pointers.put(root, pointer);
  }

  /**
   * The device pointer of the elements {@code owner} holds, or {@code absent}. It is kept apart
   * from {@link #pointerOf} because a container can be staged as a struct and as its data.
   */
  public long dataPointerOf(Object owner, long absent) {
    Long p = dataPointers.get(owner);
    return p == null ? absent : p;
  }

  public void bindData(Object owner, long pointer) {
    dataPointers.put(owner, pointer);
  }

  public Twins twins() {
    if (twins == null) throw new TwinException("This marshal was created without twins");
    return twins;
  }

  /** Device pointer of a resident object, or zero when it must be copied for this launch. */
  public long residentPointer(Object root) {
    return residentPointer == null ? 0L : residentPointer.pointerOf(root);
  }

  private void enter(Object o, String where) {
    String earlier = writing.put(o, where);
    if (earlier != null)
      throw new TwinException(
          "Cyclic object graph: "
              + o.getClass().getName()
              + " is reached again through "
              + where
              + " while it is being written through "
              + earlier);
  }

  private void leave(Object o) {
    writing.remove(o);
  }

  /** Records which child object a field held when it was written, so read-back updates that one. */
  public void child(Object parent, String field, Object child) {
    Map<String, Object> m = children.get(parent);
    if (m == null) children.put(parent, m = new HashMap<>());
    m.put(field, child);
  }

  /** The child object {@code field} held when {@code parent} was written. */
  public Object child(Object parent, String field) {
    Map<String, Object> m = children.get(parent);
    Object c = m == null ? null : m.get(field);
    if (c == null)
      throw new TwinException(
          "No child was written for " + parent.getClass().getName() + "." + field);
    return c;
  }

  /**
   * Writes an object that travels by value inside its parent. Such an object has no device
   * identity of its own, so it may be written once per marshal, through one path.
   */
  public void inline(Object child, Twin twin, ByteBuffer dst, int at, String where) {
    claimInline(child, twin, where);
    enter(child, where);
    try {
      twin.write(this, child, dst, at);
    } finally {
      leave(child);
    }
  }

  /**
   * Records that {@code child} is written by value inside its parent, once per marshal. A reshape
   * twin carries a pointer to shared element storage, so several struct fields can hold its image
   * without making several copies of the elements.
   */
  public void claimInline(Object child, Twin twin, String where) {
    if (twin instanceof ReshapeTwin) return;
    if (pointers.containsKey(child) || inlined.put(child, Boolean.TRUE) != null)
      throw new TwinException(
          "Object "
              + child.getClass().getName()
              + " is reached more than once ("
              + where
              + "); a nested object travels by value and has one copy");
  }

  /** Fails when {@code root} was already written by value inside another object. */
  public void requireNotInlined(Object root) {
    if (inlined.containsKey(root))
      throw new TwinException(
          "Object " + root.getClass().getName() + " is staged on its own and also nested by value");
  }

  /** Stages the image of a captured object as a buffer of its own. */
  public long instance(Object root, String layoutName) {
    if (layoutName.isEmpty()) return instance(root);
    return stageInstance(root, twins().of(root, layoutName));
  }

  public long instance(Object root) {
    requireOpen();
    Long known = pointers.get(root);
    if (known != null) return known;
    return stageInstance(root, twins().of(root));
  }

  private long stageInstance(Object root, Twin twin) {
    requireOpen();
    Long known = pointers.get(root);
    if (known != null) return known;
    if (!(twin instanceof ReshapeTwin)) requireNotInlined(root);
    final ByteBuffer buffer = allocate(twin.layout().size);
    enter(root, "the capture of " + root.getClass().getName());
    try {
      twin.write(this, root, buffer, 0);
    } finally {
      leave(root);
    }
    Long cell = pointers.get(root);
    if (cell != null) return cell;
    long pointer = stage(buffer);
    pointers.put(root, pointer);
    objects.put(pointer, root);
    final Object target = root;
    readBacks.put(
        root,
        new ReadBack() {
          public void run() {
            twin.read(Marshal.this, target, buffer, 0);
          }
        });
    return pointer;
  }

  /**
   * Stages a captured array and returns its device pointer: primitives packed, objects as structs
   * at the layout's stride, arrays of arrays as a table of row pointers.
   */
  public long array(Object array) {
    return array(array, "a captured array", "");
  }

  /**
   * As {@link #array(Object)} for the array held by a field. {@code element} is the layout name
   * the field declares for its elements, empty when it declares none.
   */
  public long array(Object array, String where, String element) {
    requireOpen();
    Long known = pointers.get(array);
    if (known != null) return known;
    Class<?> component = array.getClass().getComponentType();
    if (component.isPrimitive()) {
      long resident = residentPointer(array);
      if (resident != 0L) {
        pointers.put(array, resident);
        return resident;
      }
    }
    enter(array, where);
    try {
      long pointer;
      if (component.isPrimitive()) pointer = primitiveArray(array, Prim.of(component));
      else if (component.isArray()) pointer = rowTable((Object[]) array, where);
      else pointer = structArray((Object[]) array, where, element);
      pointers.put(array, pointer);
      return pointer;
    } finally {
      leave(array);
    }
  }

  private long primitiveArray(final Object array, final Prim prim) {
    final ByteBuffer buffer = allocate(java.lang.reflect.Array.getLength(array) * prim.size);
    prim.writeArray(array, Prim.native0(buffer));
    long pointer = stage(buffer);
    readBacks.put(
        array,
        new ReadBack() {
          public void run() {
            prim.readArray(Prim.native0(buffer), array);
          }
        });
    return pointer;
  }

  private long rowTable(Object[] rows, String where) {
    long[] ptrs = new long[rows.length];
    for (int i = 0; i < rows.length; i++) {
      if (rows[i] == null) throw new TwinException("Row " + i + " of a captured array is null");
      ptrs[i] = array(rows[i], where + "[" + i + "]", "");
    }
    ByteBuffer buffer = allocate(ptrs.length * Long.BYTES);
    Prim.native0(buffer).asLongBuffer().put(ptrs);
    return stage(buffer);
  }

  long cells(
      Object[] rows,
      Function<Object, Twin> twinOf,
      int stride,
      String where,
      String element,
      LongConsumer publish) {
    requireOpen();
    if (stride <= 0) throw new TwinException(where + " has no layout for cell elements");
    final long size = (long) rows.length * stride;
    ByteBuffer cells = allocate(rows.length * stride);
    long base = stage(cells);
    ByteBuffer slots = allocate(rows.length * Long.BYTES);
    List<Object[]> pending = new ArrayList<>();
    for (int i = 0; i < rows.length; i++) {
      Object value = rows[i];
      if (value == null) {
        int at = pending.size() * stride;
        long cell = base + at;
        Object blank = twins().construct(this, element, cells, at);
        objects.put(cell, blank);
        slots.putLong(i * Long.BYTES, cell);
        pending.add(new Object[] {blank, at});
        continue;
      }
      Long cell = pointers.get(value);
      if (cell == null) {
        int at = pending.size() * stride;
        cell = base + at;
        pointers.put(value, cell);
        objects.put(cell, value);
        pending.add(new Object[] {value, at});
      }
      slots.putLong(i * Long.BYTES, cell);
    }
    long slotPointer = stage(slots);
    publish.accept(slotPointer);
    for (Object[] entry : pending)
      twinOf.apply(entry[0]).write(this, entry[0], cells, (Integer) entry[1]);
    refresh(cells);
    byte[] before = snapshot(rows, cells);
    for (Object[] entry : pending) {
      final Object owner = entry[0];
      final int at = (Integer) entry[1];
      final Twin twin = twinOf.apply(owner);
      readBacks.put(
          owner,
          () -> {
            ByteBuffer view = cells.duplicate();
            for (int i = 0; i < stride; i++)
              if (view.get(at + i) != before[at + i]) {
                twin.read(this, owner, host(base, size), at);
                return;
              }
          });
    }
    return slotPointer;
  }

  /** The host instance behind slot {@code i} of a cell array, null for a null slot. */
  Object cellElement(ByteBuffer slots, int i, String where) {
    long cell = slots.getLong(i * Long.BYTES);
    if (cell == 0L) return null;
    Object value = objects.get(cell);
    if (value == null)
      throw new TwinException("Slot " + i + " of " + where + " does not point at a captured element");
    return value;
  }

  private long structArray(Object[] source, String where, String element) {
    final Object[] rows = source.clone();
    Twin twin = null;
    for (Object row : rows) {
      if (row == null) throw new TwinException("Element of a captured object array is null");
      Twin t = twins().of(row.getClass());
      if (twin != null && t != twin)
        throw new TwinException("A captured object array must hold one concrete type");
      twin = t;
    }
    if (twin != null && !element.isEmpty() && !twin.layout().name.equals(element))
      throw new TwinException(
          where
              + " declares elements of layout "
              + element
              + " but holds "
              + twin.layout().name);
    final Twin elementTwin = twin;
    final int stride = twin == null ? 0 : twin.layout().size;
    if (twin != null && twin.layout().needsCells) {
      final Class<?> declared = source.getClass().getComponentType();
      if (element.isEmpty() && declared != rows[0].getClass())
        throw new TwinException(
            where
                + " is an array of "
                + declared.getName()
                + " holding "
                + rows[0].getClass().getName()
                + "; an array of mutable objects holds exactly its element type");
      long slotPointer =
          cells(
              source,
              row -> elementTwin,
              stride,
              where,
              elementTwin.layout().name,
              pointer -> {
                pointers.put(source, pointer);
                bindData(source, pointer);
              });
      readBacks.put(
          source,
          () -> {
            ByteBuffer slots = host(slotPointer, (long) source.length * Long.BYTES);
            for (int i = 0; i < source.length; i++) {
              Object value = cellElement(slots, i, where);
              if (!declared.isInstance(value))
                throw new TwinException(
                    "Slot " + i + " of " + where + " does not point at a captured element");
              Array.set(source, i, value);
            }
          });
      return slotPointer;
    }
    final ByteBuffer buffer = allocate(stride * rows.length);
    for (int i = 0; i < rows.length; i++)
      inline(rows[i], elementTwin, buffer, i * stride, where + "[" + i + "]");
    long pointer = stage(buffer);
    if (elementTwin != null)
      for (int i = 0; i < rows.length; i++)
        if (rows[i] != null) bind(rows[i], pointer + (long) i * stride);
    readBacks.put(
        source,
        new ReadBack() {
          public void run() {
            for (int i = 0; i < rows.length; i++)
              elementTwin.read(Marshal.this, rows[i], buffer, i * stride);
          }
        });
    return pointer;
  }

  /** Copies the synced device state of one staged object or array back into it. */
  public void readBack(Object target) {
    requireOpen();
    ReadBack r = readBacks.get(target);
    if (r == null) throw new TwinException("Nothing was staged for " + target.getClass().getName());
    r.run();
  }

  /**
   * Syncs every staged buffer, then copies the device state into the objects staged through {@link
   * #instance} and {@link #array}.
   */
  public void settle() {
    sync();
    for (ReadBack r : new ArrayList<>(readBacks.values())) r.run();
  }

  /** Releases every staged buffer, also after a failed launch. The marshal cannot be used afterwards. */
  @Override
  public void close() {
    closed = true;
    RuntimeException failure = null;
    if (!staged.isEmpty())
      for (Staged s : staged)
        try {
          if (shared()) context.releaseHost(s.buffer);
          else queue.release(s.buffer);
        } catch (RuntimeException e) {
          if (failure == null) failure = e;
          else failure.addSuppressed(e);
        }
    staged.clear();
    byPointer.clear();
    pointers.clear();
    dataPointers.clear();
    objects.clear();
    readBacks.clear();
    snapshots.clear();
    writing.clear();
    inlined.clear();
    children.clear();
    if (failure != null) throw failure;
  }
}
