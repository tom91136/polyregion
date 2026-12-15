package polyregion.jvm.marshal;

import java.lang.reflect.Array;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.Function;
import java.util.function.LongConsumer;
import polyregion.jvm.Prim;
import polyregion.jvm.runtime.Context;
import polyregion.jvm.runtime.Residency;

public final class Marshal implements AutoCloseable {

  public interface HostView {
    ByteBuffer view(long pointer, long size);
  }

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

  private final Residency residency;
  private final Context context;
  private Boolean shared;
  private boolean closed;
  private final Codecs codecs;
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

  public Marshal(Residency residency) {
    this(residency, residency.context(), null, null, null);
  }

  public Marshal(Residency residency, Codecs codecs) {
    this(residency, residency.context(), codecs, null, null);
  }

  public Marshal(Residency residency, Codecs codecs, HostView foreign) {
    this(residency, residency.context(), codecs, foreign, null);
  }

  public Marshal(
      Residency residency, Codecs codecs, HostView foreign, ResidentPointer residentPointer) {
    this(residency, residency.context(), codecs, foreign, residentPointer);
  }

  private Marshal(
      Residency residency,
      Context context,
      Codecs codecs,
      HostView foreign,
      ResidentPointer residentPointer) {
    this.residency = residency;
    this.context = context;
    this.codecs = codecs;
    this.foreign = foreign;
    this.residentPointer = residentPointer;
  }

  public static Marshal inPlace(Context context, Codecs codecs, HostView foreign) {
    return inPlace(context, codecs, foreign, null);
  }

  public static Marshal inPlace(
      Context context, Codecs codecs, HostView foreign, ResidentPointer residentPointer) {
    Marshal m = new Marshal(null, context, codecs, foreign, residentPointer);
    m.shared = Boolean.TRUE;
    return m;
  }

  public Residency residency() {
    return residency;
  }

  private boolean shared() {
    if (shared == null) shared = residency.context().sharedAddressSpace();
    return shared;
  }

  private void requireOpen() {
    if (closed) throw new IllegalStateException("This marshal is closed");
  }

  public static ByteBuffer allocate(int bytes) {
    return ByteBuffer.allocateDirect(Math.max(bytes, 1)).order(ByteOrder.nativeOrder());
  }

  // a residency completion cannot wait for itself, so it must not stage
  public long stage(ByteBuffer host) {
    requireOpen();
    Residency.requireNotCompletionThread();
    if (shared()) {
      Context.recordHost(host);
      return register(host, Context.addressOf(host));
    }
    Residency.Settled settled = new Residency.Settled();
    long pointer = register(host, residency.upload(host, settled));
    settled.await();
    return pointer;
  }

  private long register(ByteBuffer host, long pointer) {
    Staged s = new Staged(host, pointer);
    staged.add(s);
    byPointer.put(pointer, s);
    return pointer;
  }

  public int stagedBuffers() {
    return staged.size();
  }

  public void refresh(ByteBuffer host) {
    requireOpen();
    Residency.requireNotCompletionThread();
    if (shared()) return;
    Residency.Settled settled = new Residency.Settled();
    residency.upload(host, settled);
    settled.await();
  }

  public void sync() {
    requireOpen();
    Residency.requireNotCompletionThread();
    if (shared() || staged.isEmpty()) return;
    Residency.Settled settled = new Residency.Settled();
    residency.downloadAll(settled, staged.stream().map(s -> s.buffer).toArray(ByteBuffer[]::new));
    settled.await();
  }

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
      throw new MarshalException(
          "Device pointer 0x" + Long.toHexString(pointer) + " is not inside any staged buffer");
    return foreign.view(pointer, size);
  }

  public byte[] snapshot(Object root, ByteBuffer buffer) {
    byte[] before = new byte[buffer.capacity()];
    ByteBuffer copy = buffer.duplicate();
    copy.clear();
    copy.get(before);
    snapshots.put(root, before);
    return before;
  }

  public byte[] snapshot(Object root) {
    return snapshots.get(root);
  }

  public long pointerOf(Object root, long absent) {
    Long p = pointers.get(root);
    return p == null ? absent : p;
  }

  public void bind(Object root, long pointer) {
    pointers.put(root, pointer);
  }

  // a container can be staged both as a struct and as its data, hence a second map
  public long dataPointerOf(Object owner, long absent) {
    Long p = dataPointers.get(owner);
    return p == null ? absent : p;
  }

  public void bindData(Object owner, long pointer) {
    dataPointers.put(owner, pointer);
  }

  public Codecs codecs() {
    if (codecs == null) throw new MarshalException("This marshal was created without codecs");
    return codecs;
  }

  public long residentPointer(Object root) {
    return residentPointer == null ? 0L : residentPointer.pointerOf(root);
  }

  private void enter(Object o, String where) {
    String earlier = writing.put(o, where);
    if (earlier != null)
      throw new MarshalException(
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

  public void child(Object parent, String field, Object child) {
    Map<String, Object> m = children.get(parent);
    if (m == null) children.put(parent, m = new HashMap<>());
    m.put(field, child);
  }

  public Object child(Object parent, String field) {
    Map<String, Object> m = children.get(parent);
    Object c = m == null ? null : m.get(field);
    if (c == null)
      throw new MarshalException(
          "No child was written for " + parent.getClass().getName() + "." + field);
    return c;
  }

  // a by-value object has no device identity, so it is written once per marshal
  public void inline(Object child, Codec codec, ByteBuffer dst, int at, String where) {
    claimInline(child, codec, where);
    enter(child, where);
    try {
      codec.write(this, child, dst, at);
    } finally {
      leave(child);
    }
  }

  // a sequence image only points at shared element storage and an Option is immutable, so several
  // fields can hold one
  public void claimInline(Object child, Codec codec, String where) {
    if (codec instanceof SequenceCodec || codec instanceof OptionCodec) return;
    if (pointers.containsKey(child) || inlined.put(child, Boolean.TRUE) != null)
      throw new MarshalException(
          "Object "
              + child.getClass().getName()
              + " is reached more than once ("
              + where
              + "); a nested object travels by value and has one copy");
  }

  public void requireNotInlined(Object root) {
    if (inlined.containsKey(root))
      throw new MarshalException(
          "Object " + root.getClass().getName() + " is staged on its own and also nested by value");
  }

  // a subclass is staged padded to the declared class, which the device reads in full
  public long instance(Object root, String layoutName) {
    if (layoutName.isEmpty()) return instance(root);
    Codec codec = codecs().of(root, layoutName);
    TypeLayout declared = codecs().find(layoutName);
    return stageInstance(
        root, codec, Math.max(codec.layout().size, declared == null ? 0 : declared.size));
  }

  public long instance(Object root) {
    requireOpen();
    Long known = pointers.get(root);
    if (known != null) return known;
    Codec codec = codecs().of(root);
    return stageInstance(root, codec, codec.layout().size);
  }

  private long stageInstance(Object root, Codec codec, int size) {
    requireOpen();
    Long known = pointers.get(root);
    if (known != null) return known;
    if (!(codec instanceof SequenceCodec)) requireNotInlined(root);
    final ByteBuffer buffer = allocate(size);
    enter(root, "the capture of " + root.getClass().getName());
    try {
      codec.write(this, root, buffer, 0);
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
            codec.read(Marshal.this, target, buffer, 0);
          }
        });
    return pointer;
  }

  public long array(Object array) {
    return array(array, "a captured array", "");
  }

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

  private static ByteBuffer nativeOrder(ByteBuffer b) {
    return b.duplicate().order(ByteOrder.nativeOrder());
  }

  private long primitiveArray(final Object array, final Prim prim) {
    final ByteBuffer buffer = allocate(java.lang.reflect.Array.getLength(array) * prim.size);
    prim.writeArray(array, nativeOrder(buffer));
    long pointer = stage(buffer);
    readBacks.put(
        array,
        new ReadBack() {
          public void run() {
            prim.readArray(nativeOrder(buffer), array);
          }
        });
    return pointer;
  }

  private long rowTable(Object[] rows, String where) {
    long[] ptrs = new long[rows.length];
    for (int i = 0; i < rows.length; i++) {
      if (rows[i] == null) throw new MarshalException("Row " + i + " of a captured array is null");
      ptrs[i] = array(rows[i], where + "[" + i + "]", "");
    }
    ByteBuffer buffer = allocate(ptrs.length * Long.BYTES);
    nativeOrder(buffer).asLongBuffer().put(ptrs);
    return stage(buffer);
  }

  long cells(
      Object[] rows,
      Function<Object, Codec> codecOf,
      int stride,
      String where,
      String element,
      LongConsumer publish) {
    requireOpen();
    if (stride <= 0) throw new MarshalException(where + " has no layout for cell elements");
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
        Object blank = codecs().construct(this, element, cells, at);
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
      codecOf.apply(entry[0]).write(this, entry[0], cells, (Integer) entry[1]);
    refresh(cells);
    byte[] before = snapshot(rows, cells);
    for (Object[] entry : pending) {
      final Object owner = entry[0];
      final int at = (Integer) entry[1];
      final Codec codec = codecOf.apply(owner);
      readBacks.put(
          owner,
          () -> {
            ByteBuffer view = cells.duplicate();
            for (int i = 0; i < stride; i++)
              if (view.get(at + i) != before[at + i]) {
                codec.read(this, owner, host(base, size), at);
                return;
              }
          });
    }
    return slotPointer;
  }

  Object cellElement(ByteBuffer slots, int i, String where) {
    long cell = slots.getLong(i * Long.BYTES);
    if (cell == 0L) return null;
    Object value = objects.get(cell);
    if (value == null)
      throw new MarshalException(
          "Slot " + i + " of " + where + " does not point at a captured element");
    return value;
  }

  private long structArray(Object[] source, String where, String element) {
    final Object[] rows = source.clone();
    Codec codec = null;
    for (Object row : rows) {
      if (row == null) throw new MarshalException("Element of a captured object array is null");
      Codec t = codecs().of(row.getClass());
      if (codec != null && t != codec)
        throw new MarshalException("A captured object array must hold one concrete type");
      codec = t;
    }
    if (codec != null && !element.isEmpty() && !codec.layout().name.equals(element))
      throw new MarshalException(
          where + " declares elements of layout " + element + " but holds " + codec.layout().name);
    final Codec elementCodec = codec;
    final int stride = codec == null ? 0 : codec.layout().size;
    if (codec != null && codec.layout().needsCells) {
      final Class<?> declared = source.getClass().getComponentType();
      if (element.isEmpty() && declared != rows[0].getClass())
        throw new MarshalException(
            where
                + " is an array of "
                + declared.getName()
                + " holding "
                + rows[0].getClass().getName()
                + "; an array of mutable objects holds exactly its element type");
      long slotPointer =
          cells(
              source,
              row -> elementCodec,
              stride,
              where,
              elementCodec.layout().name,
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
                throw new MarshalException(
                    "Slot " + i + " of " + where + " does not point at a captured element");
              Array.set(source, i, value);
            }
          });
      return slotPointer;
    }
    final ByteBuffer buffer = allocate(stride * rows.length);
    for (int i = 0; i < rows.length; i++)
      inline(rows[i], elementCodec, buffer, i * stride, where + "[" + i + "]");
    long pointer = stage(buffer);
    if (elementCodec != null)
      for (int i = 0; i < rows.length; i++)
        if (rows[i] != null) bind(rows[i], pointer + (long) i * stride);
    readBacks.put(
        source,
        new ReadBack() {
          public void run() {
            for (int i = 0; i < rows.length; i++)
              elementCodec.read(Marshal.this, rows[i], buffer, i * stride);
          }
        });
    return pointer;
  }

  public void readBack(Object target) {
    requireOpen();
    ReadBack r = readBacks.get(target);
    if (r == null)
      throw new MarshalException("Nothing was staged for " + target.getClass().getName());
    r.run();
  }

  public void settle() {
    sync();
    for (ReadBack r : new ArrayList<>(readBacks.values())) r.run();
  }

  @Override
  public void close() {
    closed = true;
    RuntimeException failure = null;
    if (!staged.isEmpty())
      for (Staged s : staged)
        try {
          if (shared()) context.releaseHost(s.buffer);
          else residency.release(s.buffer);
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
