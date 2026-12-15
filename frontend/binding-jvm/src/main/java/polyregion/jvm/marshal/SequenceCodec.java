package polyregion.jvm.marshal;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import polyregion.jvm.Prim;

// result holders start with null elements, which are constructed before the device image is copied
// in
public final class SequenceCodec extends Codec {

  private static final class Iterators {
    final Method hasNext;
    final Method next;

    Iterators(Class<?> type) {
      hasNext = accessible(find(type, "hasNext"));
      next = accessible(find(type, "next"));
    }
  }

  // text and immutable collections have no update, so they are only ever written to the device; a
  // linked list is walked once through its iterator, never indexed
  private static final class Accessors {
    final Method length;
    final Method charAt;
    final Method iterator;
    final Method update;
    final Class<?> valueType;

    Accessors(Class<?> type) {
      boolean text = CharSequence.class.isAssignableFrom(type);
      length = accessible(find(type, "length"));
      charAt = text ? accessible(find(type, "charAt", int.class)) : null;
      iterator = text ? null : accessible(find(type, "iterator"));
      Method found = text ? null : lookup(type, "update", int.class, null);
      update = found == null ? null : accessible(found);
      valueType = found == null ? null : found.getParameterTypes()[1];
    }
  }

  private final TypeLayout layout;
  private final Codecs codecs;
  private final TypeLayout.Field lengthField;
  private final TypeLayout.Field dataField;
  private final Prim elementPrim;
  private final int elementSize;
  private final boolean unitElements;
  private final ConcurrentMap<Class<?>, Accessors> accessors = new ConcurrentHashMap<>();
  private final ConcurrentMap<Class<?>, Iterators> iterators = new ConcurrentHashMap<>();

  public SequenceCodec(TypeLayout layout, Codecs codecs) {
    this.layout = layout;
    this.codecs = codecs;
    TypeLayout.Field[] fields =
        layout
            .sequenceFields()
            .orElseThrow(
                () ->
                    new MarshalException(
                        "TypeLayout " + layout.name + " has no length_/data fields fields"));
    this.lengthField = fields[0];
    this.dataField = fields[1];
    TypeLayout.Field data = dataField;
    Prim prim = null;
    if (data.descriptor.startsWith("[") && data.descriptor.length() == 2)
      prim = Prim.of(data.descriptor.charAt(1));
    this.elementPrim = prim;
    int size = prim == null ? 0 : prim.size;
    if (prim == null && !data.element.isEmpty()) {
      TypeLayout element = codecs.layout(data.element);
      if (element != null) size = element.size;
    }
    this.unitElements = size <= 0;
    this.elementSize = unitElements ? 1 : size;
  }

  @Override
  public TypeLayout layout() {
    return layout;
  }

  public boolean accepts(Object element) {
    if (elementPrim != null) return Prim.ofBoxed(element.getClass()) == elementPrim;
    TypeLayout elementLayout = codecs.layout(dataField.element);
    if (elementLayout.className.isEmpty()) return true;
    try {
      Class<?> declared =
          Class.forName(
              elementLayout.className, false, Thread.currentThread().getContextClassLoader());
      return declared.isInstance(element);
    } catch (ClassNotFoundException e) {
      return elementLayout.className.equals(element.getClass().getName());
    }
  }

  private boolean cellElements() {
    if (unitElements || elementPrim != null) return false;
    return codecs.layout(dataField.element).needsCells;
  }

  private static Method accessible(Method m) {
    m.setAccessible(true);
    return m;
  }

  private static Method find(Class<?> type, String name, Class<?>... params) {
    Method m = lookup(type, name, params);
    if (m == null)
      throw new MarshalException("Class " + type.getName() + " has no " + name + " method");
    return m;
  }

  private static Method lookup(Class<?> type, String name, Class<?>... params) {
    for (Class<?> c = type; c != null; c = c.getSuperclass())
      for (Method m : c.getDeclaredMethods()) {
        if (m.isBridge() || m.isSynthetic() || !m.getName().equals(name)) continue;
        Class<?>[] declared = m.getParameterTypes();
        if (declared.length != params.length) continue;
        boolean exact = true;
        for (int i = 0; i < params.length; i++)
          if (params[i] != null && !declared[i].equals(params[i])) exact = false;
        if (exact) return m;
      }
    return null;
  }

  private static Object call(Method m, Object root, Object... args) {
    try {
      return m.invoke(root, args);
    } catch (IllegalAccessException | InvocationTargetException e) {
      throw new MarshalException("Cannot call " + m + " on " + root.getClass().getName(), e);
    }
  }

  private Object[] elements(Object root, Accessors a, int n) {
    Object[] rows = new Object[n];
    if (a.charAt != null) {
      for (int i = 0; i < n; i++) rows[i] = call(a.charAt, root, i);
      return rows;
    }
    Object iterator = call(a.iterator, root);
    Iterators it = iterators.computeIfAbsent(iterator.getClass(), Iterators::new);
    for (int i = 0; i < n; i++) {
      if (!(boolean) call(it.hasNext, iterator))
        throw new MarshalException(
            "Collection " + root.getClass().getName() + " ended before " + n);
      rows[i] = call(it.next, iterator);
    }
    return rows;
  }

  private static Object coerce(Object value, Class<?> type) {
    if (value == null || type.isInstance(value)) return value;
    if (Prim.of(type) != null) return value;
    throw new MarshalException(
        "Cannot pass " + value.getClass().getName() + " to " + type.getName());
  }

  private static boolean unchanged(ByteBuffer src, int offset, byte[] before, int base, int size) {
    for (int i = 0; i < size; i++) if (src.get(offset + i) != before[base + i]) return false;
    return true;
  }

  @Override
  public void write(Marshal m, Object root, ByteBuffer dst, int at) {
    Accessors a = accessors.computeIfAbsent(root.getClass(), Accessors::new);
    int n = ((Number) call(a.length, root)).intValue();
    dst.putInt(at + lengthField.offset, n);
    long resident = m.residentPointer(root);
    if (resident != 0L) {
      dst.putLong(at + dataField.offset, resident);
      return;
    }
    long known = m.dataPointerOf(root, -1L);
    if (known != -1L) {
      dst.putLong(at + dataField.offset, known);
      return;
    }
    Object[] rows = unitElements ? null : elements(root, a, n);
    if (cellElements()) {
      long pointer =
          m.cells(
              rows,
              value -> codecs.of(value, dataField.element),
              elementSize,
              layout.name + ".data",
              dataField.element,
              data -> m.bindData(root, data));
      dst.putLong(at + dataField.offset, pointer);
      return;
    }
    ByteBuffer elements = Marshal.allocate(n * elementSize);
    if (!unitElements)
      for (int i = 0; i < n; i++) {
        Object value = rows[i];
        if (value == null) continue;
        if (elementPrim != null) elementPrim.put(elements, i * elementSize, value);
        else
          m.inline(
              value,
              codecs.of(value, dataField.element),
              elements,
              i * elementSize,
              layout.name + ".data[" + i + "]");
      }
    if (!unitElements && elementPrim == null && a.update != null) m.snapshot(root, elements);
    long pointer = m.stage(elements);
    m.bindData(root, pointer);
    dst.putLong(at + dataField.offset, pointer);
    if (!unitElements && elementPrim == null)
      for (int i = 0; i < n; i++)
        if (rows[i] != null) m.bind(rows[i], pointer + (long) i * elementSize);
  }

  @Override
  public void read(Marshal m, Object root, ByteBuffer src, int at) {
    int n = src.getInt(at + lengthField.offset);
    long pointer = src.getLong(at + dataField.offset);
    if (unitElements || pointer == 0L || n == 0 || m.residentPointer(root) != 0L) return;
    Accessors a = accessors.computeIfAbsent(root.getClass(), Accessors::new);
    if (a.update == null) return;
    if (elementPrim != null) {
      ByteBuffer elements = m.host(pointer, (long) n * elementSize);
      for (int i = 0; i < n; i++) {
        Object value = elementPrim.get(elements, i * elementSize);
        if (value != null) call(a.update, root, i, coerce(value, a.valueType));
      }
      return;
    }
    Object[] current = elements(root, a, n);
    if (cellElements()) {
      ByteBuffer slots = m.host(pointer, (long) n * Long.BYTES);
      for (int i = 0; i < n; i++) {
        Object value = m.cellElement(slots, i, layout.name + ".data");
        if (value != null && value != current[i])
          call(a.update, root, i, coerce(value, a.valueType));
      }
      return;
    }
    TypeLayout declared = dataField.element.isEmpty() ? null : codecs.layout(dataField.element);
    boolean dispatchRoot = declared != null && declared.tagOffset >= 0 && declared.tag < 0;
    ByteBuffer elements = m.host(pointer, (long) n * elementSize);
    byte[] before = m.snapshot(root);
    for (int i = 0; i < n; i++) {
      int offset = i * elementSize;
      if (current[i] != null
          && before != null
          && unchanged(elements, offset, before, offset, elementSize)) continue;
      Object value;
      if (dispatchRoot) {
        value = current[i];
        if (value == null) value = m.codecs().construct(m, dataField.element, elements, offset);
        else codecs.of(value, dataField.element).read(m, value, elements, offset);
      } else value = m.codecs().construct(m, dataField.element, elements, offset);
      if (value != null && value != current[i]) call(a.update, root, i, coerce(value, a.valueType));
    }
  }
}
