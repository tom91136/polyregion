package polyregion.jvm.twin;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;

/**
 * A twin for a host collection whose device image is a stable {@code {length, data}} struct. Elements
 * come from {@code length()}, {@code iterator()} and {@code update(int, T)}, so one layout serves {@code
 * Buffer}, {@code ListBuffer} and {@code ArrayBuffer}. Result holders start with null elements; those are
 * built through the shared construct step before the device image is copied in.
 */
public final class ReshapeTwin extends Twin {

  private static final class Iterators {
    final Method hasNext;
    final Method next;

    Iterators(Class<?> type) {
      hasNext = accessible(find(type, "hasNext"));
      next = accessible(find(type, "next"));
    }
  }

  private static final class Accessors {
    final Method length;
    final Method apply;
    final Method update;
    final Method iterator;
    final Class<?> valueType;

    Accessors(Class<?> type) {
      length = accessible(find(type, "length"));
      apply = accessible(find(type, "apply", int.class));
      update = accessible(find(type, "update", int.class, null));
      valueType = update.getParameterTypes()[1];
      iterator = accessible(find(type, "iterator"));
    }
  }

  private final Layout layout;
  private final Twins twins;
  private final Layout.Field lengthField;
  private final Layout.Field dataField;
  private final Prim elementPrim;
  private final int elementSize;
  private final boolean unitElements;
  private final ConcurrentMap<Class<?>, Accessors> accessors = new ConcurrentHashMap<>();
  private final ConcurrentMap<Class<?>, Iterators> iterators = new ConcurrentHashMap<>();

  public ReshapeTwin(Layout layout, Twins twins) {
    this.layout = layout;
    this.twins = twins;
    Layout.Field length = null;
    Layout.Field data = null;
    for (Layout.Field f : layout.fields) {
      if (f.name.equals("length_")) length = f;
      if (f.name.equals("data")) data = f;
    }
    if (length == null || data == null)
      throw new TwinException("Layout " + layout.name + " has no length_/data reshape fields");
    this.lengthField = length;
    this.dataField = data;
    Prim prim = null;
    if (data.descriptor.startsWith("[") && data.descriptor.length() == 2)
      prim = Prim.ofDescriptor(data.descriptor.substring(1));
    this.elementPrim = prim;
    int size = prim == null ? 0 : prim.size;
    if (prim == null && !data.element.isEmpty()) {
      Layout element = twins.layout(data.element);
      if (element != null) size = element.size;
    }
    this.unitElements = size <= 0;
    this.elementSize = unitElements ? 1 : size;
  }

  @Override
  public Layout layout() {
    return layout;
  }

  /** Whether this layout's element representation fits {@code element}. */
  public boolean accepts(Object element) {
    if (elementPrim != null) return Prim.of(element.getClass()) == elementPrim;
    Layout elementLayout = twins.layout(dataField.element);
    if (elementLayout.className.isEmpty()) return true;
    try {
      Class<?> declared =
          Class.forName(elementLayout.className, false, Thread.currentThread().getContextClassLoader());
      return declared.isInstance(element);
    } catch (ClassNotFoundException e) {
      return elementLayout.className.equals(element.getClass().getName());
    }
  }

  private boolean cellElements() {
    if (unitElements || elementPrim != null) return false;
    return twins.layout(dataField.element).needsCells;
  }

  private static Method accessible(Method m) {
    m.setAccessible(true);
    return m;
  }

  private static Method find(Class<?> type, String name, Class<?>... params) {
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
    throw new TwinException("Class " + type.getName() + " has no " + name + " method");
  }

  private static Object call(Method m, Object root, Object... args) {
    try {
      return m.invoke(root, args);
    } catch (IllegalAccessException | InvocationTargetException e) {
      throw new TwinException("Cannot call " + m + " on " + root.getClass().getName(), e);
    }
  }

  private Object[] elements(Object root, Accessors a, int n) {
    Object iterator = call(a.iterator, root);
    Iterators it = iterators.computeIfAbsent(iterator.getClass(), Iterators::new);
    Object[] rows = new Object[n];
    for (int i = 0; i < n; i++) {
      if (!(boolean) call(it.hasNext, iterator))
        throw new TwinException("Collection " + root.getClass().getName() + " ended before " + n);
      rows[i] = call(it.next, iterator);
    }
    return rows;
  }

  private static Object coerce(Object value, Class<?> type) {
    if (value == null || type.isInstance(value)) return value;
    if (Prim.of(type) != null) return value;
    throw new TwinException("Cannot pass " + value.getClass().getName() + " to " + type.getName());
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
    Object[] rows = !unitElements && elementPrim == null ? elements(root, a, n) : null;
    if (cellElements()) {
      long pointer =
          m.cells(
              rows,
              value -> twins.of(value, dataField.element),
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
        Object value = elementPrim != null ? call(a.apply, root, i) : rows[i];
        if (value == null) continue;
        if (elementPrim != null) elementPrim.put(elements, i * elementSize, value);
        else
          m.inline(
              value,
              twins.of(value, dataField.element),
              elements,
              i * elementSize,
              layout.name + ".data[" + i + "]");
      }
    if (!unitElements && elementPrim == null) m.snapshot(root, elements);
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
        if (value != null && value != current[i]) call(a.update, root, i, coerce(value, a.valueType));
      }
      return;
    }
    Layout declared = dataField.element.isEmpty() ? null : twins.layout(dataField.element);
    boolean dispatchRoot = declared != null && declared.tagOffset >= 0 && declared.tag < 0;
    ByteBuffer elements = m.host(pointer, (long) n * elementSize);
    byte[] before = m.snapshot(root);
    for (int i = 0; i < n; i++) {
      int offset = i * elementSize;
      if (current[i] != null && before != null && unchanged(elements, offset, before, offset, elementSize))
        continue;
      Object value;
      if (dispatchRoot) {
        value = current[i];
        if (value == null) value = m.twins().construct(m, dataField.element, elements, offset);
        else twins.of(value, dataField.element).read(m, value, elements, offset);
      } else value = m.twins().construct(m, dataField.element, elements, offset);
      if (value != null && value != current[i]) call(a.update, root, i, coerce(value, a.valueType));
    }
  }
}
