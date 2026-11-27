package polyregion.jvm.twin;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;

/**
 * A twin for a host collection whose device image is a stable {@code {length, data}} struct. Elements
 * come from {@code length()}, {@code apply(int)} and {@code update(int, T)}, so one layout serves
 * {@code Buffer}, {@code ListBuffer} and {@code ArrayBuffer}. Result holders start with null
 * elements; those are built through the shared construct step before the device image is copied in.
 */
public final class ReshapeTwin extends Twin {

  private final Layout layout;
  private final Twins twins;
  private final Layout.Field lengthField;
  private final Layout.Field dataField;
  private final Prim elementPrim;
  private final int elementSize;
  private final boolean unitElements;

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
      m.setAccessible(true);
      return m.invoke(root, args);
    } catch (IllegalAccessException | InvocationTargetException e) {
      throw new TwinException("Cannot call " + m + " on " + root.getClass().getName(), e);
    }
  }

  private static Object coerce(Object value, Class<?> type) {
    if (value == null || type.isInstance(value)) return value;
    if (Prim.of(type) != null) return value;
    throw new TwinException("Cannot pass " + value.getClass().getName() + " to " + type.getName());
  }

  @Override
  public void write(Marshal m, Object root, ByteBuffer dst, int at) {
    Method length = find(root.getClass(), "length");
    Method apply = find(root.getClass(), "apply", int.class);
    int n = ((Number) call(length, root)).intValue();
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
    if (cellElements()) {
      Object[] rows = new Object[n];
      for (int i = 0; i < n; i++) rows[i] = call(apply, root, i);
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
        Object value = call(apply, root, i);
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
    long pointer = m.stage(elements);
    m.bindData(root, pointer);
    dst.putLong(at + dataField.offset, pointer);
    if (!unitElements && elementPrim == null)
      for (int i = 0; i < n; i++) {
        Object value = call(apply, root, i);
        if (value != null) m.bind(value, pointer + (long) i * elementSize);
      }
  }

  @Override
  public void read(Marshal m, Object root, ByteBuffer src, int at) {
    int n = src.getInt(at + lengthField.offset);
    long pointer = src.getLong(at + dataField.offset);
    if (unitElements || pointer == 0L || n == 0 || m.residentPointer(root) != 0L) return;
    Method apply = find(root.getClass(), "apply", int.class);
    Method update = find(root.getClass(), "update", int.class, null);
    Class<?> valueType = update.getParameterTypes()[1];
    if (cellElements()) {
      ByteBuffer slots = m.host(pointer, (long) n * Long.BYTES);
      for (int i = 0; i < n; i++) {
        Object value = m.cellElement(slots, i, layout.name + ".data");
        if (value != null) call(update, root, i, coerce(value, valueType));
      }
      return;
    }
    Layout declared = elementPrim == null && !dataField.element.isEmpty() ? twins.layout(dataField.element) : null;
    boolean dispatchRoot = declared != null && declared.tagOffset >= 0 && declared.tag < 0;
    ByteBuffer elements = m.host(pointer, (long) n * elementSize);
    for (int i = 0; i < n; i++) {
      int offset = i * elementSize;
      Object value;
      if (elementPrim != null) value = elementPrim.get(elements, offset);
      else if (dispatchRoot) {
        value = call(apply, root, i);
        if (value == null) value = m.twins().construct(m, dataField.element, elements, offset);
        else twins.of(value, dataField.element).read(m, value, elements, offset);
      } else value = m.twins().construct(m, dataField.element, elements, offset);
      if (value != null) call(update, root, i, coerce(value, valueType));
    }
  }
}
