package polyregion.jvm.twin;

import java.nio.ByteBuffer;

/**
 * A twin that walks the layout and reaches every field through {@link FieldAccess}. The field names and
 * types are checked against the class when the twin is created, so a class that has drifted from the layout
 * fails there rather than corrupting data. A field generated code cannot reach, such as a field exposed only
 * through a method, has no reflective stand-in: the frontend must emit a twin for it or refuse the capture.
 *
 * <p>A primitive field the kernel may change cannot be {@code final} on the host. A layout marks the fields
 * it never reads back as read-only.
 */
public final class ReflectiveTwin extends Twin {

  private final Layout layout;
  private final Twins twins;
  private final FieldAccess[] access;
  private final Prim[] prims;

  private final boolean writable;

  public ReflectiveTwin(Layout layout, Class<?> type, Twins twins) {
    this(layout, type, twins, false);
  }

  /** A twin that may fill final fields of an object it just constructed. */
  public ReflectiveTwin(Layout layout, Class<?> type, Twins twins, boolean writable) {
    this.layout = layout;
    this.twins = twins;
    this.writable = writable;
    Layout.Field[] fields = layout.fields;
    access = new FieldAccess[fields.length];
    prims = new Prim[fields.length];
    for (int i = 0; i < fields.length; i++) {
      Layout.Field f = fields[i];
      access[i] = FieldAccess.of(type, f.name, f.descriptor);
      Class<?> t = access[i].field.getType();
      String label = layout.name + "." + f.name;
      switch (f.kind) {
        case PRIM:
          prims[i] = Prim.of(t);
          if (prims[i] == null || prims[i].size != f.size)
            throw new TwinException(
                "Field " + label + " is " + f.size + " bytes in the layout but " + t.getName() + " on the host");
          if (!writable && !f.readOnly && access[i].isFinal())
            throw new TwinException(
                "Field "
                    + label
                    + " is final on the host but the layout reads it back; mark it read-only in the layout");
          break;
        case ARRAY:
          if (!t.isArray())
            throw new TwinException(
                "Field " + label + " is an array in the layout but " + t.getName() + " on the host");
          checkElement(label, t, f.element);
          break;
        case STRUCT:
          if (t.isPrimitive() || t.isArray())
            throw new TwinException(
                "Field " + label + " is an object in the layout but " + t.getName() + " on the host");
          break;
      }
    }
  }

  private void checkElement(String label, Class<?> arrayType, String element) {
    if (element.isEmpty()) return;
    Class<?> c = arrayType;
    while (c.isArray()) c = c.getComponentType();
    if (c.isPrimitive() || c == Object.class) return;
    Layout declared = twins.find(c.getName());
    if (declared != null && !declared.name.equals(element))
      throw new TwinException(
          "Field "
              + label
              + " declares elements of layout "
              + element
              + " but the host holds "
              + c.getName()
              + ", which has layout "
              + declared.name);
  }

  @Override
  public Layout layout() {
    return layout;
  }

  @Override
  public void write(Marshal m, Object root, ByteBuffer dst, int at) {
    Layout.Field[] fields = layout.fields;
    for (int i = 0; i < fields.length; i++) {
      Layout.Field f = fields[i];
      int where = at + f.offset;
      Object value = access[i].get(root);
      String label = layout.name + "." + f.name;
      switch (f.kind) {
        case PRIM:
          prims[i].put(dst, where, value);
          break;
        case ARRAY:
          dst.putLong(where, value == null ? 0L : m.array(value, label, f.element));
          break;
        case STRUCT:
          Twin nested = twins.nested(layout, f, value);
          m.child(root, f.name, value);
          m.inline(value, nested, dst, where, label);
          break;
      }
    }
    if (layout.tagOffset >= 0)
      dst.putInt(at + layout.tagOffset, twins.tagOf(root.getClass().getName(), layout.tag));
  }

  @Override
  public void read(Marshal m, Object root, ByteBuffer src, int at) {
    Layout.Field[] fields = layout.fields;
    for (int i = 0; i < fields.length; i++) {
      Layout.Field f = fields[i];
      int where = at + f.offset;
      switch (f.kind) {
        case PRIM:
          if (writable || !f.readOnly) access[i].set(root, prims[i].get(src, where));
          break;
        case STRUCT:
          Object child = m.child(root, f.name);
          twins.nested(layout, f, child).read(m, child, src, where);
          break;
        case ARRAY:
          break;
      }
    }
  }
}
