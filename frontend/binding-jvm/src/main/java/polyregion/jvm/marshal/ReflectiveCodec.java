package polyregion.jvm.marshal;

import java.nio.ByteBuffer;
import polyregion.jvm.Prim;

public final class ReflectiveCodec extends Codec {

  private final TypeLayout layout;
  private final Codecs codecs;
  private final FieldAccess[] access;
  private final Prim[] prims;
  private final boolean[] single;

  private final boolean writable;

  public ReflectiveCodec(TypeLayout layout, Class<?> type, Codecs codecs) {
    this(layout, type, codecs, false);
  }

  public ReflectiveCodec(TypeLayout layout, Class<?> type, Codecs codecs, boolean writable) {
    this.layout = layout;
    this.codecs = codecs;
    this.writable = writable;
    TypeLayout.Field[] fields = layout.fields;
    access = new FieldAccess[fields.length];
    prims = new Prim[fields.length];
    single = new boolean[fields.length];
    for (int i = 0; i < fields.length; i++) {
      TypeLayout.Field f = fields[i];
      access[i] = FieldAccess.of(type, f.name, f.descriptor);
      Class<?> t = access[i].field.getType();
      String label = layout.name + "." + f.name;
      switch (f.kind) {
        case PRIM:
          prims[i] = Prim.of(t);
          if (prims[i] == null || prims[i].size != f.size)
            throw new MarshalException(
                "Field "
                    + label
                    + " is "
                    + f.size
                    + " bytes in the layout but "
                    + t.getName()
                    + " on the host");
          if (!writable && !f.readOnly && access[i].isFinal())
            throw new MarshalException(
                "Field "
                    + label
                    + " is final on the host but the layout reads it back; mark it read-only in the"
                    + " layout");
          break;
        case ARRAY:
          single[i] = !t.isArray() && !t.isPrimitive() && !f.element.isEmpty();
          if (!t.isArray() && !single[i])
            throw new MarshalException(
                "Field "
                    + label
                    + " is an array in the layout but "
                    + t.getName()
                    + " on the host");
          if (!single[i]) checkElement(label, t, f.element);
          break;
        case STRUCT:
          if (t.isPrimitive() || t.isArray())
            throw new MarshalException(
                "Field "
                    + label
                    + " is an object in the layout but "
                    + t.getName()
                    + " on the host");
          break;
      }
    }
  }

  private void checkElement(String label, Class<?> arrayType, String element) {
    if (element.isEmpty()) return;
    Class<?> c = arrayType;
    while (c.isArray()) c = c.getComponentType();
    if (c.isPrimitive() || c == Object.class) return;
    TypeLayout declared = codecs.find(c.getName());
    if (declared != null && !declared.name.equals(element))
      throw new MarshalException(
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
  public TypeLayout layout() {
    return layout;
  }

  @Override
  public void write(Marshal m, Object root, ByteBuffer dst, int at) {
    TypeLayout.Field[] fields = layout.fields;
    for (int i = 0; i < fields.length; i++) {
      TypeLayout.Field f = fields[i];
      int where = at + f.offset;
      Object value = access[i].get(root);
      String label = layout.name + "." + f.name;
      switch (f.kind) {
        case PRIM:
          prims[i].put(dst, where, value);
          break;
        case ARRAY:
          if (value == null) dst.putLong(where, 0L);
          else if (single[i]) dst.putLong(where, m.instance(value, f.element));
          else dst.putLong(where, m.array(value, label, f.element));
          break;
        case STRUCT:
          Codec nested = codecs.nested(layout, f, value);
          m.child(root, f.name, value);
          m.inline(value, nested, dst, where, label);
          break;
      }
    }
    if (layout.tagOffset >= 0)
      dst.putInt(at + layout.tagOffset, codecs.tagOf(root.getClass().getName(), layout.tag));
  }

  @Override
  public void read(Marshal m, Object root, ByteBuffer src, int at) {
    TypeLayout.Field[] fields = layout.fields;
    for (int i = 0; i < fields.length; i++) {
      TypeLayout.Field f = fields[i];
      int where = at + f.offset;
      switch (f.kind) {
        case PRIM:
          if (writable || !f.readOnly) access[i].set(root, prims[i].get(src, where));
          break;
        case STRUCT:
          Object child = m.child(root, f.name);
          codecs.nested(layout, f, child).read(m, child, src, where);
          break;
        case ARRAY:
          break;
      }
    }
  }
}
