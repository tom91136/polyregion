package polyregion.jvm.twin;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.nio.ByteBuffer;

/**
 * A twin that walks the layout and reaches fields through {@link FieldAccess}. The field names and
 * types are checked against the class when the twin is created, so a class that has drifted from
 * the layout fails there rather than corrupting data.
 *
 * <p>A primitive field the kernel may change cannot be {@code final} on the host. A layout marks
 * the fields it never reads back as read-only.
 */
public final class ReflectiveTwin extends Twin {

  private final Layout layout;
  private final Twins twins;
  private final FieldAccess[] access;
  private final Prim[] prims;
  private final Method[] methods;

  private final boolean writable;
  private final boolean lenient;

  public ReflectiveTwin(Layout layout, Class<?> type, Twins twins) {
    this(layout, type, twins, false, false);
  }

  /** A twin that skips layout fields the host class cannot supply, e.g. module constants. */
  public static ReflectiveTwin lenient(Layout layout, Class<?> type, Twins twins) {
    return new ReflectiveTwin(layout, type, twins, false, true);
  }

  /** A twin that may fill final fields of an object it just constructed. */
  public ReflectiveTwin(Layout layout, Class<?> type, Twins twins, boolean writable) {
    this(layout, type, twins, writable, false);
  }

  private ReflectiveTwin(Layout layout, Class<?> type, Twins twins, boolean writable, boolean lenient) {
    this.layout = layout;
    this.twins = twins;
    this.writable = writable;
    this.lenient = lenient;
    Layout.Field[] fields = layout.fields;
    access = new FieldAccess[fields.length];
    prims = new Prim[fields.length];
    methods = new Method[fields.length];
    for (int i = 0; i < fields.length; i++) {
      Layout.Field f = fields[i];
      try {
        access[i] = FieldAccess.of(type, f.name, f.descriptor);
      } catch (TwinException absent) {
        boolean staticField = false;
        if (lenient)
          for (Class<?> c = type; c != null && !staticField; c = c.getSuperclass())
            for (Field candidate : c.getDeclaredFields())
              if (candidate.getName().equals(f.name) && Modifier.isStatic(candidate.getModifiers())) {
                staticField = true;
                break;
              }
        if (!lenient && !staticField) throw absent;
        access[i] = null;
        if (staticField) continue;
        Method accessor = findMethod(type, f.name);
        Prim prim = accessor == null ? null : Prim.of(accessor.getReturnType());
        if (prim != null && prim.size == f.size) {
          methods[i] = accessor;
          prims[i] = prim;
        } else throw absent;
        continue;
      }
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

  private static Method findMethod(Class<?> type, String name) {
    for (Class<?> c = type; c != null; c = c.getSuperclass())
      for (Method m : c.getDeclaredMethods())
        if (m.getName().equals(name) && m.getParameterCount() == 0 && Prim.of(m.getReturnType()) != null) {
          m.setAccessible(true);
          return m;
        }
    return null;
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
      if (access[i] == null) {
        if (methods[i] != null)
          try {
            prims[i].put(dst, where, methods[i].invoke(root));
          } catch (ReflectiveOperationException e) {
            throw new TwinException("Cannot call " + methods[i], e);
          }
        continue;
      }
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
          if (value == null)
            throw new TwinException(
                "Field `"
                    + f.name
                    + "` of "
                    + layout.name
                    + " is null; a nested object travels by value and has no null to stand for");
          Twin nested = f.element.isEmpty() ? twins.of(value.getClass()) : twins.of(value, f.element);
          if (!f.element.isEmpty() && !nested.layout().name.equals(f.element)) {
            if (!lenient)
              throw new TwinException(
                  "Field `"
                      + f.name
                      + "` of "
                      + layout.name
                      + " declares "
                      + f.element
                      + " but holds a "
                      + value.getClass().getName()
                      + "; a nested object travels by value at the declared class's layout");
            Layout declared = twins.find(f.element);
            if (declared != null) nested = twins.twinOf(declared, value.getClass());
          }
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
      if (access[i] == null) continue;
      int where = at + f.offset;
      switch (f.kind) {
        case PRIM:
          if (writable || !f.readOnly) access[i].set(root, prims[i].get(src, where));
          break;
        case STRUCT:
          Object child = m.child(root, f.name);
          if (child == null)
            throw new TwinException(
                "Field `"
                    + f.name
                    + "` of "
                    + layout.name
                    + " is null; a nested object travels by value and has no null to stand for");
          Twin childTwin =
              f.element.isEmpty() ? twins.of(child.getClass()) : twins.of(child, f.element);
          childTwin.read(m, child, src, where);
          break;
        case ARRAY:
          break;
      }
    }
  }
}
