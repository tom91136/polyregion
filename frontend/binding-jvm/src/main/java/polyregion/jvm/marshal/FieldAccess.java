package polyregion.jvm.marshal;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.lang.reflect.Modifier;
import java.util.concurrent.ConcurrentHashMap;
import polyregion.jvm.Prim;

// VarHandle is reached reflectively because this class also loads on Java 8
// fields of JDK classes need --add-opens java.base/java.util=ALL-UNNAMED
public final class FieldAccess {

  public final Field field;
  private final MethodHandle getter;
  private final MethodHandle setter;

  private FieldAccess(Field field, MethodHandle getter, MethodHandle setter) {
    this.field = field;
    this.getter = getter;
    this.setter = setter;
  }

  public boolean isFinal() {
    return setter == null;
  }

  public Object get(Object target) {
    try {
      return getter.invoke(target);
    } catch (Throwable t) {
      throw new MarshalException("Cannot read " + field, t);
    }
  }

  public void set(Object target, Object value) {
    try {
      setter.invoke(target, value);
    } catch (Throwable t) {
      throw new MarshalException("Cannot write " + field, t);
    }
  }

  static String descriptorOf(Class<?> c) {
    if (c.isArray()) return "[" + descriptorOf(c.getComponentType());
    Prim p = Prim.of(c);
    if (p != null) return String.valueOf(p.code);
    return "L" + c.getName().replace('.', '/') + ";";
  }

  static Field find(Class<?> owner, String name) {
    String expanded = "$$" + name;
    for (Class<?> c = owner; c != null; c = c.getSuperclass()) {
      Field renamed = null;
      for (Field f : c.getDeclaredFields()) {
        if (f.getName().equals(name)) return f;
        if (f.getName().endsWith(expanded)) {
          if (renamed != null)
            throw new MarshalException(
                "Class " + c.getName() + " has more than one field expanded from `" + name + "`");
          renamed = f;
        }
      }
      if (renamed != null) return renamed;
    }
    throw new MarshalException(
        "Class "
            + owner.getName()
            + " has no field `"
            + name
            + "`, the layout does not match this class");
  }

  private static final ClassValue<ConcurrentHashMap<String, FieldAccess>> CACHE =
      new ClassValue<ConcurrentHashMap<String, FieldAccess>>() {
        @Override
        protected ConcurrentHashMap<String, FieldAccess> computeValue(Class<?> type) {
          return new ConcurrentHashMap<>();
        }
      };

  public static FieldAccess of(Class<?> owner, String name, String descriptor) {
    ConcurrentHashMap<String, FieldAccess> known = CACHE.get(owner);
    String key = name + ":" + descriptor;
    FieldAccess cached = known.get(key);
    if (cached != null) return cached;
    FieldAccess created = create(owner, name, descriptor);
    FieldAccess raced = known.putIfAbsent(key, created);
    return raced != null ? raced : created;
  }

  private static FieldAccess create(Class<?> owner, String name, String descriptor) {
    Field field = find(owner, name);
    String actual = descriptorOf(field.getType());
    if (!descriptor.isEmpty() && !descriptor.equals(actual))
      throw new MarshalException(
          "Field "
              + owner.getName()
              + "."
              + name
              + " has type "
              + actual
              + " but the layout expects "
              + descriptor);
    return Modifier.isStatic(field.getModifiers()) ? openByAccessible(field) : open(field);
  }

  private static MarshalException unreachable(Field field, Throwable cause) {
    Class<?> c = field.getDeclaringClass();
    String module = moduleName(c);
    String pkg = c.getName().substring(0, Math.max(c.getName().lastIndexOf('.'), 0));
    String hint =
        module == null
            ? ""
            : ". Launch the JVM with --add-opens " + module + "/" + pkg + "=ALL-UNNAMED";
    return new MarshalException(
        "Cannot reach private field " + c.getName() + "." + field.getName() + hint, cause);
  }

  private static String moduleName(Class<?> c) {
    try {
      Object module = Class.class.getMethod("getModule").invoke(c);
      return (String) module.getClass().getMethod("getName").invoke(module);
    } catch (ReflectiveOperationException e) {
      return null;
    }
  }

  // Scala makes the fields of a top level object static, and callers always pass a target
  private static MethodHandle withTarget(Field field, MethodHandle handle) {
    return Modifier.isStatic(field.getModifiers())
        ? MethodHandles.dropArguments(handle, 0, Object.class)
        : handle;
  }

  private static FieldAccess openByAccessible(Field field) {
    try {
      field.setAccessible(true);
      MethodHandle getter = withTarget(field, MethodHandles.lookup().unreflectGetter(field));
      MethodHandle setter =
          Modifier.isFinal(field.getModifiers())
              ? null
              : withTarget(field, MethodHandles.lookup().unreflectSetter(field));
      return new FieldAccess(field, getter, setter);
    } catch (IllegalAccessException | RuntimeException e) {
      throw unreachable(field, e);
    }
  }

  private static FieldAccess open(Field field) {
    Class<?> owner = field.getDeclaringClass();
    Class<?> varHandle;
    Class<?> accessMode;
    Method privateLookupIn;
    try {
      varHandle = Class.forName("java.lang.invoke.VarHandle");
      accessMode = Class.forName("java.lang.invoke.VarHandle$AccessMode");
      privateLookupIn =
          MethodHandles.class.getMethod("privateLookupIn", Class.class, MethodHandles.Lookup.class);
    } catch (ReflectiveOperationException e) {
      return openByAccessible(field);
    }
    try {
      MethodHandles.Lookup lookup =
          (MethodHandles.Lookup) privateLookupIn.invoke(null, owner, MethodHandles.lookup());
      Object handle =
          MethodHandles.Lookup.class
              .getMethod("findVarHandle", Class.class, String.class, Class.class)
              .invoke(lookup, owner, field.getName(), field.getType());
      Method toMethodHandle = varHandle.getMethod("toMethodHandle", accessMode);
      MethodHandle getter =
          (MethodHandle) toMethodHandle.invoke(handle, enumConstant(accessMode, "GET"));
      MethodHandle setter =
          Modifier.isFinal(field.getModifiers())
              ? null
              : (MethodHandle) toMethodHandle.invoke(handle, enumConstant(accessMode, "SET"));
      return new FieldAccess(field, getter, setter);
    } catch (InvocationTargetException e) {
      throw unreachable(field, e.getCause());
    } catch (ReflectiveOperationException e) {
      throw unreachable(field, e);
    }
  }

  @SuppressWarnings({"unchecked", "rawtypes"})
  private static Object enumConstant(Class<?> type, String name) {
    return Enum.valueOf((Class) type, name);
  }
}
