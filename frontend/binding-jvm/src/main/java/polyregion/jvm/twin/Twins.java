package polyregion.jvm.twin;

import java.lang.reflect.Array;
import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/** The twins of one launch, keyed by layout name and by the binary name of the host class. */
public final class Twins {

  private final Map<String, Layout> byName;
  private final Map<String, Layout> byClass;
  private final Map<String, Twin> twins = new ConcurrentHashMap<>();
  private final Map<String, TwinFactory> factories = new ConcurrentHashMap<>();
  private final Map<String, List<ReshapeTwin>> reshapes = new ConcurrentHashMap<>();
  private final Map<String, Integer> tags = new HashMap<>();

  public Twins(Map<String, Layout> layouts, Twin... generated) {
    this.byName = Collections.unmodifiableMap(new LinkedHashMap<>(layouts));
    Map<String, Layout> classes = new HashMap<>();
    for (Layout l : layouts.values()) if (!l.className.isEmpty()) classes.put(l.className, l);
    this.byClass = Collections.unmodifiableMap(classes);
    for (Twin t : generated) twins.put(t.layout().className, t);
    for (Layout l : layouts.values())
      if (isReshape(l)) {
        ReshapeTwin t = new ReshapeTwin(l, this);
        reshapes.computeIfAbsent(l.className, k -> new ArrayList<>()).add(t);
      }
  }

  private static boolean isReshape(Layout l) {
    boolean length = false, data = false;
    for (Layout.Field f : l.fields) {
      if (f.name.equals("length_")) length = true;
      if (f.name.equals("data")) data = true;
    }
    return length && data;
  }

  public static Twins decode(String layouts, Twin... generated) {
    return new Twins(Layout.decodeAll(layouts), generated);
  }

  /** Decodes a Scala launch and defines the twin classes its macro emitted. */
  public static Twins decodeGenerated(String layouts, String[] names, String[] encoded) {
    Twins twins = decode(layouts);
    if (names.length != encoded.length)
      throw new IllegalArgumentException("Twin names and class bytes differ in length");
    TwinLoader loader = new TwinLoader(Thread.currentThread().getContextClassLoader());
    for (int i = 0; i < names.length; i++)
      try {
        Class<?> type = loader.define(names[i], Base64.getDecoder().decode(encoded[i]));
        twins.add((Twin) type.getConstructor(Twins.class).newInstance(twins));
      } catch (ReflectiveOperationException e) {
        throw new TwinException("Cannot create the generated twin " + names[i], e);
      }
    return twins;
  }

  public Layout layout(String name) {
    Layout l = byName.get(name);
    if (l == null) l = byClass.get(name);
    if (l == null)
      throw new TwinException("No device layout for " + name + "; known: " + byName.keySet());
    return l;
  }

  Layout find(String name) {
    return byName.get(name);
  }

  boolean hasLayout(String name) {
    return byName.containsKey(name) || byClass.containsKey(name);
  }

  public void add(Twin twin) {
    twins.put(twin.layout().className, twin);
  }

  /**
   * The twin of a nested object, selected from the declared element layout and checked against it. Both
   * write and read use this so a "declares X but holds Y" drift fails at the same place on both paths.
   */
  public Twin nested(Layout layout, Layout.Field f, Object value) {
    if (value == null)
      throw new TwinException(
          "Field `"
              + f.name
              + "` of "
              + layout.name
              + " is null; a nested object travels by value and has no null to stand for");
    Layout declared = f.element.isEmpty() ? null : find(f.element);
    int tag = declared == null ? -1 : tagOf(value.getClass().getName(), -1);
    Twin nested =
        declared == null
            ? of(value.getClass())
            : tag >= 0 ? twinOf(declared, value.getClass()) : of(value, f.element);
    if (!f.element.isEmpty() && !nested.layout().name.equals(f.element))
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
    return nested;
  }

  /** Registers the generated construction step for the layout. */
  public void addFactory(String layoutName, TwinFactory factory) {
    factories.put(layoutName, factory);
  }

  /** Registers a dispatch tag for a candidate class that has no layout of its own. */
  public void addTag(String className, int tag) {
    tags.put(className, tag);
  }

  /** The dispatch tag of {@code className}, or {@code absent} when the layout already carries it. */
  public int tagOf(String className, int absent) {
    Integer tag = tags.get(className);
    return tag == null ? absent : tag;
  }

  /** The reshape twin registered under this layout name. */
  public Twin reshape(String layoutName) {
    for (List<ReshapeTwin> ts : reshapes.values())
      for (ReshapeTwin t : ts) if (t.layout().name.equals(layoutName)) return t;
    return null;
  }

  /** Constructs a host object from device bytes through the generated step or a factory. */
  public Object construct(Marshal m, String layoutName, ByteBuffer src, int at) {
    Layout l = layout(layoutName);
    TwinFactory factory = factories.get(layoutName);
    if (factory != null) return factory.create(m, src, at);
    if (!l.className.isEmpty()) {
      Twin twin = twins.get(l.className);
      if (twin != null) return twin.construct(m, src, at);
    }
    return fallbackConstruct(m, l, src, at);
  }

  /** Constructor plan for a layout with no generated step: inject matching primitives or fill a blank object. */
  static Object fallbackConstruct(Marshal m, Layout l, ByteBuffer src, int at) {
    if (l.className.isEmpty()) throw new TwinException("No host class for layout " + l.name);
    try {
      Class<?> type = Class.forName(l.className, true, Thread.currentThread().getContextClassLoader());
      for (Constructor<?> c : type.getDeclaredConstructors()) {
        Class<?>[] params = c.getParameterTypes();
        int skip = params.length - l.fields.length;
        if (skip < 0) continue;
        if (skip > 0)
          throw new TwinException(
              "No generated construct step for " + l.className + "; its outer instance is unknown");
        Object[] args = new Object[params.length];
        boolean ok = true;
        for (int i = 0; i < l.fields.length; i++) {
          Prim p = Prim.of(params[skip + i]);
          if (p == null || l.fields[i].kind != Layout.Kind.PRIM || p.size != l.fields[i].size) {
            ok = false;
            break;
          }
          args[skip + i] = p.get(src, at + (int) l.fields[i].offset);
        }
        if (!ok) continue;
        c.setAccessible(true);
        return c.newInstance(args);
      }
      Object made = allocate(type);
      new ReflectiveTwin(l, type, m.twins(), true).read(m, made, src, at);
      return made;
    } catch (ReflectiveOperationException e) {
      throw new TwinException("Cannot construct " + l.className, e);
    }
  }

  private static Object allocate(Class<?> type) throws ReflectiveOperationException {
    Class<?> unsafe = Class.forName("sun.misc.Unsafe");
    Field f = unsafe.getDeclaredField("theUnsafe");
    f.setAccessible(true);
    Object instance = f.get(null);
    Method m = unsafe.getMethod("allocateInstance", Class.class);
    return m.invoke(instance, type);
  }

  /** The twin to stage {@code root} at {@code layoutName} when its host class has no layout. */
  public Twin of(Object root, String layoutName) {
    Twin t = reshape(layoutName);
    if (t != null) return t;
    if (hasLayout(root.getClass().getName())) return of(root.getClass());
    Layout declared = layout(layoutName);
    if (declared.className.isEmpty()) return new OpaqueTwin(declared);
    return twinOf(declared, root.getClass());
  }

  /** A twin that reads {@code type} using a layout chosen by the caller. */
  public Twin twinOf(Layout layout, Class<?> type) {
    return new ReflectiveTwin(layout, type, this);
  }

  public Twin of(Class<?> type) {
    Twin t = twins.get(type.getName());
    if (t != null) return t;
    List<ReshapeTwin> candidates = findReshapes(type);
    if (candidates != null) return candidates.get(0);
    Layout declared = layout(type.getName());
    Twin created = twinOf(declared, type);
    Twin raced = twins.putIfAbsent(type.getName(), created);
    return raced != null ? raced : created;
  }

  /** Picks the reshape twin whose element layout matches the first element of {@code root}. */
  public Twin of(Object root) {
    List<ReshapeTwin> candidates = findReshapes(root.getClass());
    if (candidates == null) return of(root.getClass());
    if (candidates.size() == 1) return candidates.get(0);
    Object first = null;
    try {
      Method apply = root.getClass().getMethod("apply", int.class);
      int n = ((Number) root.getClass().getMethod("length").invoke(root)).intValue();
      if (n > 0) first = apply.invoke(root, 0);
    } catch (ReflectiveOperationException e) {
      throw new TwinException("Cannot inspect the elements of " + root.getClass().getName(), e);
    }
    if (first != null) for (ReshapeTwin t : candidates) if (t.accepts(first)) return t;
    return candidates.get(0);
  }

  private List<ReshapeTwin> findReshapes(Class<?> type) {
    List<ReshapeTwin> found = reshapes.get(type.getName());
    if (found != null) return found;
    for (Class<?> c = type.getSuperclass(); c != null; c = c.getSuperclass()) {
      found = reshapes.get(c.getName());
      if (found != null) return found;
    }
    for (Class<?> i : type.getInterfaces()) {
      found = reshapes.get(i.getName());
      if (found != null) return found;
    }
    return null;
  }
}
