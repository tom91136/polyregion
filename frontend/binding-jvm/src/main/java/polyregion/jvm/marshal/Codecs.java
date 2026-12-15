package polyregion.jvm.marshal;

import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import polyregion.jvm.Binary;
import polyregion.jvm.Prim;

public final class Codecs {

  private final Map<String, TypeLayout> byName;
  private final Map<String, TypeLayout> byClass;
  private final Map<String, Codec> codecs = new ConcurrentHashMap<>();
  private final Map<String, CodecFactory> factories = new ConcurrentHashMap<>();
  private final Map<String, List<SequenceCodec>> sequences = new ConcurrentHashMap<>();
  private final Map<String, OptionCodec> options = new HashMap<>();
  private final Map<String, Integer> tags = new HashMap<>();

  public Codecs(Map<String, TypeLayout> layouts, Codec... generated) {
    this.byName = Collections.unmodifiableMap(new LinkedHashMap<>(layouts));
    Map<String, TypeLayout> classes = new HashMap<>();
    for (TypeLayout l : layouts.values()) if (!l.className.isEmpty()) classes.put(l.className, l);
    this.byClass = Collections.unmodifiableMap(classes);
    for (Codec t : generated) codecs.put(t.layout().className, t);
    for (TypeLayout l : layouts.values())
      if (l.sequenceFields().isPresent()) {
        SequenceCodec t = new SequenceCodec(l, this);
        sequences.computeIfAbsent(l.className, k -> new ArrayList<>()).add(t);
      } else if (OptionCodec.handles(l)) options.put(l.name, new OptionCodec(l, this));
  }

  public static Codecs decode(String layouts, Codec... generated) {
    return new Codecs(TypeLayout.decodeAll(layouts), generated);
  }

  public static Codecs decodeGenerated(String layouts, String[] names, String[][] chunks) {
    Codecs codecs = decode(layouts);
    if (names.length != chunks.length)
      throw new IllegalArgumentException("Codec names and class bytes differ in length");
    CodecLoader loader = new CodecLoader(Thread.currentThread().getContextClassLoader());
    for (int i = 0; i < names.length; i++)
      try {
        Class<?> type = loader.define(names[i], Binary.decode(chunks[i]));
        codecs.add((Codec) type.getConstructor(Codecs.class).newInstance(codecs));
      } catch (ReflectiveOperationException e) {
        throw new MarshalException("Cannot create the generated codec " + names[i], e);
      }
    return codecs;
  }

  public TypeLayout layout(String name) {
    TypeLayout l = byName.get(name);
    if (l == null) l = byClass.get(name);
    if (l == null)
      throw new MarshalException("No device layout for " + name + "; known: " + byName.keySet());
    return l;
  }

  TypeLayout find(String name) {
    return byName.get(name);
  }

  boolean hasLayout(String name) {
    return byName.containsKey(name) || byClass.containsKey(name);
  }

  public void add(Codec codec) {
    codecs.put(codec.layout().className, codec);
  }

  public Codec nested(TypeLayout layout, TypeLayout.Field f, Object value) {
    if (value == null)
      throw new MarshalException(
          "Field `"
              + f.name
              + "` of "
              + layout.name
              + " is null; a nested object travels by value and has no null to stand for");
    TypeLayout declared = f.element.isEmpty() ? null : find(f.element);
    int tag = declared == null ? -1 : tagOf(value.getClass().getName(), -1);
    Codec nested =
        declared == null
            ? of(value.getClass())
            : tag >= 0 ? codecOf(declared, value.getClass()) : of(value, f.element);
    if (!f.element.isEmpty() && !nested.layout().name.equals(f.element))
      throw new MarshalException(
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

  public void addFactory(String layoutName, CodecFactory factory) {
    factories.put(layoutName, factory);
  }

  public void addTag(String className, int tag) {
    tags.put(className, tag);
  }

  public int tagOf(String className, int absent) {
    Integer tag = tags.get(className);
    return tag == null ? absent : tag;
  }

  public Codec sequence(String layoutName) {
    for (List<SequenceCodec> ts : sequences.values())
      for (SequenceCodec t : ts) if (t.layout().name.equals(layoutName)) return t;
    return null;
  }

  public Object construct(Marshal m, String layoutName, ByteBuffer src, int at) {
    TypeLayout l = layout(layoutName);
    CodecFactory factory = factories.get(layoutName);
    if (factory != null) return factory.create(m, src, at);
    if (!l.className.isEmpty()) {
      Codec codec = codecs.get(l.className);
      if (codec != null) return codec.construct(m, src, at);
    }
    return fallbackConstruct(m, l, src, at);
  }

  static Object fallbackConstruct(Marshal m, TypeLayout l, ByteBuffer src, int at) {
    if (l.className.isEmpty()) throw new MarshalException("No host class for layout " + l.name);
    try {
      Class<?> type =
          Class.forName(l.className, true, Thread.currentThread().getContextClassLoader());
      for (Constructor<?> c : type.getDeclaredConstructors()) {
        Class<?>[] params = c.getParameterTypes();
        int skip = params.length - l.fields.length;
        if (skip < 0) continue;
        if (skip > 0)
          throw new MarshalException(
              "No generated construct step for " + l.className + "; its outer instance is unknown");
        Object[] args = new Object[params.length];
        boolean ok = true;
        for (int i = 0; i < l.fields.length; i++) {
          Prim p = Prim.of(params[skip + i]);
          if (p == null || l.fields[i].kind != TypeLayout.Kind.PRIM || p.size != l.fields[i].size) {
            ok = false;
            break;
          }
          args[skip + i] = p.get(src, at + l.fields[i].offset);
        }
        if (!ok) continue;
        c.setAccessible(true);
        return c.newInstance(args);
      }
      Object made = allocate(type);
      new ReflectiveCodec(l, type, m.codecs(), true).read(m, made, src, at);
      return made;
    } catch (ReflectiveOperationException e) {
      throw new MarshalException("Cannot construct " + l.className, e);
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

  public Codec of(Object root, String layoutName) {
    Codec t = sequence(layoutName);
    if (t != null) return t;
    OptionCodec o = options.get(layoutName);
    if (o != null) return o;
    if (hasLayout(root.getClass().getName())) return of(root.getClass());
    TypeLayout declared = layout(layoutName);
    if (declared.className.isEmpty()) return new OpaqueCodec(declared);
    return codecOf(declared, root.getClass());
  }

  public Codec codecOf(TypeLayout layout, Class<?> type) {
    return new ReflectiveCodec(layout, type, this);
  }

  public Codec of(Class<?> type) {
    Codec t = codecs.get(type.getName());
    if (t != null) return t;
    List<SequenceCodec> candidates = findSequences(type);
    if (candidates != null) return candidates.get(0);
    TypeLayout declared = layout(type.getName());
    Codec created = codecOf(declared, type);
    Codec raced = codecs.putIfAbsent(type.getName(), created);
    return raced != null ? raced : created;
  }

  public Codec of(Object root) {
    List<SequenceCodec> candidates = findSequences(root.getClass());
    if (candidates == null) return of(root.getClass());
    if (candidates.size() == 1) return candidates.get(0);
    Object first = null;
    try {
      Method apply = root.getClass().getMethod("apply", int.class);
      int n = ((Number) root.getClass().getMethod("length").invoke(root)).intValue();
      if (n > 0) first = apply.invoke(root, 0);
    } catch (ReflectiveOperationException e) {
      throw new MarshalException("Cannot inspect the elements of " + root.getClass().getName(), e);
    }
    if (first != null) for (SequenceCodec t : candidates) if (t.accepts(first)) return t;
    return candidates.get(0);
  }

  private List<SequenceCodec> findSequences(Class<?> type) {
    List<SequenceCodec> found = sequences.get(type.getName());
    if (found != null) return found;
    for (Class<?> c = type.getSuperclass(); c != null; c = c.getSuperclass()) {
      found = sequences.get(c.getName());
      if (found != null) return found;
    }
    for (Class<?> i : type.getInterfaces()) {
      found = sequences.get(i.getName());
      if (found != null) return found;
    }
    return null;
  }
}
