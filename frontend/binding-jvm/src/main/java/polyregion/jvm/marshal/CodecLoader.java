package polyregion.jvm.marshal;

import java.util.Collections;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

public final class CodecLoader extends ClassLoader {

  private static final Set<Class<?>> DEFINED = ConcurrentHashMap.newKeySet();

  public CodecLoader(ClassLoader parent) {
    super(parent);
  }

  public static Set<Class<?>> definedClasses() {
    return Collections.unmodifiableSet(DEFINED);
  }

  public Class<?> define(String name, byte[] bytes) {
    Class<?> defined = defineClass(name, bytes, 0, bytes.length);
    resolveClass(defined);
    DEFINED.add(defined);
    return defined;
  }
}
