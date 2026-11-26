package polyregion.jvm.twin;

import java.util.Collections;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/** Defines the twin classes a frontend emits at compile time and carries into the launch. */
public final class TwinLoader extends ClassLoader {

  private static final Set<Class<?>> DEFINED = ConcurrentHashMap.newKeySet();

  public TwinLoader(ClassLoader parent) {
    super(parent);
  }

  /** The classes defined here, so a launch can be checked for the twins it actually used. */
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
