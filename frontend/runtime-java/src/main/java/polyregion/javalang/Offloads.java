package polyregion.javalang;

import java.lang.invoke.SerializedLambda;
import java.lang.reflect.InvocationTargetException;
import java.util.Collections;
import java.util.Map;
import java.util.WeakHashMap;

public final class Offloads {

  private Offloads() {
    throw new AssertionError();
  }

  private static final Map<Class<? extends OffloadRegion>, OffloadExecutable> regionExecutableMap =
      Collections.synchronizedMap(
          new WeakHashMap<Class<? extends OffloadRegion>, OffloadExecutable>());

  private static OffloadExecutable instantiateOffloadExecutable(
      final OffloadRegion region, final SerializedLambda lambda) {
    Class<? extends OffloadRegion> key = region.getClass();
    OffloadExecutable cached = regionExecutableMap.get(key);
    if (cached != null) return cached;

    final String name =
        "polyregion.$gen$."
            + lambda.getImplClass().replace('/', '$')
            + "$"
            + lambda.getImplMethodName();
    OffloadExecutable exe;
    try {
      Class<? extends OffloadExecutable> cls =
          Class.forName(name, true, region.getClass().getClassLoader())
              .asSubclass(OffloadExecutable.class);
      try {
        exe = cls.getDeclaredConstructor().newInstance();
      } catch (InstantiationException
          | IllegalAccessException
          | InvocationTargetException
          | NoSuchMethodException e) {
        throw new RuntimeException(
            "Cannot create a new OffloadExecutable instance of class " + cls, e);
      }
    } catch (ClassCastException e) {
      throw new RuntimeException(
          "Discovered OffloadExecutable class "
              + name
              + " does not appear to implement"
              + OffloadExecutable.class,
          e);
    } catch (ClassNotFoundException e) {
      exe =
          new OffloadExecutable() {
            @Override
            public Object invoke(Object[] captured) {
              return Launch.lowerAtRuntime(lambda, region.getClass().getClassLoader(), captured);
            }
          };
    }
    regionExecutableMap.put(key, exe);
    return exe;
  }

  private static Object dispatch(final OffloadRegion f) {
    SerializedLambda lambda = Launch.serialised(f);

    final Object[] args = new Object[lambda.getCapturedArgCount()];
    for (int i = 0, n = args.length; i < n; i++) args[i] = lambda.getCapturedArg(i);

    return instantiateOffloadExecutable(f, lambda).invoke(args);
  }

  public static void offload(OffloadRunnable f) {
    dispatch(f);
  }

  @SuppressWarnings("unchecked")
  public static <R> R offload(OffloadFunction<R> f) {
    return (R) dispatch(f);
  }
}
