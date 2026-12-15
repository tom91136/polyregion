package polyregion.precompiled;

import java.lang.invoke.SerializedLambda;
import java.lang.reflect.Method;

public final class Lambdas {

  private Lambdas() {}

  public static SerializedLambda serialised(Object f) {
    for (Class<?> c = f.getClass(); c != null; c = c.getSuperclass()) {
      try {
        Method m = c.getDeclaredMethod("writeReplace");
        m.setAccessible(true);
        return (SerializedLambda) m.invoke(f);
      } catch (NoSuchMethodException ignored) {
      } catch (ReflectiveOperationException e) {
        throw new IllegalStateException("writeReplace failed on " + f.getClass().getName(), e);
      }
    }
    throw new AssertionError("no writeReplace on " + f.getClass().getName());
  }

  public static Object[] captured(SerializedLambda from) {
    Object[] args = new Object[from.getCapturedArgCount()];
    for (int i = 0; i < args.length; i++) args[i] = from.getCapturedArg(i);
    return args;
  }

  public static SerializedLambda retarget(SerializedLambda from, Class<?> capturing, String impl) {
    return retarget(from, capturing, impl, captured(from));
  }

  public static SerializedLambda retarget(
      SerializedLambda from, Class<?> capturing, Object[] args) {
    return retarget(from, capturing, from.getImplClass(), args);
  }

  private static SerializedLambda retarget(
      SerializedLambda from, Class<?> capturing, String impl, Object[] args) {
    return new SerializedLambda(
        capturing,
        from.getFunctionalInterfaceClass(),
        from.getFunctionalInterfaceMethodName(),
        from.getFunctionalInterfaceMethodSignature(),
        from.getImplMethodKind(),
        impl,
        from.getImplMethodName(),
        from.getImplMethodSignature(),
        from.getInstantiatedMethodType(),
        args);
  }
}
