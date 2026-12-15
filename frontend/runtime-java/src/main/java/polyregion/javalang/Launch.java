package polyregion.javalang;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.Serializable;
import java.io.UncheckedIOException;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.SerializedLambda;
import java.lang.reflect.Array;
import java.lang.reflect.Method;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.ServiceConfigurationError;
import java.util.ServiceLoader;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Supplier;
import polyregion.jvm.Prim;
import polyregion.jvm.marshal.Codec;
import polyregion.jvm.marshal.Codecs;
import polyregion.jvm.marshal.Marshal;
import polyregion.jvm.marshal.MarshalException;
import polyregion.jvm.runtime.Context;
import polyregion.jvm.runtime.LaunchBundle;
import polyregion.jvm.runtime.Platforms;
import polyregion.jvm.runtime.PolyregionRuntimeException;
import polyregion.jvm.runtime.ReflectedArray;
import polyregion.jvm.runtime.ReflectedSet;
import polyregion.jvm.runtime.Type;

public final class Launch {

  private Launch() {
    throw new AssertionError();
  }

  public interface Function<R> extends Serializable {
    R apply();
  }

  public interface Action extends Serializable {
    void run();
  }

  private static final class Natives {
    static final Platforms PLATFORMS = Platforms.create();
  }

  private static final class LoadedLaunch {
    final LaunchDescriptor descriptor;
    final LaunchBundle[] bundles;
    final Codecs codecs;

    LoadedLaunch(LaunchDescriptor descriptor, byte[] binary, ClassLoader loader) {
      this.descriptor = descriptor;
      boolean supported = descriptor.unsupported == null;
      this.bundles = supported ? LaunchBundle.decodeAll(binary) : new LaunchBundle[0];
      this.codecs = supported ? codecsOf(descriptor, loader) : null;
    }

    LaunchBundle select(Context context) {
      return LaunchBundle.select(descriptor.entry, bundles, context);
    }
  }

  private static final ClassValue<LoadedLaunch> LOADED =
      new ClassValue<LoadedLaunch>() {
        @Override
        protected LoadedLaunch computeValue(Class<?> compiled) {
          CompiledLaunch launch = create(compiled);
          return new LoadedLaunch(
              LaunchDescriptor.decode(launch.descriptor()),
              launch.binary(),
              compiled.getClassLoader());
        }
      };

  private static final ClassValue<ConcurrentHashMap<String, Class<?>>> CLASSES =
      new ClassValue<ConcurrentHashMap<String, Class<?>>>() {
        @Override
        protected ConcurrentHashMap<String, Class<?>> computeValue(Class<?> home) {
          return new ConcurrentHashMap<>();
        }
      };

  static Runnable afterPack;

  private static final ClassValue<MethodHandle> REPLACE =
      new ClassValue<MethodHandle>() {
        @Override
        protected MethodHandle computeValue(Class<?> callable) {
          return writeReplace(callable);
        }
      };

  private static Codecs codecsOf(LaunchDescriptor descriptor, ClassLoader loader) {
    Codecs codecs = Codecs.decode(descriptor.layouts);
    for (String name : descriptor.codecs)
      try {
        codecs.add(
            (Codec)
                Class.forName(name, true, loader).getConstructor(Codecs.class).newInstance(codecs));
      } catch (ReflectiveOperationException e) {
        throw new MarshalException("Cannot create the generated codec " + name, e);
      }
    return codecs;
  }

  private static Class<?> launchClass(String name, ClassLoader loader) {
    try {
      return Class.forName(name, true, loader);
    } catch (ClassNotFoundException e) {
      throw new RuntimeException(
          "Cannot find the compiled launch class "
              + name
              + "; is the polyregion annotation processor on the compiler's processor path, and is"
              + " the call inside an ordinary method?",
          e);
    }
  }

  private static CompiledLaunch create(Class<?> compiled) {
    try {
      return compiled.asSubclass(CompiledLaunch.class).getDeclaredConstructor().newInstance();
    } catch (ReflectiveOperationException e) {
      throw new RuntimeException("Cannot create the compiled launch " + compiled.getName(), e);
    }
  }

  private static MethodHandle writeReplace(Class<?> callable) {
    Method found = null;
    for (Class<?> c = callable; c != null && found == null; c = c.getSuperclass()) {
      try {
        found = c.getDeclaredMethod("writeReplace");
      } catch (NoSuchMethodException ignored) {
      }
    }
    if (found == null)
      throw new IllegalArgumentException(
          "A launch callable must be a lambda expression, got " + callable.getName());
    try {
      found.setAccessible(true);
      return MethodHandles.lookup().unreflect(found);
    } catch (IllegalAccessException | SecurityException e) {
      throw new RuntimeException(e);
    }
  }

  public static SerializedLambda serialised(Object callable) {
    MethodHandle handle = REPLACE.get(callable.getClass());
    try {
      Object replaced = handle.invoke(callable);
      if (!(replaced instanceof SerializedLambda))
        throw new IllegalArgumentException(
            "A launch callable must be a lambda expression, got " + callable.getClass().getName());
      return (SerializedLambda) replaced;
    } catch (RuntimeException | Error e) {
      throw e;
    } catch (Throwable e) {
      throw new AssertionError(e);
    }
  }

  private static ClassLoader defaultLoader() {
    ClassLoader context = Thread.currentThread().getContextClassLoader();
    return context != null ? context : Launch.class.getClassLoader();
  }

  private static final class Frames extends SecurityManager {
    Class<?>[] classes() {
      return getClassContext();
    }
  }

  private static Class<?> launchClassOfCaller(String name) {
    Class<?>[] frames = new Frames().classes();
    int at = 0;
    while (at < frames.length && (frames[at] == Frames.class || frames[at] == Launch.class)) at++;
    Class<?> stub = at < frames.length ? frames[at] : null;
    while (at < frames.length && (frames[at] == stub || frames[at].getClassLoader() == null)) at++;
    if (at < frames.length)
      try {
        return Class.forName(name, true, frames[at].getClassLoader());
      } catch (ClassNotFoundException ignored) {
      }
    return launchClass(name, defaultLoader());
  }

  public static Object call(String identity, Context context, Object[] args) {
    SerializedLambda[] lambdas = new SerializedLambda[args.length];
    List<String> parts = new ArrayList<>();
    ClassLoader loader = null;
    for (int i = 0; i < args.length; i++) {
      Object arg = args[i];
      if (arg == null)
        throw new IllegalArgumentException("Argument " + i + " of `" + identity + "` is null");
      String code = CompiledLaunch.codeOf(arg);
      if (!code.isEmpty()) parts.add(code);
      else {
        lambdas[i] = serialised(arg);
        parts.add("@" + lambdas[i].getImplClass() + "." + lambdas[i].getImplMethodName());
        if (loader == null && !(arg instanceof LinearisedCallable))
          loader = arg.getClass().getClassLoader();
      }
    }
    String name = CompiledLaunch.nameOf(identity, parts);
    LoadedLaunch launch =
        checked(
            LOADED.get(loader != null ? launchClass(name, loader) : launchClassOfCaller(name)),
            identity,
            args.length);

    Object[][] captured = new Object[args.length][];
    for (int i = 0; i < args.length; i++)
      if (lambdas[i] != null) captured[i] = capturedOf(lambdas[i]);
    return execute(launch, context, args, captured);
  }

  public static Object callLinearised(
      String identity, Context context, Object[] args, int rank, int map) {
    long total = 1;
    Object[] extents = new Object[rank];
    for (int i = 0; i < rank; i++) {
      extents[i] = args[i];
      total = Math.multiplyExact(total, ((Number) args[i]).longValue());
    }
    Object[] rest = Arrays.copyOfRange(args, rank, args.length);
    rest[map] = new LinearisedCallable(serialised(rest[map]), rank, extents);
    Object[] expanded = new Object[rest.length + 1];
    expanded[0] = total;
    System.arraycopy(rest, 0, expanded, 1, rest.length);
    return call(identity, context, expanded);
  }

  static Object step(
      Class<?> home, String name, Context context, Object[] args, Object[] captured) {
    Class<?> compiled =
        CLASSES.get(home).computeIfAbsent(name, each -> launchClass(each, home.getClassLoader()));
    return step(LOADED.get(compiled), name, context, args, captured);
  }

  private static final ConcurrentHashMap<String, Map<String, LoadedLaunch>> SITES =
      new ConcurrentHashMap<>();

  static Object step(
      String site,
      Supplier<Map<String, RuntimeLowering.Compiled>> compiled,
      String role,
      Context context,
      Object[] args,
      Object[] captured) {
    Map<String, LoadedLaunch> steps = SITES.computeIfAbsent(site, each -> loaded(compiled.get()));
    return step(steps.get(role), role, context, args, captured);
  }

  private static Object step(
      LoadedLaunch launch, String name, Context context, Object[] args, Object[] captured) {
    if (launch == null) throw new PolyregionRuntimeException("No compiled step `" + name + "`");
    checked(launch, name, args.length);
    Object[][] each = new Object[args.length][];
    Arrays.fill(each, captured);
    return execute(launch, context, args, each);
  }

  private static LoadedLaunch supported(LoadedLaunch launch) {
    if (launch.descriptor.unsupported != null)
      throw new UnsupportedOperationException(launch.descriptor.unsupported);
    return launch;
  }

  private static LoadedLaunch checked(LoadedLaunch launch, String name, int argc) {
    supported(launch);
    if (launch.descriptor.arguments.size() != argc)
      throw new IllegalStateException(
          "`"
              + name
              + "` was compiled for "
              + launch.descriptor.arguments.size()
              + " arguments, called with "
              + argc);
    return launch;
  }

  private static Object[] capturedOf(SerializedLambda lambda) {
    Object[] captured = new Object[lambda.getCapturedArgCount()];
    for (int i = 0; i < captured.length; i++) captured[i] = lambda.getCapturedArg(i);
    return captured;
  }

  static Object region(CompiledLaunch launch, Object[] captured) {
    return region(LOADED.get(launch.getClass()), captured);
  }

  private static final class Lowerings {
    static final RuntimeLowering INSTANCE;
    static final Throwable FAILURE;

    static {
      RuntimeLowering found = null;
      Throwable failure = null;
      try {
        for (ClassLoader loader :
            new ClassLoader[] {Launch.class.getClassLoader(), defaultLoader()}) {
          for (RuntimeLowering lowering : ServiceLoader.load(RuntimeLowering.class, loader)) {
            found = lowering;
            break;
          }
          if (found != null) break;
        }
      } catch (ServiceConfigurationError e) {
        failure = e;
      }
      INSTANCE = found;
      FAILURE = failure;
    }
  }

  private static final ConcurrentHashMap<String, Object> LOWERED = new ConcurrentHashMap<>();

  static final AtomicLong LOWERINGS = new AtomicLong();

  private static LoadedLaunch loaded(RuntimeLowering.Compiled compiled) {
    return new LoadedLaunch(compiled.descriptor, compiled.binary, Launch.class.getClassLoader());
  }

  private static Map<String, LoadedLaunch> loaded(Map<String, RuntimeLowering.Compiled> compiled) {
    Map<String, LoadedLaunch> steps = new HashMap<>();
    compiled.forEach((role, step) -> steps.put(role, loaded(step)));
    return steps;
  }

  private static Object lowered(String key, Supplier<Object> compile) {
    return LOWERED.computeIfAbsent(
        key,
        k -> {
          LOWERINGS.incrementAndGet();
          try {
            return compile.get();
          } catch (PolyregionRuntimeException e) {
            return e.getMessage();
          }
        });
  }

  private static String descriptorOf(Class<?> cls) {
    Prim prim = Prim.of(cls);
    if (prim != null) return String.valueOf(prim.code);
    if (cls.isArray()) return "[" + descriptorOf(cls.getComponentType());
    return "L" + cls.getName().replace('.', '/') + ";";
  }

  private static String captureOf(Object value) {
    if (value instanceof ReflectedArray) return "R" + ((ReflectedArray) value).elementCode();
    return value == null ? "<null>" : descriptorOf(value.getClass());
  }

  private static String[] implParts(SerializedLambda lambda) {
    return new String[] {
      lambda.getImplClass(),
      lambda.getImplMethodName(),
      lambda.getImplMethodSignature(),
      Integer.toString(lambda.getImplMethodKind())
    };
  }

  private static String digest(String[] parts, byte[][] blobs) {
    MessageDigest digest = CompiledLaunch.messageDigest("SHA-256");
    for (String part : parts) {
      digest.update(part.getBytes(StandardCharsets.UTF_8));
      digest.update((byte) 0);
    }
    for (byte[] blob : blobs) {
      digest.update(blob);
      digest.update((byte) 0);
    }
    byte[] bytes = digest.digest();
    return CompiledLaunch.hex(bytes, bytes.length);
  }

  private static String digestOf(
      RuntimeLowering lowering, SerializedLambda lambda, byte[] implClass, Object[] captured) {
    List<String> parts = new ArrayList<>();
    parts.add(lowering.configuration());
    parts.addAll(Arrays.asList(implParts(lambda)));
    for (Object value : captured) parts.add(captureOf(value));
    return digest(parts.toArray(new String[0]), new byte[][] {implClass});
  }

  private static String chainDigestOf(
      RuntimeLowering lowering, String shape, SerializedLambda[] steps, ClassLoader loader) {
    List<String> parts = new ArrayList<>();
    parts.add(lowering.configuration());
    parts.add(shape);
    List<byte[]> blobs = new ArrayList<>();
    for (SerializedLambda lambda : steps) {
      parts.addAll(Arrays.asList(implParts(lambda)));
      blobs.add(classBytes(loader, lambda.getImplClass()));
    }
    return digest(parts.toArray(new String[0]), blobs.toArray(new byte[0][]));
  }

  public static byte[] lookupClassBytes(ClassLoader loader, String internalName) {
    String resource = internalName + ".class";
    InputStream in = loader.getResourceAsStream(resource);
    if (in == null) {
      try {
        in =
            Class.forName(internalName.replace('/', '.'), false, loader)
                .getResourceAsStream("/" + resource);
      } catch (ClassNotFoundException ignored) {
      }
    }
    if (in == null) return null;
    try (InputStream stream = in) {
      ByteArrayOutputStream out = new ByteArrayOutputStream();
      byte[] buffer = new byte[8192];
      for (int n = stream.read(buffer); n >= 0; n = stream.read(buffer)) out.write(buffer, 0, n);
      return out.toByteArray();
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  public static byte[] classBytes(ClassLoader loader, String internalName) {
    byte[] bytes = lookupClassBytes(loader, internalName);
    if (bytes == null)
      throw new PolyregionRuntimeException(
          "Cannot read the class file of `"
              + internalName.replace('/', '.')
              + "` from class loader `"
              + loader
              + "`");
    return bytes;
  }

  private static void trace(SerializedLambda lambda) {
    String file = System.getenv("POLYREGION_RUNTIME_TRACE");
    if (file == null || file.isEmpty()) return;
    try {
      Files.write(
          Paths.get(file),
          (lambda.getImplClass() + "." + lambda.getImplMethodName() + "\n")
              .getBytes(StandardCharsets.UTF_8),
          StandardOpenOption.CREATE,
          StandardOpenOption.APPEND);
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  public static Object lowerAtRuntime(Object callable, ClassLoader loader) {
    SerializedLambda lambda = serialised(callable);
    return lowerAtRuntime(lambda, loader, capturedOf(lambda));
  }

  @SuppressWarnings("unchecked")
  public static <R> R lowerAtRuntime(Function<R> callable, ClassLoader loader) {
    return (R) lowerAtRuntime((Object) callable, loader);
  }

  public static void lowerAtRuntime(Action callable, ClassLoader loader) {
    lowerAtRuntime((Object) callable, loader);
  }

  private static RuntimeLowering lowering(String what) {
    if (Lowerings.INSTANCE != null) return Lowerings.INSTANCE;
    if (Lowerings.FAILURE != null)
      throw new PolyregionRuntimeException(
          what
              + " and the runtime-java-jit artefact could not be loaded: "
              + Lowerings.FAILURE.getMessage());
    throw new PolyregionRuntimeException(
        what + "; add the runtime-java-jit artefact to the class path to lower it at run time");
  }

  public static Object lowerAtRuntime(
      SerializedLambda lambda, ClassLoader loader, Object[] captured) {
    RuntimeLowering lowering =
        lowering(
            "`"
                + lambda.getImplClass().replace('/', '.')
                + "."
                + lambda.getImplMethodName()
                + "` has no compiled launch");
    ClassLoader scope = loader != null ? loader : defaultLoader();
    String key = digestOf(lowering, lambda, classBytes(scope, lambda.getImplClass()), captured);
    Object entry =
        lowered(
            key,
            () -> {
              trace(lambda);
              return loaded(lowering.lower(lambda, scope));
            });
    if (entry instanceof String) throw new PolyregionRuntimeException((String) entry);
    return region((LoadedLaunch) entry, captured);
  }

  static Object chain(
      Class<?> home,
      String shape,
      String role,
      Context context,
      Object[] args,
      Object[] values,
      Object[] stored) {
    RuntimeLowering lowering = lowering("a stored stream chain has no compiled launch");
    ClassLoader scope = home.getClassLoader() != null ? home.getClassLoader() : defaultLoader();
    SerializedLambda[] lambdas = new SerializedLambda[stored.length];
    int captures = 0;
    for (int i = 0; i < stored.length; i++) {
      lambdas[i] = serialised(stored[i]);
      captures += lambdas[i].getCapturedArgCount();
    }
    String key = chainDigestOf(lowering, shape, lambdas, scope);
    Object entry =
        lowered(
            key,
            () -> {
              for (SerializedLambda lambda : lambdas) trace(lambda);
              return loaded(lowering.lowerChain(shape, lambdas, scope));
            });
    if (entry instanceof String) throw new PolyregionRuntimeException((String) entry);
    Object[] captured = new Object[values.length + captures];
    System.arraycopy(values, 0, captured, 0, Math.min(2, values.length));
    int at = 2;
    for (SerializedLambda lambda : lambdas)
      for (int c = 0; c < lambda.getCapturedArgCount(); c++)
        captured[at++] = lambda.getCapturedArg(c);
    if (values.length > 2) System.arraycopy(values, 2, captured, at, values.length - 2);
    @SuppressWarnings("unchecked")
    Map<String, LoadedLaunch> steps = (Map<String, LoadedLaunch>) entry;
    return step(steps.get(role), role, context, args, captured);
  }

  private static Object region(LoadedLaunch launch, Object[] captured) {
    supported(launch);
    Object[][] each = new Object[launch.descriptor.arguments.size()][];
    each[launch.descriptor.arguments.size() - 1] = captured;
    return execute(launch, null, new Object[launch.descriptor.arguments.size()], each);
  }

  private static Object execute(
      LoadedLaunch launch, Context context, Object[] args, Object[][] captured) {
    Context ctx = context != null ? context : Context.current();
    LaunchDescriptor descriptor = launch.descriptor;
    LaunchBundle bundle = launch.select(ctx);
    bundle.load();

    List<Long> pointers = new ArrayList<>();
    ReflectedSet reflected = new ReflectedSet(ctx);
    ByteBuffer cell = null;
    ByteBuffer regionCell =
        descriptor.regionResult == null ? null : Marshal.allocate(descriptor.regionResult.size);
    try (Marshal m =
        Marshal.inPlace(
            ctx,
            launch.codecs,
            Natives.PLATFORMS::directBufferFromPointer,
            root -> ctx.residency().devicePointer(root))) {
      for (Object arg : args) reflected.add(arg);
      for (Object[] captureGroup : captured)
        if (captureGroup != null) for (Object value : captureGroup) reflected.add(value);
      reflected.prepare();
      EnvironmentWriter environments = new EnvironmentWriter(m, ctx, regionCell);
      for (int i = 0; i < descriptor.arguments.size(); i++) {
        LaunchDescriptor.Argument argument = descriptor.arguments.get(i);
        switch (argument.form) {
          case SCALAR:
            pointers.add(stageScalar(m, argument.prim, args[i]));
            break;
          case LITERAL:
            pointers.add(stageScalar(m, argument.prim, argument.literal));
            break;
          case ARRAY:
            pointers.add(
                args[i] instanceof ReflectedArray
                    ? ((ReflectedArray) args[i]).address()
                    : m.array(args[i]));
            break;
          case CALLABLE:
            if (argument.environmentSize > 0)
              pointers.add(environments.stage(argument, captured[i]));
            break;
        }
      }
      if (descriptor.result != null) {
        cell = Marshal.allocate(descriptor.result.size);
        pointers.add(m.stage(cell));
      }
      byte[] types = new byte[pointers.size()];
      Arrays.fill(types, Type.PTR.value());
      ByteBuffer data = ByteBuffer.allocate(8 * types.length).order(ByteOrder.nativeOrder());
      for (long pointer : pointers) data.putLong(pointer);
      if (afterPack != null) afterPack.run();
      try {
        bundle.call(ctx, descriptor.entry, types, data.array());
        m.settle();
        reflected.read();
      } finally {
        reflected.fence();
      }
      for (StaticBinding binding : environments.statics) binding.writeBack();
    }
    if (regionCell != null) return descriptor.regionResult.get(regionCell, 0);
    return cell == null ? null : descriptor.result.get(cell, 0);
  }

  private static long stageScalar(Marshal m, Prim prim, Object value) {
    ByteBuffer scalar = Marshal.allocate(prim.size);
    prim.put(scalar, 0, value);
    return m.stage(scalar);
  }

  private static final class EnvironmentWriter {
    final List<StaticBinding> statics = new ArrayList<>();
    private final Marshal marshal;
    private final Context context;
    private final ByteBuffer regionCell;

    EnvironmentWriter(Marshal marshal, Context context, ByteBuffer regionCell) {
      this.marshal = marshal;
      this.context = context;
      this.regionCell = regionCell;
    }

    long stage(LaunchDescriptor.Argument callable, Object[] captured) {
      ByteBuffer environment = Marshal.allocate(callable.environmentSize);
      for (LaunchDescriptor.EnvironmentField field : callable.environment) {
        LaunchDescriptor.Source source = field.source;
        switch (source.form) {
          case SCALAR:
            Object value = captured[source.capture];
            source.prim.put(
                environment,
                field.offset,
                value instanceof Enum ? (Object) ((Enum<?>) value).ordinal() : value);
            break;
          case LENGTH:
            environment.putInt(field.offset, lengthOf(captured[source.capture]));
            break;
          default:
            environment.putLong(field.offset, pointerOf(source, captured));
        }
      }
      return marshal.stage(environment);
    }

    private long pointerOf(LaunchDescriptor.Source source, Object[] captured) {
      switch (source.form) {
        case RESULT:
          return marshal.stage(regionCell);
        case STATIC:
          StaticBinding binding = StaticBinding.of(source.staticField);
          statics.add(binding);
          return marshal.array(binding.box);
        case ROW_LENGTHS:
          Object rows = captured[source.capture];
          return rows == null ? 0L : marshal.array(rowLengthsOf((Object[]) rows));
        case REFERENCE:
          Object value = captured[source.capture];
          if (value == null) return 0L;
          if (value instanceof ReflectedArray)
            return ReflectedSet.address(context, (ReflectedArray) value);
          return value.getClass().isArray() ? marshal.array(value) : marshal.instance(value);
        default:
          throw new AssertionError(source.form);
      }
    }
  }

  private static int lengthOf(Object array) {
    if (array == null) return 0;
    return array instanceof ReflectedArray
        ? ((ReflectedArray) array).length()
        : Array.getLength(array);
  }

  private static int[] rowLengthsOf(Object[] rows) {
    int[] lengths = new int[rows.length];
    for (int r = 0; r < rows.length; r++) lengths[r] = lengthOf(rows[r]);
    return lengths;
  }
}
