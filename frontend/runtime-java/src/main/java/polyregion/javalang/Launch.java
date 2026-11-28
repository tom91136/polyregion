package polyregion.javalang;

import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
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
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.ServiceConfigurationError;
import java.util.ServiceLoader;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;
import polyregion.jvm.compiler.Target;
import polyregion.jvm.runtime.CapabilityGapException;
import polyregion.jvm.runtime.Context;
import polyregion.jvm.runtime.LoadOutcome;
import polyregion.jvm.runtime.ModuleImage;
import polyregion.jvm.runtime.Platforms;
import polyregion.jvm.runtime.PolyregionRuntimeException;
import polyregion.jvm.runtime.ReflectedArray;
import polyregion.jvm.runtime.Type;
import polyregion.jvm.twin.Layout;
import polyregion.jvm.twin.Marshal;
import polyregion.jvm.twin.Twin;
import polyregion.jvm.twin.TwinException;
import polyregion.jvm.twin.Twins;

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

  static PolyregionRuntimeException refusal(String message, Iterable<LoadOutcome> outcomes) {
    LoadOutcome worst = null;
    for (LoadOutcome outcome : outcomes)
      if (worst == null || outcome.value() > worst.value()) worst = outcome;
    return worst == LoadOutcome.LACKS ? new CapabilityGapException(message) : new PolyregionRuntimeException(message);
  }

  private static final class Group {
    final String program;
    final byte[] hostObject;
    final ModuleImage[] modules;

    Group(String program, byte[] hostObject, ModuleImage[] modules) {
      this.program = program;
      this.hostObject = hostObject;
      this.modules = modules;
    }
  }

  private static final class Field {
    final int offset;
    final char kind;
    final String source;

    Field(int offset, char kind, String source) {
      this.offset = offset;
      this.kind = kind;
      this.source = source;
    }

    int capture() {
      return Integer.parseInt(source);
    }
  }

  private static final class Spec {
    final char shape;
    final char code;
    final int size;
    final Field[] fields;
    final long value;

    Spec(char shape, char code, int size, Field[] fields, long value) {
      this.shape = shape;
      this.code = code;
      this.size = size;
      this.fields = fields;
      this.value = value;
    }
  }

  private static final class Plan {
    final String unsupported;
    final String entry;
    final char result;
    final char regionResult;
    final Spec[] specs;
    final Group[] groups;
    final Twins twins;

    Plan(
        String unsupported,
        String entry,
        char result,
        char regionResult,
        Spec[] specs,
        Group[] groups,
        Twins twins) {
      this.unsupported = unsupported;
      this.entry = entry;
      this.result = result;
      this.regionResult = regionResult;
      this.specs = specs;
      this.groups = groups;
      this.twins = twins;
    }

    Group select(Context context) {
      Group chosen = null;
      List<LoadOutcome> refusals = new ArrayList<>();
      for (Group group : groups)
        if (group.modules.length == 0) {
          if (chosen == null) chosen = group;
        } else {
          int found = context.select(group.modules);
          if (found >= 0) return group;
          refusals.add(LoadOutcome.VALUES[-found]);
        }
      if (chosen == null)
        throw refusal("No compiled variant of `" + entry + "` accepts " + context, refusals);
      return chosen;
    }
  }

  private static final ClassValue<Plan> PLANS =
      new ClassValue<Plan>() {
        @Override
        protected Plan computeValue(Class<?> site) {
          return decode(create(site));
        }
      };

  private static final ClassValue<ConcurrentHashMap<String, Class<?>>> SITES =
      new ClassValue<ConcurrentHashMap<String, Class<?>>>() {
        @Override
        protected ConcurrentHashMap<String, Class<?>> computeValue(Class<?> home) {
          return new ConcurrentHashMap<>();
        }
      };

  static Runnable afterPack;

  private static final Set<String> LOADED = ConcurrentHashMap.newKeySet();

  private static final ReentrantLock LOAD_LOCK = new ReentrantLock();

  private static final ClassValue<MethodHandle> REPLACE =
      new ClassValue<MethodHandle>() {
        @Override
        protected MethodHandle computeValue(Class<?> callable) {
          return writeReplace(callable);
        }
      };

  private static Target target(byte value) {
    for (Target t : Target.VALUES) if (t.value() == value) return t;
    throw new IllegalStateException("Unknown target " + value);
  }

  private static Group[] decodeGroups(byte[] bytes) {
    try (DataInputStream in = new DataInputStream(new ByteArrayInputStream(bytes))) {
      Group[] groups = new Group[in.readInt()];
      for (int g = 0; g < groups.length; g++) {
        String program = in.readUTF();
        byte[] host = new byte[in.readInt()];
        in.readFully(host);
        ModuleImage[] modules = new ModuleImage[in.readInt()];
        for (int m = 0; m < modules.length; m++) {
          String name = in.readUTF();
          byte target = in.readByte();
          String[] features = new String[in.readInt()];
          for (int f = 0; f < features.length; f++) features[f] = in.readUTF();
          byte[] image = new byte[in.readInt()];
          in.readFully(image);
          modules[m] = new ModuleImage(name, target(target), features, image);
        }
        groups[g] = new Group(program, host, modules);
      }
      return groups;
    } catch (IOException e) {
      throw new IllegalStateException("Malformed launch groups", e);
    }
  }

  private static Plan decode(LaunchSite site) {
    String descriptor = site.descriptor();
    if (descriptor.startsWith("!"))
      return new Plan(
          descriptor.substring(1),
          "",
          'V',
          'V',
          new Spec[0],
          new Group[0],
          Twins.decode(Layout.encodeAll(Collections.<Layout>emptyList())));
    String[] parts = descriptor.split("\\|", 6);
    if (parts.length != 6) throw new IllegalStateException("Malformed descriptor: " + descriptor);
    String[] args = parts[2].isEmpty() ? new String[0] : parts[2].split(";");
    Spec[] specs = new Spec[args.length];
    for (int i = 0; i < args.length; i++) {
      String arg = args[i];
      switch (arg.charAt(0)) {
        case 'P':
        case 'A':
          specs[i] = new Spec(arg.charAt(0), arg.charAt(1), 0, new Field[0], 0);
          break;
        case 'L':
          specs[i] = new Spec('L', arg.charAt(1), 0, new Field[0], Long.parseLong(arg.substring(2)));
          break;
        case 'C':
          int colon = arg.indexOf(':');
          int size = Integer.parseInt(arg.substring(1, colon));
          String body = arg.substring(colon + 1);
          String[] fields = body.isEmpty() ? new String[0] : body.split(",");
          Field[] decoded = new Field[fields.length];
          for (int f = 0; f < fields.length; f++) {
            String field = fields[f];
            int kind = 0;
            while (Character.isDigit(field.charAt(kind))) kind++;
            decoded[f] =
                new Field(
                    Integer.parseInt(field.substring(0, kind)),
                    field.charAt(kind),
                    field.substring(kind + 1));
          }
          specs[i] = new Spec('C', 'V', size, decoded, 0);
          break;
        default:
          throw new IllegalStateException("Malformed descriptor: " + descriptor);
      }
    }
    return new Plan(
        null,
        parts[0],
        parts[1].charAt(0),
        parts[3].charAt(0),
        specs,
        decodeGroups(site.binary()),
        twinsOf(site, parts[4], parts[5]));
  }

  private static Twins twinsOf(LaunchSite site, String layouts, String generated) {
    Twins twins = Twins.decode(layouts);
    if (!generated.isEmpty())
      for (String name : generated.split(","))
        try {
          twins.add(
              (Twin)
                  Class.forName(name, true, site.getClass().getClassLoader())
                      .getConstructor(Twins.class)
                      .newInstance(twins));
        } catch (ReflectiveOperationException e) {
          throw new TwinException("Cannot create the generated twin " + name, e);
        }
    return twins;
  }

  private static Class<?> siteClass(String name, ClassLoader loader) {
    try {
      return Class.forName(name, true, loader);
    } catch (ClassNotFoundException e) {
      throw new RuntimeException(
          "Cannot find the launch site class "
              + name
              + "; is the polyregion annotation processor on the compiler's processor path, and is the call inside"
              + " an ordinary method?",
          e);
    }
  }

  private static LaunchSite create(Class<?> site) {
    try {
      return site.asSubclass(LaunchSite.class).getDeclaredConstructor().newInstance();
    } catch (ReflectiveOperationException e) {
      throw new RuntimeException("Cannot create the launch site " + site.getName(), e);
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

  private static void put(ByteBuffer b, int at, char code, Object v) {
    switch (code) {
      case 'I':
        b.putInt(at, (Integer) v);
        break;
      case 'J':
        b.putLong(at, (Long) v);
        break;
      case 'F':
        b.putFloat(at, (Float) v);
        break;
      case 'D':
        b.putDouble(at, (Double) v);
        break;
      case 'S':
        b.putShort(at, (Short) v);
        break;
      case 'B':
        b.put(at, (Byte) v);
        break;
      case 'C':
        b.putChar(at, (Character) v);
        break;
      case 'Z':
        b.put(at, (byte) ((Boolean) v ? 1 : 0));
        break;
      default:
        throw new IllegalStateException("Unknown scalar code `" + code + "`");
    }
  }

  private static int sizeOf(char code) {
    switch (code) {
      case 'I':
      case 'F':
        return 4;
      case 'J':
      case 'D':
        return 8;
      case 'S':
      case 'C':
        return 2;
      case 'B':
      case 'Z':
        return 1;
      case 'V':
        return 0;
      default:
        throw new IllegalStateException("Unknown scalar code `" + code + "`");
    }
  }

  private static Object get(ByteBuffer b, char code) {
    switch (code) {
      case 'I':
        return b.getInt(0);
      case 'J':
        return b.getLong(0);
      case 'F':
        return b.getFloat(0);
      case 'D':
        return b.getDouble(0);
      case 'S':
        return b.getShort(0);
      case 'B':
        return b.get(0);
      case 'C':
        return b.getChar(0);
      case 'Z':
        return b.get(0) != 0;
      default:
        throw new IllegalStateException("Unknown scalar code `" + code + "`");
    }
  }

  private static void ensureLoaded(Group group) {
    if (LOADED.contains(group.program)) return;
    LOAD_LOCK.lock();
    try {
      if (!LOADED.contains(group.program)) {
        if (!Context.hostProgramLoaded(group.program))
          Context.loadHostProgram(group.program, group.hostObject);
        LOADED.add(group.program);
      }
    } finally {
      LOAD_LOCK.unlock();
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

  private static Class<?> siteOfCaller(String name) {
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
    return siteClass(name, defaultLoader());
  }

  public static Object call(String identity, Context context, Object[] args) {
    SerializedLambda[] lambdas = new SerializedLambda[args.length];
    List<String> parts = new ArrayList<>();
    ClassLoader loader = null;
    for (int i = 0; i < args.length; i++) {
      Object arg = args[i];
      if (arg == null)
        throw new IllegalArgumentException("Argument " + i + " of `" + identity + "` is null");
      String code = LaunchSite.codeOf(arg);
      if (!code.isEmpty()) parts.add(code);
      else {
        lambdas[i] = serialised(arg);
        parts.add("@" + lambdas[i].getImplClass() + "." + lambdas[i].getImplMethodName());
        if (loader == null && !(arg instanceof SugarCallable)) loader = arg.getClass().getClassLoader();
      }
    }
    String name = LaunchSite.nameOf(identity, parts);
    Plan plan = PLANS.get(loader != null ? siteClass(name, loader) : siteOfCaller(name));
    if (plan.unsupported != null) throw new UnsupportedOperationException(plan.unsupported);
    if (plan.specs.length != args.length)
      throw new IllegalStateException(
          "`" + identity + "` was compiled for " + plan.specs.length + " arguments, called with " + args.length);

    Object[][] captured = new Object[args.length][];
    for (int i = 0; i < args.length; i++)
      if (lambdas[i] != null) {
        captured[i] = new Object[lambdas[i].getCapturedArgCount()];
        for (int c = 0; c < captured[i].length; c++) captured[i][c] = lambdas[i].getCapturedArg(c);
      }
    return execute(plan, context, args, captured);
  }

  public static Object callSugar(String identity, Context context, Object[] args, int rank, int map) {
    long total = 1;
    Object[] extents = new Object[rank];
    for (int i = 0; i < rank; i++) {
      extents[i] = args[i];
      total = Math.multiplyExact(total, ((Number) args[i]).longValue());
    }
    Object[] rest = Arrays.copyOfRange(args, rank, args.length);
    rest[map] = new SugarCallable(serialised(rest[map]), rank, extents);
    Object[] expanded = new Object[rest.length + 1];
    expanded[0] = total;
    System.arraycopy(rest, 0, expanded, 1, rest.length);
    return call(identity, context, expanded);
  }

  static Object step(Class<?> home, String name, Context context, Object[] args, Object[] captured) {
    Plan plan =
        PLANS.get(SITES.get(home).computeIfAbsent(name, site -> siteClass(site, home.getClassLoader())));
    if (plan.unsupported != null) throw new UnsupportedOperationException(plan.unsupported);
    if (plan.specs.length != args.length)
      throw new IllegalStateException(
          "`" + name + "` was compiled for " + plan.specs.length + " arguments, called with " + args.length);
    Object[][] each = new Object[args.length][];
    java.util.Arrays.fill(each, captured);
    return execute(plan, context, args, each);
  }

  static Object region(LaunchSite site, Object[] captured) {
    return region(PLANS.get(site.getClass()), captured);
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

  private static String descriptorOf(Class<?> cls) {
    if (cls == boolean.class) return "Z";
    if (cls == byte.class) return "B";
    if (cls == char.class) return "C";
    if (cls == short.class) return "S";
    if (cls == int.class) return "I";
    if (cls == long.class) return "J";
    if (cls == float.class) return "F";
    if (cls == double.class) return "D";
    if (cls.isArray()) return "[" + descriptorOf(cls.getComponentType());
    return "L" + cls.getName().replace('.', '/') + ";";
  }

  private static String captureOf(Object value) {
    if (value instanceof ReflectedArray) return "R" + ((ReflectedArray) value).elementCode();
    return value == null ? "<null>" : descriptorOf(value.getClass());
  }

  private static String digestOf(
      RuntimeLowering lowering, SerializedLambda lambda, byte[] implClass, Object[] captured) {
    try {
      MessageDigest digest = MessageDigest.getInstance("SHA-256");
      for (String part :
          new String[] {
            lowering.configuration(),
            lambda.getImplClass(),
            lambda.getImplMethodName(),
            lambda.getImplMethodSignature(),
            Integer.toString(lambda.getImplMethodKind())
          }) {
        digest.update(part.getBytes(StandardCharsets.UTF_8));
        digest.update((byte) 0);
      }
      digest.update(implClass);
      digest.update((byte) 0);
      for (Object value : captured) {
        digest.update(captureOf(value).getBytes(StandardCharsets.UTF_8));
        digest.update((byte) 0);
      }
      StringBuilder hex = new StringBuilder();
      for (byte b : digest.digest()) hex.append(String.format("%02x", b));
      return hex.toString();
    } catch (NoSuchAlgorithmException e) {
      throw new AssertionError(e);
    }
  }

  private static String chainDigestOf(
      RuntimeLowering lowering, String shape, SerializedLambda[] steps, ClassLoader loader) {
    try {
      MessageDigest digest = MessageDigest.getInstance("SHA-256");
      for (String part : new String[] {lowering.configuration(), shape}) {
        digest.update(part.getBytes(StandardCharsets.UTF_8));
        digest.update((byte) 0);
      }
      for (SerializedLambda lambda : steps) {
        for (String part :
            new String[] {
              lambda.getImplClass(),
              lambda.getImplMethodName(),
              lambda.getImplMethodSignature(),
              Integer.toString(lambda.getImplMethodKind())
            }) {
          digest.update(part.getBytes(StandardCharsets.UTF_8));
          digest.update((byte) 0);
        }
        digest.update(classBytes(loader, lambda.getImplClass()));
        digest.update((byte) 0);
      }
      StringBuilder hex = new StringBuilder();
      for (byte b : digest.digest()) hex.append(String.format("%02x", b));
      return hex.toString();
    } catch (NoSuchAlgorithmException e) {
      throw new AssertionError(e);
    }
  }

  public static byte[] lookupClassBytes(ClassLoader loader, String internalName) {
    String resource = internalName + ".class";
    InputStream in = loader.getResourceAsStream(resource);
    if (in == null) {
      try {
        in = Class.forName(internalName.replace('/', '.'), false, loader).getResourceAsStream("/" + resource);
      } catch (ClassNotFoundException ignored) {
      }
    }
    if (in == null) return null;
    try (InputStream stream = in) {
      java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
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

  public static Object runtime(Object callable, ClassLoader loader) {
    SerializedLambda lambda = serialised(callable);
    Object[] captured = new Object[lambda.getCapturedArgCount()];
    for (int i = 0; i < captured.length; i++) captured[i] = lambda.getCapturedArg(i);
    return runtime(lambda, loader, captured);
  }

  @SuppressWarnings("unchecked")
  public static <R> R runtime(Function<R> callable, ClassLoader loader) {
    return (R) runtime((Object) callable, loader);
  }

  public static void runtime(Action callable, ClassLoader loader) {
    runtime((Object) callable, loader);
  }

  public static Object runtime(SerializedLambda lambda, ClassLoader loader, Object[] captured) {
    RuntimeLowering lowering = Lowerings.INSTANCE;
    if (lowering == null) {
      String what =
          "`"
              + lambda.getImplClass().replace('/', '.')
              + "."
              + lambda.getImplMethodName()
              + "` has no launch site";
      if (Lowerings.FAILURE != null)
        throw new PolyregionRuntimeException(
            what
                + " and the runtime-java-jit artefact could not be loaded: "
                + Lowerings.FAILURE.getMessage());
      throw new PolyregionRuntimeException(
          what
              + " generated at compile time; add the runtime-java-jit artefact to the class path to"
              + " lower it at run time");
    }
    ClassLoader scope = loader != null ? loader : defaultLoader();
    String key = digestOf(lowering, lambda, classBytes(scope, lambda.getImplClass()), captured);
    Object entry =
        LOWERED.computeIfAbsent(
            key,
            k -> {
              LOWERINGS.incrementAndGet();
              trace(lambda);
              try {
                RuntimeLowering.Compiled compiled = lowering.lower(lambda, scope);
                return decode(
                    new LaunchSite() {
                      @Override
                      public String descriptor() {
                        return compiled.descriptor;
                      }

                      @Override
                      public byte[] binary() {
                        return compiled.binary;
                      }
                    });
              } catch (PolyregionRuntimeException e) {
                return e.getMessage();
              }
            });
    if (entry instanceof String) throw new PolyregionRuntimeException((String) entry);
    return region((Plan) entry, captured);
  }

  static Object chain(
      Class<?> home,
      String shape,
      String role,
      Context context,
      Object[] args,
      Object[] values,
      Object[] stored) {
    RuntimeLowering lowering = Lowerings.INSTANCE;
    if (lowering == null) {
      String what = "a stored stream chain has no launch site";
      if (Lowerings.FAILURE != null)
        throw new PolyregionRuntimeException(
            what + " and the runtime-java-jit artefact could not be loaded: " + Lowerings.FAILURE.getMessage());
      throw new PolyregionRuntimeException(
          what + "; add the runtime-java-jit artefact to the class path to lower it at run time");
    }
    ClassLoader scope = home.getClassLoader() != null ? home.getClassLoader() : defaultLoader();
    SerializedLambda[] lambdas = new SerializedLambda[stored.length];
    int captures = 0;
    for (int i = 0; i < stored.length; i++) {
      lambdas[i] = serialised(stored[i]);
      captures += lambdas[i].getCapturedArgCount();
    }
    String key = chainDigestOf(lowering, shape, lambdas, scope);
    Object entry =
        LOWERED.computeIfAbsent(
            key,
            k -> {
              LOWERINGS.incrementAndGet();
              for (SerializedLambda lambda : lambdas) trace(lambda);
              try {
                RuntimeLowering.ChainCompiled compiled = lowering.lowerChain(shape, lambdas, scope);
                Map<String, Plan> plans = new HashMap<>();
                for (int i = 0; i < compiled.roles.length; i++) {
                  final String descriptor = compiled.descriptors[i];
                  final byte[] binary = compiled.binaries[i];
                  plans.put(
                      compiled.roles[i],
                      decode(
                          new LaunchSite() {
                            @Override
                            public String descriptor() {
                              return descriptor;
                            }

                            @Override
                            public byte[] binary() {
                              return binary;
                            }
                          }));
                }
                return plans;
              } catch (PolyregionRuntimeException e) {
                return e.getMessage();
              }
            });
    if (entry instanceof String) throw new PolyregionRuntimeException((String) entry);
    @SuppressWarnings("unchecked")
    Map<String, Plan> plans = (Map<String, Plan>) entry;
    Plan plan = plans.get(role);
    if (plan == null)
      throw new PolyregionRuntimeException("No compiled step `" + role + "` for shape `" + shape + "`");
    if (plan.specs.length != args.length)
      throw new IllegalStateException(
          "`" + role + "` was compiled for " + plan.specs.length + " arguments, called with " + args.length);
    Object[] captured = new Object[values.length + captures];
    System.arraycopy(values, 0, captured, 0, Math.min(2, values.length));
    int at = 2;
    for (SerializedLambda lambda : lambdas)
      for (int c = 0; c < lambda.getCapturedArgCount(); c++) captured[at++] = lambda.getCapturedArg(c);
    if (values.length > 2) System.arraycopy(values, 2, captured, at, values.length - 2);
    Object[][] each = new Object[plan.specs.length][];
    java.util.Arrays.fill(each, captured);
    return execute(plan, context, args, each);
  }

  private static Object region(Plan plan, Object[] captured) {
    if (plan.unsupported != null) throw new UnsupportedOperationException(plan.unsupported);
    Object[][] each = new Object[plan.specs.length][];
    each[plan.specs.length - 1] = captured;
    return execute(plan, null, new Object[plan.specs.length], each);
  }

  private static Object execute(Plan plan, Context context, Object[] args, Object[][] captured) {
    Context ctx = context != null ? context : Context.current();
    Group group = plan.select(ctx);
    ensureLoaded(group);

    List<Long> pointers = new ArrayList<>();
    List<StaticBinding> statics = new ArrayList<>();
    java.util.Map<Long, ReflectedArray> reflected = new java.util.LinkedHashMap<>();
    ByteBuffer cell = null;
    ByteBuffer regionCell = null;
    try (Marshal m =
        Marshal.inPlace(
            ctx,
            plan.twins,
            new Marshal.HostView() {
              @Override
              public ByteBuffer view(long pointer, long size) {
                return Natives.PLATFORMS.directBufferFromPointer(pointer, size);
              }
            })) {
      for (Object arg : args) collectReflected(arg, ctx, reflected);
      for (Object[] captureGroup : captured)
        if (captureGroup != null) for (Object value : captureGroup) collectReflected(value, ctx, reflected);
      for (ReflectedArray array : reflected.values()) ctx.prepareHost(array.address(), array.bytes());
      for (int i = 0; i < plan.specs.length; i++) {
        Spec spec = plan.specs[i];
        switch (spec.shape) {
          case 'P':
          case 'L':
            {
              ByteBuffer scalar = Marshal.allocate(sizeOf(spec.code));
              put(scalar, 0, spec.code, spec.shape == 'L' ? literal(spec) : args[i]);
              pointers.add(m.stage(scalar));
              break;
            }
          case 'A':
            pointers.add(args[i] instanceof ReflectedArray ? ((ReflectedArray) args[i]).address() : m.array(args[i]));
            break;
          default:
            if (spec.size > 0) {
              ByteBuffer env = Marshal.allocate(spec.size);
              for (Field field : spec.fields) {
                switch (field.kind) {
                  case 'r':
                    regionCell = Marshal.allocate(sizeOf(plan.regionResult));
                    env.putLong(field.offset, m.stage(regionCell));
                    break;
                  case 'a':
                    {
                      Object value = captured[i][field.capture()];
                      env.putLong(field.offset, value == null ? 0L : pointerOf(m, value, ctx));
                      break;
                    }
                  case 'l':
                    {
                      Object value = captured[i][field.capture()];
                      env.putInt(
                          field.offset,
                          value == null
                              ? 0
                              : value instanceof ReflectedArray
                                  ? ((ReflectedArray) value).length()
                                  : Array.getLength(value));
                      break;
                    }
                  case 'R':
                    {
                      Object value = captured[i][field.capture()];
                      env.putLong(field.offset, value == null ? 0L : m.array(rowLengthsOf((Object[]) value)));
                      break;
                    }
                  case 's':
                    {
                      StaticBinding binding = StaticBinding.of(field.source);
                      statics.add(binding);
                      env.putLong(field.offset, m.array(binding.box));
                      break;
                    }
                  default:
                    {
                      Object value = captured[i][field.capture()];
                      put(env, field.offset, field.kind, value instanceof Enum ? ((Enum<?>) value).ordinal() : value);
                    }
                }
              }
              pointers.add(m.stage(env));
            }
        }
      }
      if (plan.result != 'V') {
        cell = Marshal.allocate(sizeOf(plan.result));
        pointers.add(m.stage(cell));
      }
      byte[] types = new byte[pointers.size()];
      java.util.Arrays.fill(types, Type.PTR.value());
      ByteBuffer data = ByteBuffer.allocate(8 * types.length).order(ByteOrder.nativeOrder());
      for (long pointer : pointers) data.putLong(pointer);
      if (afterPack != null) afterPack.run();
      try {
        ctx.callHost(group.modules, group.program, plan.entry, types, data.array());
        m.settle();
        for (ReflectedArray array : reflected.values()) ctx.readHost(array.address());
      } finally {
        for (ReflectedArray array : reflected.values()) Context.reachable(array);
      }
      for (StaticBinding binding : statics) binding.writeBack();
    }
    if (regionCell != null) return get(regionCell, plan.regionResult);
    return cell == null ? null : get(cell, plan.result);
  }

  private static void collectReflected(Object value, Context context, java.util.Map<Long, ReflectedArray> into) {
    if (value instanceof ReflectedArray) {
      ReflectedArray array = (ReflectedArray) value;
      array.requireContext(context);
      into.putIfAbsent(array.address(), array);
    }
  }

  private static long pointerOf(Marshal m, Object value, Context context) {
    if (value instanceof ReflectedArray) {
      ReflectedArray array = (ReflectedArray) value;
      array.requireContext(context);
      return array.address();
    }
    return value.getClass().isArray() ? m.array(value) : m.instance(value);
  }

  private static int[] rowLengthsOf(Object[] rows) {
    int[] lengths = new int[rows.length];
    for (int r = 0; r < rows.length; r++) lengths[r] = rows[r] == null ? 0 : Array.getLength(rows[r]);
    return lengths;
  }

  private static Object literal(Spec spec) {
    switch (spec.code) {
      case 'I':
        return (int) spec.value;
      case 'J':
        return spec.value;
      default:
        throw new IllegalStateException("Unsupported literal code `" + spec.code + "`");
    }
  }
}
