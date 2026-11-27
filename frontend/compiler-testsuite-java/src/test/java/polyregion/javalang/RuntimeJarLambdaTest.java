package polyregion.javalang;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.lang.invoke.SerializedLambda;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.jar.JarEntry;
import java.util.jar.JarFile;
import java.util.jar.JarOutputStream;
import java.util.stream.Stream;
import javax.tools.JavaCompiler;
import javax.tools.ToolProvider;
import org.junit.AfterClass;
import org.junit.BeforeClass;
import org.junit.Test;
import polyregion.jvm.runtime.PolyregionRuntimeException;

public class RuntimeJarLambdaTest {

  private static final String INITIALISED = "polyregion.jar.lambda.initialized";

  private static Path work;

  @BeforeClass
  public static void createWork() throws IOException {
    work = Files.createTempDirectory("polyregion-runtime-jar-lambda");
  }

  @AfterClass
  public static void cleanUp() throws IOException {
    try (Stream<Path> paths = Files.walk(work)) {
      paths.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
        try {
          Files.deleteIfExists(p);
        } catch (IOException e) {
          throw new UncheckedIOException(e);
        }
      });
    }
  }

  private static String kernel(int delta) {
    return String.join(
        "\n",
        "package external;",
        "import polyregion.javalang.OffloadRunnable;",
        "public final class JarKernels {",
        "  static { System.setProperty(\"" + INITIALISED + "\", \"yes\"); }",
        "  public static OffloadRunnable scale(int[] xs, int k) {",
        "    return () -> { for (int i = 0; i < 8; i++) xs[i] = xs[i] * k + i + " + delta + "; };",
        "  }",
        "}",
        "");
  }

  private static Path jarOf(String name, String source) throws IOException {
    Path dir = Files.createDirectories(work.resolve(name));
    Path sourceDir = Files.createDirectories(dir.resolve("src").resolve("external"));
    Path classes = Files.createDirectories(dir.resolve("classes"));
    Path sourceFile = sourceDir.resolve("JarKernels.java");
    Files.write(sourceFile, source.getBytes("UTF-8"));
    JavaCompiler javac = ToolProvider.getSystemJavaCompiler();
    assertNotNull("No system Java compiler", javac);
    int status =
        javac.run(
            null,
            null,
            null,
            "-proc:none",
            "-nowarn",
            "-cp",
            System.getProperty("polyregion.hostClasspath"),
            "-d",
            classes.toString(),
            sourceFile.toString());
    assertEquals("javac failed", 0, status);
    Path jar = dir.resolve("JarKernels.jar");
    try (JarOutputStream out = new JarOutputStream(Files.newOutputStream(jar));
        Stream<Path> paths = Files.walk(classes)) {
      paths.filter(Files::isRegularFile).forEach(p -> {
        String entry = classes.relativize(p).toString().replace('\\', '/');
        try {
          out.putNextEntry(new JarEntry(entry));
          Files.copy(p, out);
          out.closeEntry();
        } catch (IOException e) {
          throw new UncheckedIOException(e);
        }
      });
    }
    return jar;
  }

  private static final class HiddenResourceLoader extends ClassLoader {
    HiddenResourceLoader(ClassLoader parent) {
      super(parent);
    }

    @Override
    public InputStream getResourceAsStream(String name) {
      return null;
    }
  }

  private static SerializedLambda serialised(OffloadRunnable f) throws Exception {
    for (Class<?> c = f.getClass(); c != null; c = c.getSuperclass()) {
      try {
        Method m = c.getDeclaredMethod("writeReplace");
        m.setAccessible(true);
        return (SerializedLambda) m.invoke(f);
      } catch (NoSuchMethodException ignored) {
      }
    }
    throw new AssertionError("no writeReplace on " + f.getClass().getName());
  }

  private static OffloadRunnable lambda(ClassLoader loader) throws Exception {
    return (OffloadRunnable)
        loader
            .loadClass("external.JarKernels")
            .getMethod("scale", int[].class, int.class)
            .invoke(null, new int[8], 3);
  }

  private static SerializedLambda retarget(SerializedLambda from, Class<?> capturing, String impl) {
    Object[] args = new Object[from.getCapturedArgCount()];
    for (int i = 0; i < args.length; i++) args[i] = from.getCapturedArg(i);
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

  private static byte[] jarClassBytes(Path jar) throws IOException {
    try (JarFile file = new JarFile(jar.toFile())) {
      JarEntry entry = file.getJarEntry("external/JarKernels.class");
      assertNotNull(entry);
      try (InputStream in = file.getInputStream(entry)) {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buffer = new byte[8192];
        for (int n = in.read(buffer); n >= 0; n = in.read(buffer)) out.write(buffer, 0, n);
        return out.toByteArray();
      }
    }
  }

  private static int[] expected(int delta, int k) {
    int[] xs = new int[8];
    for (int i = 0; i < xs.length; i++) xs[i] = (i + 1) * k + i + delta;
    return xs;
  }

  @Test
  public void aJarLambdaLaunchesWithoutInitialisingItsClass() throws Exception {
    Path jar = jarOf("single", kernel(11));
    try (URLClassLoader jarLoader = new URLClassLoader(new URL[] {jar.toUri().toURL()}, getClass().getClassLoader())) {
      HiddenResourceLoader hidden = new HiddenResourceLoader(jarLoader);
      SerializedLambda template = serialised(lambda(jarLoader));
      System.clearProperty(INITIALISED);
      int[] xs = new int[8];
      for (int i = 0; i < xs.length; i++) xs[i] = i + 1;
      long before = Launch.LOWERINGS.get();
      Launch.runtime(
          retarget(template, hidden.loadClass("external.JarKernels"), template.getImplClass()),
          hidden,
          new Object[] {xs, 3});
      assertEquals("one lowering", 1, Launch.LOWERINGS.get() - before);
      assertArrayEquals(expected(11, 3), xs);
      assertNull("the static initializer ran to find the class bytes", System.getProperty(INITIALISED));
    }
  }

  @Test
  public void twoLoadersWithDifferentBytesLowerSeparately() throws Exception {
    Path firstJar = jarOf("first", kernel(0));
    Path secondJar = jarOf("second", kernel(5));
    try (URLClassLoader first = new URLClassLoader(new URL[] {firstJar.toUri().toURL()}, getClass().getClassLoader());
        URLClassLoader second =
            new URLClassLoader(new URL[] {secondJar.toUri().toURL()}, getClass().getClassLoader())) {
      assertEquals("first loader defines its class", first, first.loadClass("external.JarKernels").getClassLoader());
      assertEquals("second loader defines its class", second, second.loadClass("external.JarKernels").getClassLoader());
      assertFalse(
          "the jars must hold different bytes",
          Arrays.equals(jarClassBytes(firstJar), jarClassBytes(secondJar)));
      SerializedLambda a = serialised(lambda(first));
      SerializedLambda b = serialised(lambda(second));
      int[] xs = new int[8];
      int[] ys = new int[8];
      for (int i = 0; i < 8; i++) {
        xs[i] = i + 1;
        ys[i] = i + 1;
      }
      long before = Launch.LOWERINGS.get();
      Launch.runtime(retarget(a, first.loadClass("external.JarKernels"), a.getImplClass()), first, new Object[] {xs, 2});
      Launch.runtime(
          retarget(b, second.loadClass("external.JarKernels"), b.getImplClass()), second, new Object[] {ys, 2});
      assertEquals("one lowering per loader's bytes", 2, Launch.LOWERINGS.get() - before);
      assertArrayEquals(expected(0, 2), xs);
      assertArrayEquals(expected(5, 2), ys);
    }
  }

  @Test
  public void absentClassBytesRefuseWithTheLoaderAndClass() throws Exception {
    Path jar = jarOf("absent", kernel(0));
    try (URLClassLoader jarLoader = new URLClassLoader(new URL[] {jar.toUri().toURL()}, getClass().getClassLoader());
        URLClassLoader empty = new URLClassLoader(new URL[0], null)) {
      SerializedLambda template = serialised(lambda(jarLoader));
      SerializedLambda absent =
          retarget(template, jarLoader.loadClass("external.JarKernels"), "external/Absent");
      try {
        Launch.runtime(absent, empty, new Object[] {new int[8], 3});
        fail("a lambda with unreachable class bytes should be refused");
      } catch (PolyregionRuntimeException e) {
        String message = e.getMessage();
        assertNotNull(message);
        assertTrue(message, message.contains("external.Absent"));
        assertTrue(message, message.contains(empty.toString()));
      }
    }
  }
}
