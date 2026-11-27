package polyregion.javalang;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;

import java.io.IOException;
import java.io.InputStream;
import java.io.Serializable;
import java.io.UncheckedIOException;
import java.lang.invoke.SerializedLambda;
import java.lang.module.Configuration;
import java.lang.module.ModuleFinder;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;
import java.util.jar.JarEntry;
import java.util.jar.JarOutputStream;
import java.util.stream.Stream;
import javax.tools.JavaCompiler;
import javax.tools.ToolProvider;
import org.junit.Test;

public class ModuleLambdaTest {

  private static final String MODULE = "polyregion.test.jarlambda";
  private static final String INITIALISED = "polyregion.module.lambda.initialized";

  private static final String MODULE_INFO =
      String.join("\n", "module " + MODULE + " {", "  exports external;", "  opens external;", "}", "");

  private static final String KERNEL =
      String.join(
          "\n",
          "package external;",
          "import java.io.Serializable;",
          "public final class ModKernels {",
          "  public interface ModRunnable extends Serializable { void run(); }",
          "  static { System.setProperty(\"" + INITIALISED + "\", \"yes\"); }",
          "  public static ModRunnable scale(int[] xs, int k) {",
          "    return () -> { for (int i = 0; i < 8; i++) xs[i] = xs[i] * k + i; };",
          "  }",
          "}",
          "");

  private static final class HiddenResourceLoader extends ClassLoader {
    HiddenResourceLoader(ClassLoader parent) {
      super(parent);
    }

    @Override
    public InputStream getResourceAsStream(String name) {
      return null;
    }
  }

  private static Path modularJar() throws IOException {
    Path dir = Files.createTempDirectory("polyregion-module-lambda");
    Path src = Files.createDirectories(dir.resolve("src").resolve("external"));
    Path classes = Files.createDirectories(dir.resolve("classes"));
    Path descriptor = dir.resolve("src").resolve("module-info.java");
    Path kernel = src.resolve("ModKernels.java");
    Files.write(descriptor, MODULE_INFO.getBytes("UTF-8"));
    Files.write(kernel, KERNEL.getBytes("UTF-8"));
    String classpath = System.getProperty("polyregion.hostClasspath", System.getProperty("java.class.path"));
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
            classpath,
            "-d",
            classes.toString(),
            descriptor.toString(),
            kernel.toString());
    assertEquals("javac failed", 0, status);
    Path jar = dir.resolve("ModKernels.jar");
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

  private static ClassLoader moduleLoader(Path jar) {
    ModuleFinder finder = ModuleFinder.of(jar);
    Configuration config =
        ModuleLayer.boot().configuration().resolve(finder, ModuleFinder.of(), Set.of(MODULE));
    ModuleLayer layer = ModuleLayer.boot().defineModulesWithOneLoader(config, ModuleLambdaTest.class.getClassLoader());
    return layer.findLoader(MODULE);
  }

  private static Serializable lambda(ClassLoader loader) throws Exception {
    return (Serializable)
        loader
            .loadClass("external.ModKernels")
            .getMethod("scale", int[].class, int.class)
            .invoke(null, new int[8], 3);
  }

  private static SerializedLambda serialised(Serializable f) throws Exception {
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

  private static SerializedLambda retarget(SerializedLambda from, Class<?> capturing, Object[] args) {
    return new SerializedLambda(
        capturing,
        from.getFunctionalInterfaceClass(),
        from.getFunctionalInterfaceMethodName(),
        from.getFunctionalInterfaceMethodSignature(),
        from.getImplMethodKind(),
        from.getImplClass(),
        from.getImplMethodName(),
        from.getImplMethodSignature(),
        from.getInstantiatedMethodType(),
        args);
  }

  @Test
  public void aNamedModuleLambdaLaunchesWithoutInitialisingItsClass() throws Exception {
    Path jar = modularJar();
    SerializedLambda template = serialised(lambda(moduleLoader(jar)));
    ClassLoader secondModule = moduleLoader(jar);
    HiddenResourceLoader hidden = new HiddenResourceLoader(secondModule);
    assertNull("the wrapper hides module class resources", hidden.getResourceAsStream("external/ModKernels.class"));
    assertNotNull("the module has the class bytes", secondModule.getResourceAsStream("external/ModKernels.class"));
    System.clearProperty(INITIALISED);
    int[] xs = new int[8];
    for (int i = 0; i < xs.length; i++) xs[i] = i + 1;
    long before = Launch.LOWERINGS.get();
    Launch.runtime(
        retarget(template, hidden.loadClass("external.ModKernels"), new Object[] {xs, 3}),
        hidden,
        new Object[] {xs, 3});
    assertEquals("one lowering", 1, Launch.LOWERINGS.get() - before);
    int[] expected = new int[8];
    for (int i = 0; i < expected.length; i++) expected[i] = (i + 1) * 3 + i;
    assertArrayEquals(expected, xs);
    assertNull("the static initializer ran to find the class bytes", System.getProperty(INITIALISED));
  }
}
