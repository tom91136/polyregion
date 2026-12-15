package polyregion.javalang;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static polyregion.precompiled.Lambdas.retarget;
import static polyregion.precompiled.Lambdas.serialised;

import java.io.IOException;
import java.io.Serializable;
import java.lang.invoke.SerializedLambda;
import java.lang.module.Configuration;
import java.lang.module.ModuleFinder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Set;
import javax.tools.JavaCompiler;
import javax.tools.ToolProvider;
import org.junit.Test;
import polyregion.precompiled.HiddenResourceLoader;
import polyregion.precompiled.Jars;

public class ModuleLambdaTest {

  private static final String MODULE = "polyregion.test.jarlambda";
  private static final String INITIALISED = "polyregion.module.lambda.initialized";

  private static final String MODULE_INFO =
      String.join(
          "\n", "module " + MODULE + " {", "  exports external;", "  opens external;", "}", "");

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

  private static Path modularJar() throws IOException {
    Path dir = Files.createTempDirectory("polyregion-module-lambda");
    Path src = Files.createDirectories(dir.resolve("src").resolve("external"));
    Path classes = Files.createDirectories(dir.resolve("classes"));
    Path descriptor = dir.resolve("src").resolve("module-info.java");
    Path kernel = src.resolve("ModKernels.java");
    Files.write(descriptor, MODULE_INFO.getBytes("UTF-8"));
    Files.write(kernel, KERNEL.getBytes("UTF-8"));
    String classpath =
        System.getProperty("polyregion.hostClasspath", System.getProperty("java.class.path"));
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
    Jars.pack(classes, jar);
    return jar;
  }

  private static ClassLoader moduleLoader(Path jar) {
    ModuleFinder finder = ModuleFinder.of(jar);
    Configuration config =
        ModuleLayer.boot().configuration().resolve(finder, ModuleFinder.of(), Set.of(MODULE));
    ModuleLayer layer =
        ModuleLayer.boot()
            .defineModulesWithOneLoader(config, ModuleLambdaTest.class.getClassLoader());
    return layer.findLoader(MODULE);
  }

  private static Serializable lambda(ClassLoader loader) throws Exception {
    return (Serializable)
        loader
            .loadClass("external.ModKernels")
            .getMethod("scale", int[].class, int.class)
            .invoke(null, new int[8], 3);
  }

  @Test
  public void aNamedModuleLambdaLaunchesWithoutInitialisingItsClass() throws Exception {
    Path jar = modularJar();
    SerializedLambda template = serialised(lambda(moduleLoader(jar)));
    ClassLoader secondModule = moduleLoader(jar);
    HiddenResourceLoader hidden = new HiddenResourceLoader(secondModule);
    assertNull(
        "the wrapper hides module class resources",
        hidden.getResourceAsStream("external/ModKernels.class"));
    assertNotNull(
        "the module has the class bytes",
        secondModule.getResourceAsStream("external/ModKernels.class"));
    System.clearProperty(INITIALISED);
    int[] xs = new int[8];
    for (int i = 0; i < xs.length; i++) xs[i] = i + 1;
    long before = Launch.LOWERINGS.get();
    Launch.lowerAtRuntime(
        retarget(template, hidden.loadClass("external.ModKernels"), new Object[] {xs, 3}),
        hidden,
        new Object[] {xs, 3});
    assertEquals("one lowering", 1, Launch.LOWERINGS.get() - before);
    int[] expected = new int[8];
    for (int i = 0; i < expected.length; i++) expected[i] = (i + 1) * 3 + i;
    assertArrayEquals(expected, xs);
    assertNull(
        "the static initializer ran to find the class bytes", System.getProperty(INITIALISED));
  }
}
