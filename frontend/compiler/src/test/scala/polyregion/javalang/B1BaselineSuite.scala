package polyregion.javalang

import polyregion.ast.Env

class B1BaselineSuite extends munit.FunSuite {

  private def locationOf(cls: Class[?]): String =
    java.nio.file.Path.of(cls.getProtectionDomain.getCodeSource.getLocation.toURI).toString

  private val classpath =
    List(locationOf(classOf[Streams]), locationOf(classOf[polyregion.jvm.runtime.Context]))
      .mkString(java.io.File.pathSeparator)

  private val libraryPath  = sys.props.getOrElse("polyregion.library.path", "").trim
  private val capabilities = sys.env.getOrElse("POLYFRONT_LIBRARY_CAPABILITIES", "spectra.dpl@host")

  test("fixed stream chains lower into site classes") {
    assume(sys.env.contains(Env.PolyregionAstDump), "kernel dumps are opt-in")
    assume(libraryPath.nonEmpty, "no package directory is available")
    val source =
      """package diag;
        |
        |import java.util.Arrays;
        |import java.util.OptionalDouble;
        |import java.util.OptionalInt;
        |import java.util.stream.IntStream;
        |
        |public class Chains {
        |  public static int sumMapped(int[] xs) {
        |    int k = 7;
        |    return Arrays.stream(xs).parallel().map(x -> x * 3 + k).sum();
        |  }
        |  public static long countFiltered(int[] xs) {
        |    return Arrays.stream(xs).parallel().filter(x -> x > 0).count();
        |  }
        |  public static OptionalInt minFiltered(int[] xs) {
        |    return Arrays.stream(xs).parallel().map(x -> -x).filter(x -> x > 3).min();
        |  }
        |  public static OptionalInt max(int[] xs) {
        |    return Arrays.stream(xs).parallel().max();
        |  }
        |  public static OptionalDouble averageFiltered(int[] xs) {
        |    return Arrays.stream(xs).parallel().filter(x -> x > 0).average();
        |  }
        |  public static int[] materialiseFiltered(int[] xs) {
        |    int k = 3;
        |    return Arrays.stream(xs).parallel().filter(x -> x > 0).map(x -> x * k).toArray();
        |  }
        |  public static boolean anyMatch(int[] xs) {
        |    return Arrays.stream(xs).parallel().anyMatch(x -> x == 17);
        |  }
        |  public static boolean allMatch(int[] xs) {
        |    return Arrays.stream(xs).parallel().allMatch(x -> x > -2000);
        |  }
        |  public static boolean noneMatch(int[] xs) {
        |    return Arrays.stream(xs).parallel().noneMatch(x -> x > 5000);
        |  }
        |  public static void forEach(int[] xs, int[] out) {
        |    Arrays.stream(xs).parallel().forEach(x -> out[x] = x);
        |  }
        |  public static int reduceWithIdentity(int[] xs) {
        |    return Arrays.stream(xs).parallel().reduce(0, (a, b) -> a + b);
        |  }
        |  public static OptionalInt reduceWithoutIdentity(int[] xs) {
        |    return Arrays.stream(xs).parallel().filter(x -> x > 0).reduce(Math::max);
        |  }
        |  public static void setAll(int[] out) {
        |    Arrays.parallelSetAll(out, i -> i * 9);
        |  }
        |  public static void prefix(int[] a) {
        |    Arrays.parallelPrefix(a, (x, y) -> x + y);
        |  }
        |  public static void sortInPlace(int[] a) {
        |    Arrays.parallelSort(a);
        |  }
        |  public static int[] sorted(int[] xs) {
        |    return Arrays.stream(xs).parallel().sorted().toArray();
        |  }
        |  public static double compensated(double[] ds) {
        |    return Arrays.stream(ds).parallel().sum();
        |  }
        |  public static int par(int[] xs) {
        |    return polyregion.javalang.Par.ints(xs).map(x -> x + 1).sum();
        |  }
        |}
        |""".stripMargin
    val loaded = JavaInMemory.compile(
      "diag.Chains",
      source,
      List(
        "-g",
        "-classpath",
        classpath,
        s"-Apolyregion.library.path=$libraryPath",
        s"-Apolyregion.library.capabilities=$capabilities"
      ) ++ Option.when(java.lang.Runtime.version.feature >= 21)("-proc:full"),
      List(Processor())
    )
    val sites = loaded.classes.keySet.filter(_.contains("Stream$"))
    assert(sites.nonEmpty, s"no stream sites were generated, got ${loaded.classes.keySet}")
    assertEquals(loaded.messages.filter(_.contains("error:")), Nil)
  }
}
