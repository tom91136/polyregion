package polyregion.javalang

import polyregion.bytecode.JavaInMemory
import scala.concurrent.duration.*

class StreamFormsSuite extends munit.FunSuite {

  override def munitTimeout: Duration = 3.minutes

  private def locationOf(cls: Class[?]): String =
    java.nio.file.Path.of(cls.getProtectionDomain.getCodeSource.getLocation.toURI).toString

  private val classpath =
    List(locationOf(classOf[Streams]), locationOf(classOf[polyregion.jvm.runtime.Context]))
      .mkString(java.io.File.pathSeparator)

  private val libraryPath  = sys.props.getOrElse("polyregion.library.path", "").trim
  private val capabilities = sys.env.getOrElse("POLYFRONT_LIBRARY_CAPABILITIES", "spectra.dpl@host")

  private val header =
    """package diag;
      |
      |import java.util.Arrays;
      |import java.util.OptionalDouble;
      |import java.util.OptionalInt;
      |import java.util.stream.IntStream;
      |
      |public class Chains {
      |""".stripMargin

  private val sites = List(
    "sumMapped" ->
      """  public static int sumMapped(int[] xs) {
        |    int k = 7;
        |    return Arrays.stream(xs).parallel().map(x -> x * 3 + k).sum();
        |  }
        |""".stripMargin,
    "countFiltered" ->
      """  public static long countFiltered(int[] xs) {
        |    return Arrays.stream(xs).parallel().filter(x -> x > 0).count();
        |  }
        |""".stripMargin,
    "minFiltered" ->
      """  public static OptionalInt minFiltered(int[] xs) {
        |    return Arrays.stream(xs).parallel().map(x -> -x).filter(x -> x > 3).min();
        |  }
        |""".stripMargin,
    "max" ->
      """  public static OptionalInt max(int[] xs) {
        |    return Arrays.stream(xs).parallel().max();
        |  }
        |""".stripMargin,
    "averageFiltered" ->
      """  public static OptionalDouble averageFiltered(int[] xs) {
        |    return Arrays.stream(xs).parallel().filter(x -> x > 0).average();
        |  }
        |""".stripMargin,
    "materialiseFiltered" ->
      """  public static int[] materialiseFiltered(int[] xs) {
        |    int k = 3;
        |    return Arrays.stream(xs).parallel().filter(x -> x > 0).map(x -> x * k).toArray();
        |  }
        |""".stripMargin,
    "anyMatch" ->
      """  public static boolean anyMatch(int[] xs) {
        |    return Arrays.stream(xs).parallel().anyMatch(x -> x == 17);
        |  }
        |""".stripMargin,
    "allMatch" ->
      """  public static boolean allMatch(int[] xs) {
        |    return Arrays.stream(xs).parallel().allMatch(x -> x > -2000);
        |  }
        |""".stripMargin,
    "noneMatch" ->
      """  public static boolean noneMatch(int[] xs) {
        |    return Arrays.stream(xs).parallel().noneMatch(x -> x > 5000);
        |  }
        |""".stripMargin,
    "forEach" ->
      """  public static void forEach(int[] xs, int[] out) {
        |    Arrays.stream(xs).parallel().forEach(x -> out[x] = x);
        |  }
        |""".stripMargin,
    "reduceWithIdentity" ->
      """  public static int reduceWithIdentity(int[] xs) {
        |    return Arrays.stream(xs).parallel().reduce(0, (a, b) -> a + b);
        |  }
        |""".stripMargin,
    "reduceWithoutIdentity" ->
      """  public static OptionalInt reduceWithoutIdentity(int[] xs) {
        |    return Arrays.stream(xs).parallel().filter(x -> x > 0).reduce(Math::max);
        |  }
        |""".stripMargin,
    "setAll" ->
      """  public static void setAll(int[] out) {
        |    Arrays.parallelSetAll(out, i -> i * 9);
        |  }
        |""".stripMargin,
    "prefix" ->
      """  public static void prefix(int[] a) {
        |    Arrays.parallelPrefix(a, (x, y) -> x + y);
        |  }
        |""".stripMargin,
    "sortInPlace" ->
      """  public static void sortInPlace(int[] a) {
        |    Arrays.parallelSort(a);
        |  }
        |""".stripMargin,
    "sorted" ->
      """  public static int[] sorted(int[] xs) {
        |    return Arrays.stream(xs).parallel().sorted().toArray();
        |  }
        |""".stripMargin,
    "compensated" ->
      """  public static double compensated(double[] ds) {
        |    return Arrays.stream(ds).parallel().sum();
        |  }
        |""".stripMargin,
    "par" ->
      """  public static int par(int[] xs) {
        |    return polyregion.javalang.Par.ints(xs).map(x -> x + 1).sum();
        |  }
        |""".stripMargin
  )

  sites.foreach { case (site, method) =>
    test(s"stream form $site lowers into a launch class") {
      assume(libraryPath.nonEmpty, "no package directory is available")
      val loaded = JavaInMemory.compile(
        "diag.Chains",
        header + method + "}\n",
        List(
          "-g",
          "-classpath",
          classpath,
          s"-Apolyregion.library.path=$libraryPath",
          s"-Apolyregion.library.capabilities=$capabilities"
        ) ++ Option.when(java.lang.Runtime.version.feature >= 21)("-proc:full"),
        List(Processor())
      )
      val streams = loaded.classes.keySet.filter(_.contains("Stream$"))
      assert(streams.nonEmpty, s"no stream sites were generated, got ${loaded.classes.keySet}")
      assertEquals(loaded.messages.filter(_.contains("error:")), Nil)
    }
  }
}
