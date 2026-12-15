package polyregion

import polyregion.ast.{CodeGen, MsgPack, PolyAST as p}
import polyregion.jvm.compiler.{Compiler, Options, Target}
import polyregion.jvm.runtime.Context

import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit
import scala.concurrent.duration.*
import scala.jdk.CollectionConverters.*
import scala.util.{Try, Using}

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
object NullChecks {

  private class Box(val value: Int)

  private def read(box: Box): Int =
    try box.value
    catch case _: NullPointerException => -1

  @SuppressWarnings(Array("scalafix:DisableSyntax.var", "scalafix:DisableSyntax.null"))
  def survive(): Boolean = {
    val box = Box(1)
    var sum = 0L
    var i   = 0
    while (i < 1_000_000) {
      sum += read(box)
      i += 1
    }
    var caught = 0
    i = 0
    while (i < 2_000_000) {
      if (read(if (i % 64 == 0) null else box) < 0) caught += 1
      i += 1
    }
    println(s"survived caught=$caught")
    caught == (2_000_000 + 63) / 64 && sum == 1_000_000L
  }
}

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
object SignalMain {
  def main(args: Array[String]): Unit = {
    val platforms = Context.platforms()
    val maps      = Path.of("/proc/self/maps")
    val loaded =
      if (Files.exists(maps)) Files.readString(maps).contains("libpocl") else platforms.exists(_.name == "OpenCL")
    println(s"opencl=$loaded")
    sys.exit(if (NullChecks.survive()) 0 else 1)
  }
}

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
object LinkerMain {
  def main(args: Array[String]): Unit = {
    System.load(sys.env("SIGNAL_TEST_LIB"))
    val program = Files.readAllBytes(Path.of(sys.env("LINKER_TEST_PROGRAM")))
    SignalNatives.snapshot()
    Compiler.create().compile(program, emitAssembly = false, Options.of(Target.LLVM_AMDGCN, "gfx1036"), 12)
    val gcRestartSignal = 24
    val linux           = System.getProperty("os.name") == "Linux"
    val changed =
      SignalNatives.changed().split(",").filter(s => s.nonEmpty && !(linux && s == gcRestartSignal.toString))
    println(s"changed=${changed.mkString(",")}")
    val restartHandled = !linux || SignalNatives.handled(gcRestartSignal)
    println(s"restartHandled=$restartHandled")
    sys.exit(if (changed.isEmpty && restartHandled && NullChecks.survive()) 0 else 1)
  }
}

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
object NestedGuardMain {
  def main(args: Array[String]): Unit = {
    System.load(sys.env("SIGNAL_TEST_LIB"))
    val outcome = SignalNatives.nestedGuards()
    println(outcome)
    sys.exit(if (outcome == "during=;after=" && NullChecks.survive()) 0 else 1)
  }
}

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
object GuardMain {

  def main(args: Array[String]): Unit = {
    System.load(sys.env("SIGNAL_TEST_LIB"))
    println(s"libjsig=${Context.libjsigLoaded()}")
    val bytes  = 32L * 4096
    val base   = SignalNatives.map(bytes)
    val buffer = SignalNatives.buffer(base, bytes)
    sys.env("SIGNAL_TEST_MODE") match {
      case "guard" =>
        SignalNatives.guard(base, bytes)
        buffer.putInt(0, 42)
        assert(buffer.getInt(0) == 42 && SignalNatives.resolutions() == 1, "first write was not resolved")
        SignalNatives.rearm(base, bytes)
        buffer.putInt(4096, 7)
        assert(buffer.getInt(4096) == 7 && SignalNatives.resolutions() == 2, "second write was not resolved")
        println("resolved=2")
      case "guard-foreign" =>
        SignalNatives.guardThenForeign(base, bytes)
        buffer.putInt(0, 42)
        assert(buffer.getInt(0) == 42 && SignalNatives.resolutions() == 1, "write was not resolved")
        println("resolved=1")
      case "foreign-guard" =>
        SignalNatives.foreignThenGuard(base, bytes)
        buffer.putInt(0, 42)
        assert(buffer.getInt(0) == 42 && SignalNatives.resolutions() == 1, "write was not resolved")
        println("resolved=1")
      case "guard-foreign-install" =>
        SignalNatives.guard(base, bytes)
        SignalNatives.foreignThenInstall()
        SignalNatives.rearm(base, bytes)
        buffer.putInt(0, 42)
        assert(buffer.getInt(0) == 42 && SignalNatives.resolutions() == 1, "write was not resolved")
        println("resolved=1")
      case "foreign" =>
        SignalNatives.foreign()
    }
    sys.exit(if (NullChecks.survive()) 0 else 1)
  }
}

class SignalSuite extends munit.FunSuite {

  override def munitTimeout: Duration = 3.minutes

  test("a JVM that enumerates OpenCL keeps every handler the guard covers") {
    val (code, output) = ChildJvm.run(
      "polyregion.SignalMain",
      ChildJvm.pocl() + ("POLYINVOKE_DISABLE_BACKENDS" -> "HSA,HIP,LevelZero")
    )
    assume(output.contains("opencl=true") || code != 0, s"no OpenCL driver is loadable here:\n$output")
    assertEquals(code, 0, output)
    assert(output.contains("survived"), output)
  }

  test("a JVM that links an AMDGCN kernel keeps every handler the guard covers") {
    val entry = p.Function(
      p.FunctionDecl(p.Sym("empty"), Nil, None, Nil, Nil, Nil, p.Type.Unit0, p.Function.Affinity.Offload),
      p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const)) :: Nil,
      p.Function.Visibility.Exported,
      p.Function.FpMode.Relaxed,
      p.CallConvention.OffloadEntry
    )
    val program = Files.createTempFile("empty", ".polyast")
    try {
      Files.write(program, MsgPack.encode(CodeGen.programVersioned(p.Program(Some(entry), List(entry), Nil))))
      val (code, output) = ChildJvm.run(
        "polyregion.LinkerMain",
        Map("LINKER_TEST_PROGRAM" -> program.toString, "SIGNAL_TEST_LIB" -> signalLibrary.toString)
      )
      assertEquals(code, 0, output)
      assert(
        output.contains("changed=\n") && output.contains("restartHandled=true") && output.contains("survived"),
        output
      )
    } finally Files.deleteIfExists(program)
  }

  test("a guard that exits while another is active leaves every handler it covers alone") {
    val (code, output) = ChildJvm.run("polyregion.NestedGuardMain", Map("SIGNAL_TEST_LIB" -> signalLibrary.toString))
    assertEquals(code, 0, output)
    assert(output.contains("during=;after=") && output.contains("survived"), output)
  }

  @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
  private var libraryDir: Option[Path] = None

  override def afterAll(): Unit = libraryDir.foreach { dir =>
    Using.resource(Files.walk(dir))(_.sorted(java.util.Comparator.reverseOrder).forEach(Files.delete(_)))
  }

  private lazy val signalLibrary: Path = {
    def root(from: Path): Option[Path] =
      Option(from).flatMap(p =>
        if (Files.exists(p.resolve("native/bindings/jvm/jni_utils.h"))) Some(p) else root(p.getParent)
      )
    val os       = System.getProperty("os.name").toLowerCase
    val javaHome = Path.of(System.getProperty("java.home"))
    val repo     = root(Path.of("").toAbsolutePath)
    assume(os.contains("linux") || os.contains("mac"), s"the signal library is not built on $os")
    assume(Files.exists(javaHome.resolve("include/jni.h")), s"no JNI headers under $javaHome")
    assume(repo.isDefined, "the repository sources are not reachable from the test directory")
    val compiler = sys.env.getOrElse("CXX", "c++")
    val dir      = Files.createTempDirectory("signal-natives")
    libraryDir = Some(dir)
    val source  = dir.resolve("signal_natives.cpp")
    val library = dir.resolve(System.mapLibraryName("signal_natives"))
    Files.copy(getClass.getResourceAsStream("/signal_natives.cpp"), source)
    val command = Seq(
      compiler,
      "-std=c++20",
      "-shared",
      "-fPIC",
      "-pthread",
      "-w",
      s"-I${javaHome.resolve("include")}",
      s"-I${javaHome.resolve("include").resolve(if (os.contains("mac")) "darwin" else "linux")}",
      s"-I${repo.get.resolve("native/polyfront/rt/include")}",
      s"-I${repo.get.resolve("native/bindings/jvm")}",
      "-o",
      library.toString,
      source.toString
    )
    val process = Try(ProcessBuilder(command.asJava).redirectErrorStream(true).start()).toOption
    assume(process.isDefined, s"no C++ compiler `$compiler`")
    val output = String(process.get.getInputStream.readAllBytes())
    assert(process.get.waitFor(5, TimeUnit.MINUTES), "the signal library build did not finish")
    assertEquals(process.get.exitValue, 0, s"cannot build the signal library:\n$output")
    library
  }

  private val PreloadVariable =
    if (System.getProperty("os.name").toLowerCase.contains("mac")) "DYLD_INSERT_LIBRARIES" else "LD_PRELOAD"

  private def libjsig: Option[Path] =
    Some(Path.of(System.getProperty("java.home"), "lib", System.mapLibraryName("jsig"))).filter(Files.exists(_))

  private def runGuard(mode: String, preload: Option[Path]): (Int, String) =
    ChildJvm.run(
      "polyregion.GuardMain",
      Map("SIGNAL_TEST_LIB" -> signalLibrary.toString, "SIGNAL_TEST_MODE" -> mode)
        ++ preload.map(PreloadVariable -> _.toString)
    )

  for ((name, jsig) <- List("without libjsig" -> false, "with libjsig" -> true)) {
    def preload         = if (jsig) libjsig else None
    def prepare(): Unit = if (jsig) assume(libjsig.isDefined, "this JDK has no libjsig")

    test(s"a page guard installed inside a backend call survives it ($name)") {
      prepare()
      val (code, output) = runGuard("guard", preload)
      assertEquals(code, 0, output)
      assert(output.contains("resolved=2") && output.contains(s"libjsig=$jsig"), output)
    }

    test(s"a foreign handler installed after the page guard in one call is undone ($name)") {
      prepare()
      val (code, output) = runGuard("guard-foreign", preload)
      assertEquals(code, 0, output)
      assert(output.contains("resolved=1") && output.contains("survived"), output)
    }

    test(s"a page guard installed over a foreign handler in one call does not chain to it ($name)") {
      prepare()
      val (code, output) = runGuard("foreign-guard", preload)
      assertEquals(code, 0, output)
      assert(output.contains("resolved=1") && output.contains("survived"), output)
    }

    test(s"a page guard installed again over a foreign handler does not chain to it ($name)") {
      prepare()
      val (code, output) = runGuard("guard-foreign-install", preload)
      assertEquals(code, 0, output)
      assert(output.contains("resolved=1") && output.contains("survived"), output)
    }

    test(s"a foreign handler installed in a backend call is undone ($name)") {
      prepare()
      val (code, output) = runGuard("foreign", preload)
      assertEquals(code, 0, output)
      assert(output.contains("survived"), output)
    }
  }
}
