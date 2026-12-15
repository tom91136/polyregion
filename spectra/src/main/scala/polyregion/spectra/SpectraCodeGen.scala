package polyregion.spectra

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path, Paths}
import java.util.stream.Stream as JStream

import polyregion.ast.generated.PolyPackageWireSchema
import polyregion.ast.PolyAST as p
import polyregion.ast.{Core, FortranConfig, InterfaceCodeGen, JavaConfig, MsgPack, RegionConfig, ScalaConfig}

import scala.jdk.StreamConverters.*
import scala.util.Using

@SuppressWarnings(Array("scalafix:PackageNaming.redundant-prefix"))
object SpectraCodeGen {

  private val fortran = FortranConfig("spectra_api")
  private val scala = ScalaConfig(
    "polyregion",
    "spectra",
    Some(RegionConfig("polyregion.jvm.runtime.Context")),
    suppressed = List("bonsai:fixed-type-parameter")
  )
  private val jvm = JavaConfig("polyregion", "Spectra")

  val cppHeader: String             = InterfaceCodeGen.cppHeader(Spectra.interfaceDef)
  private val fortranModule: String = InterfaceCodeGen.fortranModule(Spectra.interfaceDef, fortran)
  private val scalaObject: String   = InterfaceCodeGen.scalaObject(Spectra.interfaceDef, scala)
  private val javaClass: String     = InterfaceCodeGen.javaClass(Spectra.interfaceDef, jvm)

  private val javaCompileTest: String = InterfaceCodeGen.javaCompileTest(Spectra.interfaceDef, jvm, "check_surface")

  private def textOutputs(root: Path): List[(Path, String)] =
    List(
      root.resolve("generated/cpp/include/polyregion/spectra_api.hpp") -> cppHeader,
      root.resolve("generated/fortran/spectra_api.f90")                -> fortranModule,
      root.resolve("generated/scala/polyregion/spectra.scala")         -> scalaObject,
      root.resolve("generated/java/polyregion/Spectra.java")           -> javaClass,
      root.resolve("test/java/polyregion/check_surface.java")          -> javaCompileTest
    ) ++ SpectraTestCodeGen.textOutputs(root)

  private def interfaceBytes(interfaceDef: p.Interface): Array[Byte] =
    MsgPack.encode(MsgPack.Versioned(PolyPackageWireSchema.PackageHash, interfaceDef))

  def binaryOutputs(root: Path): List[(Path, Array[Byte])] =
    List(
      root.resolve("generated/package/spectra.interface.polyast")         -> interfaceBytes(Spectra.interfaceDef),
      root.resolve("generated/package/polyregion.core.interface.polyast") -> interfaceBytes(Core.interfaceDef)
    )

  private def unexpected(files: JStream[Path], expected: Set[Path]): List[String] =
    Using.resource(files)(_.toScala(List).collect {
      case path if Files.isRegularFile(path) && !expected(path) => s"unexpected generated output: $path"
    })

  @SuppressWarnings(Array("bonsai:test-only-member"))
  def checkGenerated(root: Path): List[String] = {
    val normalized     = root.toAbsolutePath.normalize
    val textExpected   = textOutputs(normalized)
    val binaryExpected = binaryOutputs(normalized)
    val current = textExpected.flatMap { case (path, source) =>
      InterfaceCodeGen.checkCurrent(path, source).left.toOption
    }
    val generated     = normalized.resolve("generated")
    val expectedPaths = (textExpected.map(_._1) ++ binaryExpected.map(_._1)).toSet
    val unexpectedGenerated =
      if (Files.exists(generated)) unexpected(Files.walk(generated), expectedPaths) else Nil
    val unexpectedTests = List("test/generated", "test/host").flatMap { dir =>
      val testRoot = normalized.resolve(dir)
      if (Files.exists(testRoot)) unexpected(Files.list(testRoot), expectedPaths) else Nil
    }
    current ++ unexpectedGenerated ++ unexpectedTests
  }

  def main(args: Array[String]): Unit = {
    val (root, interfaceOnly) = args.toList match {
      case root :: Nil                  => (root, false)
      case root :: "--interface" :: Nil => (root, true)
      case _                            => sys.error("usage: SpectraCodeGen <root> [--interface]")
    }
    val normalized = Paths.get(root).toAbsolutePath.normalize
    if (!interfaceOnly) textOutputs(normalized).foreach { case (path, source) =>
      Files.createDirectories(path.getParent)
      Files.writeString(path, source, StandardCharsets.UTF_8)
    }
    binaryOutputs(normalized).foreach { case (path, bytes) =>
      Files.createDirectories(path.getParent)
      Files.write(path, bytes)
    }
  }
}
