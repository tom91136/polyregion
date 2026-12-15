package polyregion.ast

import polyregion.ast.CppStructGen.*
import polyregion.ast.{MsgPack, PolyAST}

import java.math.BigInteger
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path, Paths, StandardOpenOption}
import java.security.MessageDigest

object CodeGen {

  import PolyAST.*

  private def md5(s: String): String = {
    val md5 = MessageDigest.getInstance("MD5");
    md5.update(StandardCharsets.UTF_8.encode(s));
    String.format("%032x", BigInteger(1, md5.digest()));
  }

  private def adtFingerprint(nodes: List[StructNode]): String = {
    def tpeRepr(t: CppType): String = {
      val args = t.ctors match {
        case Nil => ""
        case xs  => xs.map(tpeRepr(_)).mkString("<", ",", ">")
      }
      s"${t.namespace.mkString("::")}::${t.name}/${t.kind}$args"
    }
    def go(n: StructNode): String = {
      val name    = (n.tpe.namespace :+ n.tpe.name).mkString("::")
      val parent  = n.parentTpe.fold("")((p, _) => tpeRepr(p))
      val members = n.members.map((mn, mt) => s"$mn:${tpeRepr(mt)}").mkString(",")
      val vars    = n.variants.map(go(_)).mkString(";")
      s"$name/${n.tpe.kind}<$parent>[$members]{$vars}"
    }
    nodes.map(go(_)).mkString("\n")
  }

  def generatedNameCollisions(
      nodes: List[StructNode],
      roots: List[CppMsgPackCodecGen.Root]
  ): List[String] = {
    def flatten(node: StructNode): List[StructNode] = node :: node.variants.flatMap(flatten(_))
    val flattened                                   = nodes.flatMap(flatten(_))
    val typeCollisions = flattened
      .groupBy(node => (node.tpe.namespace, node.tpe.name))
      .collect {
        case ((namespace, name), duplicates) if duplicates.size > 1 =>
          s"type ${(namespace :+ name).mkString("::")}"
      }
      .toList
    val codecCollisions = flattened
      .groupBy(node => (node.tpe.namespace, node.tpe.name.toLowerCase))
      .collect {
        case ((namespace, stem), duplicates) if duplicates.map(_.tpe.name).distinct.size > 1 =>
          s"codec ${(namespace :+ stem).mkString("::")}"
      }
      .toList
    val rootCollisions = roots
      .groupBy(_.stem)
      .collect { case (stem, duplicates) if duplicates.size > 1 => s"MsgPack root $stem" }
      .toList
    (typeCollisions ::: codecCollisions ::: rootCollisions).sorted
  }

  private def emitStructImpl(namespace: String, headerName: String, xs: List[StructSource]) =
    s"""|#include "$headerName.h"
        |
        |namespace $namespace {
        |
        |${xs.map(_.implStmts.mkString("\n")).mkString("\n\n")}
        |
        |} // namespace $namespace
        |
        |${xs.flatMap(_.stdSpecialisationsStmts.flatMap(_(namespace))).sym("\n", "\n", "\n")}
        |
        |""".stripMargin

  private def validateGeneratedNames(nodes: List[StructNode], roots: List[CppMsgPackCodecGen.Root]): Unit = {
    val collisions = generatedNameCollisions(nodes, roots)
    require(collisions.isEmpty, s"Generated C++ symbol collisions: ${collisions.mkString(", ")}")
  }

  private def overwrite(path: Path)(content: String) = Files.write(
    path,
    content.getBytes(StandardCharsets.UTF_8),
    StandardOpenOption.TRUNCATE_EXISTING,
    StandardOpenOption.CREATE,
    StandardOpenOption.WRITE
  )

  private def writeGenerated(target: Path)(files: List[(String, String)]): Unit = {
    println(s"Writing to $target")
    Files.createDirectories(target)
    files.foreach((name, content) => overwrite(target.resolve(name))(content))
  }

  private def generateJniBindings(): Unit = {
    import java.lang.reflect.{Constructor, Field, Method}

    val classes: List[(Class[?], Field => Boolean, Constructor[?] => Boolean, Method => Boolean)] =
      List(
        (
          classOf[java.nio.ByteBuffer],
          _ => false,
          _ => false,
          m => Set("allocate", "allocateDirect").contains(m.getName)
        ),
        (classOf[polyregion.jvm.runtime.Property], _ => false, _ => true, _ => false),
        (classOf[polyregion.jvm.runtime.Dim3], _ => true, _ => true, _ => false),
        (classOf[polyregion.jvm.runtime.Policy], _ => true, _ => true, _ => false),
        (classOf[polyregion.jvm.runtime.Device], _ => false, _ => true, _ => false),
        (classOf[polyregion.jvm.runtime.Platform], _ => false, _ => true, _ => false),
        (classOf[polyregion.jvm.compiler.Event], _ => false, _ => true, _ => false),
        (classOf[polyregion.jvm.compiler.StructLayout], _ => false, _ => true, _ => false),
        (classOf[polyregion.jvm.compiler.StructLayout.Member], _ => false, _ => true, _ => false),
        (classOf[polyregion.jvm.compiler.Options], _ => true, _ => true, _ => false),
        (classOf[polyregion.jvm.compiler.Compilation], _ => false, _ => true, _ => false),
        (classOf[java.lang.String], _ => false, _ => false, _ => false),
        (classOf[java.lang.Runnable], _ => true, _ => true, _ => true),
        (classOf[java.io.File], _ => false, _ => false, m => m.getName == "delete")
      )

    val registerNatives = List(
      classOf[polyregion.jvm.compiler.Compiler],
      classOf[polyregion.jvm.runtime.Platforms],
      classOf[polyregion.jvm.runtime.Platform],
      classOf[polyregion.jvm.runtime.Context],
      classOf[polyregion.jvm.Natives]
    ).map { c =>
      val (name, header) = CppJniBindGen.generateRegisterNative(c)
      s"${name.toLowerCase}.h" -> header
    }

    println("Generating C++ mirror for JNI...")

    val knownClasses: Set[String] = classes.map(_._1.getName).toSet
    val (headers, impls)          = classes.map(CppJniBindGen.reflectJniSource(knownClasses, _, _, _, _)).unzip
    val header =
      s"""#pragma once
         |#include <jni.h>
         |#include <optional>
         |#include <memory>
         |#include <stdexcept>
         |#include <string>
         |#include <vector>
         |namespace polyregion::generated {
         |${CppJniBindGen.baseHeader}
         |${headers.mkString("\n")}
         |}// polyregion::generated""".stripMargin
    val impl =
      s"""#include "mirror.h"
         |using namespace polyregion::generated;
         |${CppJniBindGen.baseImpl(classes.map(_._1.getSimpleName))}
         |${impls.mkString("\n")}
         |""".stripMargin

    val registerNativeHeaders = registerNatives.map(_._2).mkString("\n")

    val AdtHash = md5(header + impl + registerNativeHeaders)
    println(s"MD5=$AdtHash")
    println(s"Generated ADT=${(header + impl).count(_ == '\n')} lines")

    val target = Paths.get("../native/bindings/jvm/generated/").toAbsolutePath.normalize
    writeGenerated(target)(List("mirror.h" -> header, "mirror.cpp" -> impl) ++ registerNatives)
  }

  private def astCoreTypeLeafStructs: List[StructNode] =
    deriveStruct[Sym]()
      :: deriveStruct[SourcePosition]()
      :: deriveStruct[Origin]()
      :: deriveStruct[Named]()
      :: deriveStruct[Type.Kind]()
      :: deriveStruct[Type.Space]()
      :: Nil

  private def astCoreTypeRefStructs: List[StructNode] =
    deriveStruct[Type]()
      :: deriveStruct[PathStep]()
      :: deriveStruct[Region]()
      :: Nil

  private def astCoreTypeStructs: List[StructNode] = astCoreTypeLeafStructs ::: astCoreTypeRefStructs

  private def astCoreTermStructs: List[StructNode] =
    deriveStruct[Term]()
      :: deriveStruct[Expr]()
      :: deriveStruct[Overload]()
      :: deriveStruct[AtomicOp]()
      :: deriveStruct[MemScope]()
      :: deriveStruct[MemOrder]()
      :: deriveStruct[Direction]()
      :: deriveStruct[Spec]()
      :: deriveStruct[Intr]()
      :: deriveStruct[Math]()
      :: Nil

  private def astCoreStmtStructs: List[StructNode] =
    deriveStruct[ExceptionKind]()
      :: deriveStruct[Handler]()
      :: deriveStruct[Stmt]()
      :: deriveStruct[Signature]()
      :: Nil

  private def astCoreStructs: List[StructNode] = astCoreTypeStructs ::: astCoreTermStructs ::: astCoreStmtStructs

  private def astFunctionStructs: List[StructNode] =
    deriveStruct[Function.Visibility]()
      :: deriveStruct[Function.FpMode]()
      :: deriveStruct[Function.Affinity]()
      :: deriveStruct[Arg.Access]()
      :: deriveStruct[Arg.SizeExpr]()
      :: deriveStruct[Arg.Extent]()
      :: deriveStruct[Arg.Boundary]()
      :: deriveStruct[Arg]()
      :: deriveStruct[FunctionDecl]()
      :: deriveStruct[CallConvention]()
      :: deriveStruct[Function]()
      :: Nil

  private def astModuleStructs: List[StructNode] =
    deriveStruct[UnionTag.Test]()
      :: deriveStruct[UnionTag]()
      :: deriveStruct[StructDef]()
      :: deriveStruct[Mirror]()
      :: deriveStruct[Pass.Phase]()
      :: deriveStruct[MetaEntry]()
      :: deriveStruct[Program]()
      :: deriveStruct[StructLayout.Member]()
      :: deriveStruct[StructLayout]()
      :: deriveStruct[Compile.Event]()
      :: deriveStruct[Pass.Arg]()
      :: deriveStruct[Pass.Spec]()
      :: deriveStruct[Pass.Pipeline]()
      :: deriveStruct[Pass.RunResult]()
      :: deriveStruct[Compile.Result]()
      :: Nil

  private def astProgramStructs: List[StructNode] = astFunctionStructs ::: astModuleStructs

  private def astPackageStructs: List[StructNode] =
    deriveStruct[Interface]()
      :: deriveStruct[Package]()
      :: Nil

  // These are wire formats for the one-off package service, not part
  // of the persistent Package schema. Keep their fingerprint independent so
  // adding a service operation cannot invalidate stored Program/Package data.
  private def packageWireStructs: List[StructNode] =
    deriveStruct[Program.TypeSize]()
      :: deriveStruct[Program.LinkRequest]()
      :: deriveStruct[Package.Fragment]()
      :: deriveStruct[Package.LinkRequest]()
      :: Nil

  private def compileWireStructs: List[StructNode] =
    deriveStruct[Compile.Module]()
      :: deriveStruct[Compile.Root]()
      :: deriveStruct[Compile.Bundle]()
      :: Nil

  private def generateAstBindings() = {
    val programStructs = astCoreStructs ::: astProgramStructs
    val packageStructs = programStructs ::: astPackageStructs
    val wireStructs    = packageWireStructs
    val compileStructs = CodeGen.compileWireStructs
    val structs        = packageStructs ::: wireStructs ::: compileStructs

    val programDigest = md5(adtFingerprint(programStructs))
    val packageDigest = md5(adtFingerprint(packageStructs))

    (programDigest, packageDigest) -> (() => {
      println("Generating C++ mirror for PolyAST...")

      val (reprProtos, reprImpls): (String, String) = compiletime.generateReprSource[PolyAST.type]

      val namespace         = "polyregion::polyast"
      val adtFileName       = "polyast"
      val jsonCodecFileName = "polyast_codec"

      val adtSources       = structs.flatMap(_.emit())
      val jsonCodecSources = structs.flatMap(CppNlohmannJsonCodecGen.emit(_))
      val msgpackRoots = {
        import CppMsgPackCodecGen.{Root, Schema}
        List(
          Root.raw[Program]("program"),
          Root.versioned[Program]("hashed_program", Schema.Program, "Program"),
          Root.versioned[Interface]("interface", Schema.Interface, "Interface"),
          Root.versioned[Package]("package", Schema.Package, "Package"),
          Root.versioned[Package]("package_service_result", Schema.PackageWire, "package-service Package"),
          Root.versioned[Program]("program_service_result", Schema.PackageWire, "package-service Program"),
          Root.versioned[Package.LinkRequest]("packagelinkrequest", Schema.PackageWire, "PackageLinkRequest"),
          Root.versioned[Program.LinkRequest]("programlinkrequest", Schema.PackageWire, "ProgramLinkRequest"),
          Root.versioned[Compile.Bundle]("compilebundle", Schema.CompileWire, "CompileBundle"),
          Root.raw[List[StructDef]]("structdefs"),
          Root.versioned[List[StructDef]]("hashed_structdefs", Schema.Program, "StructDef list"),
          Root.raw[Compile.Result]("compileresult"),
          Root.raw[Pass.RunResult]("passrunresult")
        )
      }
      val msgpackReachable = CppMsgPackCodecGen.reachable(structs, msgpackRoots)
      val msgpackCodecSources =
        structs.flatMap(CppMsgPackCodecGen.emit(msgpackReachable)(_))
      validateGeneratedNames(structs, msgpackRoots)

      val adtHeader = StructSource.emitHeader(namespace, adtSources)
      val adtImpl   = emitStructImpl(namespace, adtFileName, adtSources)

      val reprHeader = s"""|#pragma once
                         |
                         |#include <optional>
                         |#include "ast.h"
                         |
                         |namespace $namespace {
                         |$reprProtos
                         |}
                         |""".stripMargin

      val reprImpl = s"""|#include "polyast_repr.h"
                       |#include "aspartame/all.hpp"
                       |#include "fmt/core.h"
                       |
                       |using namespace aspartame;
                       |using namespace std::string_literals;
                       |
                       |namespace $namespace {
                       |$reprImpls
                       |}
                       |""".stripMargin

      // Keep Type.canonicalName and its Term constructor in sync.
      val jitConsts: List[(PolyAST.Type, String, String)] = List(
        (PolyAST.Type.Bool1, "std::int8_t", "rd(std::int8_t{}) != 0"),
        (PolyAST.Type.IntU8, "std::int8_t", "rd(std::int8_t{})"),
        (PolyAST.Type.IntU16, "std::uint16_t", "rd(std::uint16_t{})"),
        (PolyAST.Type.IntU32, "std::int32_t", "rd(std::int32_t{})"),
        (PolyAST.Type.IntU64, "std::int64_t", "rd(std::int64_t{})"),
        (PolyAST.Type.IntS8, "std::int8_t", "rd(std::int8_t{})"),
        (PolyAST.Type.IntS16, "std::int16_t", "rd(std::int16_t{})"),
        (PolyAST.Type.IntS32, "std::int32_t", "rd(std::int32_t{})"),
        (PolyAST.Type.IntS64, "std::int64_t", "rd(std::int64_t{})"),
        (PolyAST.Type.Float16, "std::uint16_t", "halfToFloat(rd(std::uint16_t{}))"),
        (PolyAST.Type.Float32, "float", "rd(float{})"),
        (PolyAST.Type.Float64, "double", "rd(double{})")
      )
      val jitCases = jitConsts
        .map((t, cTpe, readExpr) =>
          s"""  if (typeName == "${t.canonicalName}") return n == sizeof($cTpe) ? std::optional<Term::Any>(Term::${t}Const($readExpr)) : std::nullopt;"""
        )
        .mkString("\n")
      val jitHeader = s"""|#pragma once
                        |// GENERATED by polyregion.ast.CodeGen - do not edit
                        |
                        |#include <cstdint>
                        |#include <cstring>
                        |#include <optional>
                        |#include <string_view>
                        |
                        |#include "ast.h"
                        |
                        |namespace $namespace {
                        |[[nodiscard]] inline float halfToFloat(std::uint16_t h) {
                        |  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
                        |  std::uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu, bits = 0;
                        |  if (exp == 0 && mant == 0) bits = sign;
                        |  else if (exp == 0) {
                        |    exp = 113;
                        |    while (!(mant & 0x400u)) { mant <<= 1; --exp; }
                        |    bits = sign | (exp << 23) | ((mant & 0x3ffu) << 13);
                        |  } else if (exp == 0x1fu) bits = sign | 0x7f800000u | (mant << 13);
                        |  else bits = sign | ((exp + 112) << 23) | (mant << 13);
                        |  float f;
                        |  std::memcpy(&f, &bits, sizeof(f));
                        |  return f;
                        |}
                        |[[nodiscard]] inline std::optional<Term::Any> jitConstFromTypeName(std::string_view typeName, const void *bytes, size_t n) {
                        |  const auto rd = [&](auto z) { decltype(z) x{}; if (n >= sizeof(x)) std::memcpy(&x, bytes, sizeof(x)); return x; };
                        |$jitCases
                        |  return std::nullopt;
                        |}
                        |}
                        |""".stripMargin

      val adtHash         = md5(adtFingerprint(structs))
      val packageWireHash = md5(packageDigest + "\n" + adtFingerprint(wireStructs))
      val compileWireHash = md5(adtFingerprint(compileStructs))

      val jsonCodecHeader = CppCodecGen.emitHeader(namespace, jsonCodecSources, msgpackRoots)
      val jsonCodecImpl = CppCodecGen.emitImpl(
        namespace,
        jsonCodecFileName,
        adtHash,
        programDigest,
        packageDigest,
        packageWireHash,
        compileWireHash,
        jsonCodecSources,
        msgpackCodecSources,
        msgpackRoots
      )

      println(
        s"Generated ${(adtHeader + adtImpl + jsonCodecHeader + jsonCodecImpl + reprHeader + reprImpl).count(_ == '\n')} lines"
      )
      println(s"MD5=$adtHash")

      val target = Paths.get("../native/polyast/generated/").toAbsolutePath.normalize
      val scalaTarget = Paths
        .get("compiler/src/main/scala/polyregion/scalalang/generated/PolyASTWireSchema.scala")
        .toAbsolutePath
        .normalize
      val packageWireScalaTarget = Paths
        .get("ast/src/main/scala/polyregion/ast/generated/PolyPackageWireSchema.scala")
        .toAbsolutePath
        .normalize
      writeGenerated(target)(
        List(
          "polyast.h"         -> adtHeader,
          "polyast.cpp"       -> adtImpl,
          "polyast_codec.h"   -> jsonCodecHeader,
          "polyast_codec.cpp" -> jsonCodecImpl,
          "polyast_repr.h"    -> reprHeader,
          "polyast_repr.cpp"  -> reprImpl,
          "polyast_jit.h"     -> jitHeader
        )
      )
      overwrite(scalaTarget)(
        s"""package polyregion.scalalang.generated
           |
           |import javax.annotation.processing.Generated
           |
           |@Generated(Array("polyregion.ast.CodeGen"))
           |object PolyASTWireSchema {
           |  inline val ProgramHash = "$programDigest"
           |  inline val PackageHash = "$packageDigest"
           |}
           |""".stripMargin
      )
      Files.createDirectories(packageWireScalaTarget.getParent)
      overwrite(packageWireScalaTarget)(
        s"""package polyregion.ast.generated
           |
           |import javax.annotation.processing.Generated
           |
           |@Generated(Array("polyregion.ast.CodeGen"))
           |private[polyregion] object PolyPackageWireSchema {
           |  inline val Hash        = "$packageWireHash"
           |  inline val PackageHash = "$packageDigest"
           |}
           |""".stripMargin
      )
    })
  }

  private val ((programHash, packageHash), writePolyASTSources) = generateAstBindings()

  def programVersioned(x: Program): MsgPack.Versioned[Program]                    = MsgPack.Versioned(programHash, x)
  def structDefsVersioned(x: List[StructDef]): MsgPack.Versioned[List[StructDef]] = MsgPack.Versioned(programHash, x)

  private def writeConventions(): Unit = {
    val target = Paths.get("../native/common/generated/polyregion/conventions.h").toAbsolutePath.normalize
    println(s"Writing conventions to $target")
    Files.createDirectories(target.getParent)
    overwrite(target)(ConventionsCodeGen.conventionsHeader)
    overwrite(target.resolveSibling("host_abi.cmake"))(ConventionsCodeGen.hostAbiCmake)
  }

  private val regionContext = RegionConfig("polyregion.jvm.runtime.Context")
  private val regionCpp     = CppRegionConfig("polyregion::offload", List("polystl/algorithm_impl.h"))
  private val regionJava    = JavaConfig("polyregion", "Offload", Some(regionContext))
  private val regionScala   = ScalaConfig("polyregion", "offload", Some(regionContext))

  private def writeCoreInterface(): Unit = {
    val outputs = List(
      "../native/common/generated/polyregion/core.hpp" -> InterfaceCodeGen
        .cppHeader(Core.interfaceDef, contextOverloads = true),
      "../polystl/include/polyregion/offload.hpp" -> InterfaceCodeGen.cppRegionHeader(Core.interfaceDef, regionCpp),
      "runtime-java/src/main/java/polyregion/Offload.java" -> InterfaceCodeGen.javaClass(Core.interfaceDef, regionJava),
      "runtime-java/src/test/java/polyregion/OffloadCompileTest.java" ->
        InterfaceCodeGen.javaCompileTest(Core.interfaceDef, regionJava, "OffloadCompileTest"),
      "runtime-scala/src/main/scala/polyregion/offload.scala" -> InterfaceCodeGen
        .scalaObject(Core.interfaceDef, regionScala),
      "runtime-scala/src/test/scala/polyregion/OffloadCompileTest.scala" ->
        InterfaceCodeGen.scalaCompileTest(Core.interfaceDef, regionScala, "OffloadCompileTest")
    )
    outputs.foreach { (path, source) =>
      val target = Paths.get(path).toAbsolutePath.normalize
      println(s"Writing the core projection to $target")
      Files.createDirectories(target.getParent)
      overwrite(target)(source)
    }
  }

  private def writeEnums(): Unit = {
    val header   = Paths.get("../native/common/generated/polyregion/enums.h").toAbsolutePath.normalize
    val javaBase = Paths.get("binding-jvm/src/main/java/polyregion/jvm").toAbsolutePath.normalize
    println(s"Writing enums to $header and Java mirrors under $javaBase")
    Files.createDirectories(header.getParent)
    overwrite(header)(EnumCodeGen.cppHeader)
    EnumCodeGen.javaMirrors.foreach { (rel, src) =>
      val target = javaBase.resolve(rel)
      Files.createDirectories(target.getParent)
      overwrite(target)(src)
    }
  }

  private def writeAbiSources(
      name: String,
      header: String,
      symbols: String,
      exports: String, //
      headerSrc: String,
      symbolsSrc: String,
      exportsSrc: String
  ): Unit = {
    val headerT  = Paths.get(header).toAbsolutePath.normalize
    val symbolsT = Paths.get(symbols).toAbsolutePath.normalize
    val exportsT = Paths.get(exports).toAbsolutePath.normalize
    println(s"Writing $name ABI to $headerT")
    for (p <- List(headerT, symbolsT, exportsT)) Files.createDirectories(p.getParent)
    overwrite(headerT)(headerSrc)
    overwrite(symbolsT)(symbolsSrc)
    overwrite(exportsT)(exportsSrc)
  }

  def main(args: Array[String]): Unit = {
    writePolyASTSources()
    writeAbiSources(
      name = "PolyPass",
      header = "../native/polyc/include/polyregion/polypass.h",
      symbols = "../native/polyc/generated/polypass_symbols.h",
      exports = "../native/polyc/generated/polypass-exports.txt",
      headerSrc = CAbiCodeGen.polyPassHeader,
      symbolsSrc = CAbiCodeGen.polyPassSymbolsHeader,
      exportsSrc = CAbiCodeGen.polyPassExportsList
    )
    writeAbiSources(
      name = "PolyPackage",
      header = "../native/common/generated/polyregion/polypackage.h",
      symbols = "../native/common/generated/polyregion/polypackage_symbols.h",
      exports = "../native/polyc/generated/polypackage-exports.txt",
      headerSrc = CAbiCodeGen.polyPackageHeader, // expands the PolyPackageAbi version and operation surface here
      symbolsSrc = CAbiCodeGen.polyPackageSymbolsHeader,
      exportsSrc = CAbiCodeGen.polyPackageExportsList
    )
    writeAbiSources(
      name = "polyc_jit",
      header = "../native/common/generated/polyregion/polyc_jit.h",
      symbols = "../native/common/generated/polyregion/polyc_jit_symbols.h",
      exports = "../native/polyc/generated/polyc_jit-exports.txt",
      headerSrc = CAbiCodeGen.polyJitHeader,
      symbolsSrc = CAbiCodeGen.polyJitSymbolsHeader,
      exportsSrc = CAbiCodeGen.polyJitExportsList
    )
    writeConventions()
    writeCoreInterface()
    writeEnums()
    generateJniBindings()
  }

}
