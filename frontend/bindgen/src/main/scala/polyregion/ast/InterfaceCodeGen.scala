package polyregion.ast

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path}

import polyregion.ast.PolyAST as p

object InterfaceCodeGen {

  def cppHeader(interfaceDef: p.Interface, contextOverloads: Boolean = false): String =
    CppInterfaceCodeGen(interfaceDef, contextOverloads)

  def cppRegionHeader(interfaceDef: p.Interface, config: CppRegionConfig): String =
    CppRegionCodeGen(interfaceDef, config)

  def fortranModule(interfaceDef: p.Interface, config: FortranConfig): String =
    FortranInterfaceCodeGen(interfaceDef, config)

  def scalaObject(interfaceDef: p.Interface, config: ScalaConfig): String =
    ScalaInterfaceCodeGen(interfaceDef, config)

  def scalaCompileTest(interfaceDef: p.Interface, config: ScalaConfig, objectName: String): String =
    ScalaInterfaceCodeGen.compileTest(interfaceDef, config, objectName)

  def scalaSignatures(interfaceDef: p.Interface, objectName: String): String =
    ScalaInterfaceCodeGen.signatures(interfaceDef, objectName)

  def javaClass(interfaceDef: p.Interface, config: JavaConfig): String =
    JavaInterfaceCodeGen(interfaceDef, config)

  def javaCompileTest(interfaceDef: p.Interface, config: JavaConfig, className: String): String =
    JavaInterfaceCodeGen.compileTest(interfaceDef, config, className)

  def javaOverloadCount(decl: p.FunctionDecl): Int =
    JavaInterfaceCodeGen.overloadCount(decl)

  def checkCurrent(path: Path, expected: String): Either[String, Unit] =
    if (!Files.exists(path)) Left(s"generated output is missing: $path")
    else {
      val actual = Files.readString(path, StandardCharsets.UTF_8)
      Either.cond(actual == expected, (), s"generated output is stale: $path")
    }
}
