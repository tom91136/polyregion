package polyregion.spectra

import java.nio.file.{Files, Paths}

import polyregion.ast.PolyAST as p
import polyregion.ast.generated.PolyPackageWireSchema
import polyregion.ast.{Core, InterfaceCodeGen, MsgPack, validate, validateInterfaceDeclaration}

import scala.jdk.StreamConverters.*
import scala.util.Using

class SpectraSuite extends munit.FunSuite {

  private val root = Paths.get(sys.props("user.dir")).toAbsolutePath.normalize

  test("declarations are structurally valid") {
    val interfaceDef = Spectra.interfaceDef

    assertEquals(interfaceDef.name, p.Sym("spectra"))
    assertEquals(interfaceDef.declarations.flatMap(_.validate), Nil)
    assertEquals(interfaceDef.declarations.flatMap(_.validateInterfaceDeclaration), Nil)
  }

  test("core interface package carries polyregion.core") {
    val bytes = SpectraCodeGen
      .binaryOutputs(root)
      .toMap
      .apply(root.resolve("generated/package/polyregion.core.interface.polyast"))

    assertEquals(
      MsgPack.decode[MsgPack.Versioned[p.Interface]](bytes),
      Right(MsgPack.Versioned(PolyPackageWireSchema.PackageHash, Core.interfaceDef))
    )
    assertEquals(Core.interfaceDef.name, p.Sym("polyregion.core"))
    assertEquals(Core.interfaceDef.declarations.flatMap(_.validateInterfaceDeclaration), Nil)
  }

  test("generated APIs are current") {
    assertEquals(SpectraCodeGen.checkGenerated(root), Nil)
  }

  test("generated C++ test matrix covers every declaration") {
    val dir = root.resolve("test/generated")
    val actual = Using.resource(Files.list(dir)) { paths =>
      paths
        .toScala(List)
        .filter(path => path.getFileName.toString.endsWith(".cpp") && Files.isRegularFile(path))
        .map(_.getFileName.toString)
        .toSet
    }
    val expected     = Spectra.interfaceDef.declarations.map(decl => s"${decl.name.last}.cpp").toSet
    val declarations = Spectra.interfaceDef.declarations.map(decl => s"${decl.name.last}.cpp" -> decl).toMap

    assertEquals(actual, expected)
    assertEquals(actual.size, Spectra.interfaceDef.declarations.size)
    actual.foreach { name =>
      val text = Files.readString(dir.resolve(name))
      assert(text.contains(s"#pragma region case: ${name.stripSuffix(".cpp")}"), name)
      assert(text.contains("#pragma region do: polycpp {spectra_stdpar} -o {output} {input}"), name)
      assert(text.contains("#pragma region requires: pass"), name)
      assert(text.contains("#include <polyregion/spectra.hpp>"), name)
      assert(text.contains("#include \"support.hpp\""), name)
      assert(text.contains(s"// ${SpectraTestCodeGen.Banner}"), name)
      assert(text.contains("spectra_test_value4"), name)
      assert(text.contains("spectra_test_value8"), name)
      assert(text.contains("spectra_test_value12"), name)
      declarations(name).tpeVars.size match {
        case 1 => ()
        case 2 => assert(text.contains("w4-w8/"), name)
        case 3 =>
          assert(text.contains("w4-w8-w8/"), name)
          assert(text.contains("w12-w12-w8/"), name)
        case arity => fail(s"$name has unsupported type arity $arity")
      }
    }
  }

  test("generated host C++ cases cover every declaration without offload") {
    val dir      = root.resolve("test/host")
    val expected = Spectra.interfaceDef.declarations.map(decl => s"${decl.name.last}.cpp").toSet
    val actual = Using.resource(Files.list(dir)) { paths =>
      paths.toScala(List).filter(Files.isRegularFile(_)).map(_.getFileName.toString).toSet
    }

    assertEquals(actual, expected)
    actual.foreach { name =>
      val algo = name.stripSuffix(".cpp")
      val text = Files.readString(dir.resolve(name))
      assert(text.contains(s"#pragma region case: $algo"), name)
      assert(!text.contains("offload-only"), name)
      assert(text.contains("#include <polyregion/spectra/host.hpp>"), name)
      assert(text.contains(s"spectra::host::$algo<"), name)
      assert(text.contains("#include \"support.hpp\""), name)
    }
  }

  test("generated C++ coverage combines rather than multiplies type and size rows") {
    val reduce = Files.readString(root.resolve("test/generated/reduce.cpp"))
    assert(reduce.contains("w4/n31"))
    assert(reduce.contains("w4/n777"))
    assert(!reduce.contains("w8/n31"))
    assert(!reduce.contains("w12/n777"))

    val transformBinary = Files.readString(root.resolve("test/generated/transform_binary.cpp"))
    assertEquals("""ok &= run<.*spectra_test_run_mode::plain>""".r.findAllIn(transformBinary).size, 15)
  }

  test("generated Scala and Fortran consumers instantiate every declaration") {
    val scalaCompileTest = Files.readString(root.resolve("test/scala/polyregion/check_surface.scala"))
    val fortranSurface   = Files.readString(root.resolve("test/fortran/check_surface.f90"))

    Spectra.interfaceDef.declarations.foreach { decl =>
      val name = decl.name.last
      assertEquals(raw"spectraSignatures\.$name\(".r.findAllIn(scalaCompileTest).size, 1, s"Scala: $name")
      assertEquals(raw"polyregion_$name\(".r.findAllIn(fortranSurface).size, 1, s"Fortran: $name")
    }
    List("w4", "w8", "w12").foreach { width =>
      assert(scalaCompileTest.contains(width), s"Scala surface has no $width instantiation")
      assert(fortranSurface.contains(width), s"Fortran surface has no $width instantiation")
    }
  }

  test("generated Java surface calls every declaration once per overload") {
    val surface = Files.readString(root.resolve("test/java/polyregion/check_surface.java"))
    val stubs   = Files.readString(root.resolve("generated/java/polyregion/Spectra.java"))

    Spectra.interfaceDef.declarations.foreach { decl =>
      val name      = decl.name.last
      val overloads = InterfaceCodeGen.javaOverloadCount(decl)
      assertEquals(raw"Spectra\.$name\(".r.findAllIn(surface).size, overloads, s"Java: $name")
      assertEquals(
        raw"""@Interface\("spectra:spectra\.$name"\)""".r.findAllIn(stubs).size,
        overloads,
        s"Java stubs: $name"
      )
    }
    assert(surface.contains("Value"), "Java surface has no reference instantiation")
  }

  test("generated C++ surface instantiates every host body") {
    val cppSurface = Files.readString(root.resolve("test/cpp/check_surface.cpp"))

    Spectra.interfaceDef.declarations.foreach { decl =>
      val name = decl.name.last
      assertEquals(raw"spectra::host::$name<".r.findAllIn(cppSurface).size, 1, s"C++: $name")
    }
  }

  test("generated C++ API exposes one native implementation hook") {
    val header = SpectraCodeGen.cppHeader

    assert(header.contains("#ifdef POLYREGION_SPECTRA_IMPLEMENT"))
    assert(header.contains("POLYREGION_SPECTRA_IMPLEMENT(reduce, in, n, init, op);"))
    assertEquals(
      "(?<!#define )POLYREGION_SPECTRA_IMPLEMENT\\(".r.findAllIn(header).size,
      Spectra.interfaceDef.declarations.size
    )
  }

  test("public type variables are unconstrained") {
    val variables = Spectra.interfaceDef.declarations.flatMap(_.tpeVars)
    assert(variables.nonEmpty)
    assert(variables.forall(_.exactSizeInBytes.isEmpty))
  }

  test("erased value algorithms carry their semantics as callables") {
    val callableArguments = Spectra.interfaceDef.declarations.map { decl =>
      decl.name.last -> decl.args.count(_.named.tpe match {
        case p.Type.Exec(_, _, _) => true
        case _                    => false
      })
    }.toMap

    List("count", "find", "remove", "remove_copy", "replace", "replace_copy", "sequence").foreach { name =>
      assertEquals(callableArguments(name), 1, name)
    }
  }
}
