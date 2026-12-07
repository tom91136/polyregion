package polyregion.javalang

import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*

class StreamProgramNeutralSuite extends munit.FunSuite {

  private val suffix = "compiler/src/main/scala/polyregion/javalang/StreamProgram.scala"

  private val source = {
    val classes = Path.of(classOf[StreamProgram.type].getProtectionDomain.getCodeSource.getLocation.toURI)
    Iterator
      .iterate(classes)(_.getParent)
      .take(9)
      .flatMap(base => List(base.resolve(suffix), base.resolve("frontend").resolve(suffix)))
      .find(Files.isRegularFile(_))
      .getOrElse(fail(s"cannot find $suffix from $classes"))
  }

  private val imports =
    Files
      .readAllLines(source)
      .asScala
      .toList
      .map(_.trim)
      .filter(_.startsWith("import "))
      .flatMap(_.drop("import ".length).split(',').map(_.trim))

  test("the stage program imports no javac types") {
    val packages = imports.filter(_.startsWith("com.sun."))
    assert(packages.isEmpty, s"javac imports in $source: $packages")
    val javacTypes = Set("JCTree", "TreeMaker", "Names", "JSymbol", "Symbol", "Symtab", "Types")
    val names = imports
      .map(_.split('.').last)
      .filter(javacTypes.contains(_))
    assert(names.isEmpty, s"javac type imports in $source: $names")
  }
}
