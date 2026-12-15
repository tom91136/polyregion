package polyregion.stream

import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.Using

class NeutralImportsSuite extends munit.FunSuite {

  private val suffix = "compiler/src/main/scala/polyregion/stream"

  private val sources = {
    val classes = Path.of(classOf[Chain].getProtectionDomain.getCodeSource.getLocation.toURI)
    val root = Iterator
      .iterate(classes)(_.getParent)
      .take(9)
      .flatMap(base => List(base.resolve(suffix), base.resolve("frontend").resolve(suffix)))
      .find(Files.isDirectory(_))
      .getOrElse(fail(s"cannot find $suffix from $classes"))
    Using.resource(Files.list(root))(_.toList.asScala.toList)
  }

  test("the shared lowering imports neither javac nor Scala macro types") {
    assert(sources.nonEmpty)
    val banned = List("com.sun.", "javax.lang.model.", "scala.quoted").map("import " + _)
    val offending = for {
      source <- sources
      line   <- Files.readAllLines(source).asScala.map(_.trim)
      if banned.exists(line.startsWith(_))
    } yield s"${source.getFileName}: $line"
    assertEquals(offending, Nil)
  }
}
