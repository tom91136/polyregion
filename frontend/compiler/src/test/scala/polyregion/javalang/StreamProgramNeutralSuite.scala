package polyregion.javalang

class StreamProgramNeutralSuite extends munit.FunSuite {

  private val source = {
    val classes =
      java.nio.file.Paths.get(classOf[StreamProgram.type].getProtectionDomain.getCodeSource.getLocation.toURI)
    val suffix = "src/main/scala/polyregion/javalang/StreamProgram.scala"
    val candidates = Iterator
      .iterate(classes)(_.getParent)
      .take(12)
      .flatMap(base => List(base.resolve(suffix), base.resolve("compiler").resolve(suffix)))
      .find(p => java.nio.file.Files.isRegularFile(p))
    candidates.getOrElse(fail(s"cannot locate $suffix from $classes"))
  }

  test("the stage program has no javac dependency") {
    val text      = java.nio.file.Files.readString(source)
    val forbidden = List("com.sun.tools.javac", "JCTree", "TreeMaker", "Names", "JSymbol")
    forbidden.foreach { token =>
      assert(!text.contains(token), s"StreamProgram.scala still mentions $token")
    }
  }
}
