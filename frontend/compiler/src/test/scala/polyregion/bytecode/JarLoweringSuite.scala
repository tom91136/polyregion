package polyregion.bytecode

class JarLoweringSuite extends munit.FunSuite {

  private val full  = sys.props.get("polyregion.bytecode.jarLowering").contains("full")
  private val limit = if (full) Int.MaxValue else 500

  override def munitTimeout: scala.concurrent.duration.Duration =
    scala.concurrent.duration.Duration(20, "min")

  private def lowers(name: String, marker: Class[?], floor: Int): Unit =
    test(s"every method of $name either lowers or is refused by name") {
      val report = JarLowering.scan(JarLowering.Corpus(name, JarLowering.locate(marker)), limit)
      println(report.render)
      assert(report.crashes.isEmpty, s"${report.crashes.size} method(s) crashed the frontend:\n${report.render}")
      assert(report.stalled.isEmpty, s"the scan stalled:\n${report.render}")
      assert(report.attempted > 0, s"the corpus is empty:\n${report.render}")
      // the floor is what the sample reaches today
      if (!full) assert(report.lowered >= floor, s"lowered ${report.lowered}, floor $floor:\n${report.render}")
    }

  lowers("scala-library", classOf[scala.collection.immutable.List[?]], floor = 55)
  lowers("scala3-compiler", classOf[dotty.tools.dotc.Driver], floor = 170)
  lowers("guava", classOf[com.google.common.math.IntMath], floor = 50)
}
