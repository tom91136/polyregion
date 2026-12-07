package polyregion.javalang

import polyregion.ast.Interpreter

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
object StepsFixtures {

  object SlowInit {
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private var n = 0
    while (n < 2000000) n += 1
    val ready: Int = n
  }

  object FailingInit {
    val boom: Int = throw IllegalStateException("initialiser failed")
  }

  class NoSingleton

  object Swallow {
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private def spin(): Int = {
      var i = 0
      while (i < 2000000) i += 1
      i
    }

    @SuppressWarnings(Array("scalafix:DisableSyntax.return"))
    def overBudget(): Int =
      try spin()
      catch { case _: Throwable => return 42 }
  }
}

class StepsSuite extends munit.FunSuite {

  private def metered(name: String): Class[?] =
    Class.forName(s"polyregion.javalang.StepsFixtures$$$name", false, MeteredClassLoader)

  private def outcome[A](f: => A): Either[Throwable, A] =
    try Right(f)
    catch { case t: Throwable => Left(t) }

  test("a singleton initialiser over the budget is exhausted, not run unbudgeted") {
    intercept[Interpreter.StepsExhausted](Differential.receiverOf(metered("SlowInit$")))
  }

  test("a failing singleton initialiser is not reported as a missing receiver") {
    val failure = outcome(Differential.receiverOf(metered("FailingInit$")))
    failure match {
      case Left(_: ExceptionInInitializerError) => ()
      case other                                => fail(s"got $other")
    }
  }

  test("a class without a singleton field has no receiver") {
    val absent: Either[String, Object] = Left(Differential.NoReceiver)
    assertEquals(Differential.receiverOf(metered("NoSingleton")), absent)
  }

  test("a callee that catches exhaustion still exhausts the budget") {
    val cls = metered("Swallow$")
    val obj = cls.getField("MODULE$").get(cls)
    val m   = cls.getDeclaredMethod("overBudget")
    intercept[Interpreter.StepsExhausted] {
      Steps.within(Steps.Budget)(Differential.invoke(m, Some(obj), Nil))
    }
  }
}
