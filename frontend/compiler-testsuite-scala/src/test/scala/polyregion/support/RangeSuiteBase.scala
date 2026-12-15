package polyregion

import polyregion.jvm.runtime as rt

@SuppressWarnings(Array("bonsai:inline-parameter-reuse"))
trait RangeSuiteBase extends BaseSuite with DeviceFixtures {

  private inline def onHostAndNvidia(name: String)(inline body: rt.Context => Unit): Unit = {
    test(s"[host] $name")(withContext("host", hostDevice)(body(_)))
    test(s"[nvidia] $name")(withContext("nvidia", nvidiaDevice)(body(_)))
  }

  protected inline def same[A](name: String)(inline f: => A): Unit =
    onHostAndNvidia(name)(ctx => assertEquals(run[A](ctx)(f), f))

  protected inline def sameOnHost[A](name: String)(inline f: => A): Unit =
    test(s"[host] $name")(
      withContext("host", hostDevice)(ctx => assertEquals(run[A](ctx)(f), f))
    )

  protected inline def raisesSame[A](name: String)(inline f: => A): Unit =
    onHostAndNvidia(name) { ctx =>
      val expected = intercept[Throwable](f)
      val actual   = intercept[Throwable](run[A](ctx)(f))
      assertEquals(actual.getClass, expected.getClass)
      assertEquals(actual.getMessage, expected.getMessage)
    }

  protected inline def raisesClass(name: String)(inline f: => Int): Unit =
    onHostAndNvidia(name) { ctx =>
      val expected = intercept[Throwable](f)
      val actual   = intercept[Throwable](run[Int](ctx)(f))
      assertEquals(actual.getClass, expected.getClass)
    }

  protected inline def raisesInstance[E <: Throwable: scala.reflect.ClassTag](name: String, message: String)(
      inline f: => Unit
  ): Unit =
    onHostAndNvidia(name) { ctx =>
      val actual = intercept[Throwable](run[Unit](ctx)(f))
      assertEquals(actual.getClass, scala.reflect.classTag[E].runtimeClass)
      assertEquals(actual.getMessage, message)
    }
}
