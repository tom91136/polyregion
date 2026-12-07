package polyregion

import polyregion.jvm.runtime as rt
import polyregion.scalalang.*

import scala.collection.mutable

trait RangeSuiteBase extends munit.FunSuite {

  private val devices = rt.Context.platforms().flatMap(_.devices)
  private val host    = devices.find(d => d.platformKind == 1 && d.moduleFormat == 2)
  private val nvidia  = devices.find(d => d.platformKind == 2 && d.cudaArchitectureMajor > 0)

  private def withContext(label: String, device: Option[rt.DeviceInfo])(f: rt.Context => Unit): Unit = device match {
    case None => assume(cond = false, s"no $label device in the catalogue")
    case Some(d) =>
      val ctx = rt.Context.create(d)
      try f(ctx)
      finally ctx.close()
  }

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  protected inline def run[A](ctx: rt.Context)(inline f: => A): A = {
    @SuppressWarnings(Array("bonsai:as-instance-of"))
    val holder  = mutable.ListBuffer[A](null.asInstanceOf[A])
    var outcome = Option.empty[Either[Throwable, Unit]]
    compiletime.offload0(ctx, result => outcome = Some(result)) { holder(0) = f; () }
    outcome.get.fold(throw _, _ => holder(0))
  }

  private inline def onHostAndNvidia(name: String)(inline body: rt.Context => Unit): Unit = {
    test(s"[host] $name")(withContext("host", host)(body(_)))
    test(s"[nvidia] $name")(withContext("nvidia", nvidia)(body(_)))
  }

  protected inline def same[A](name: String)(inline f: => A): Unit =
    onHostAndNvidia(name)(ctx => assertEquals(run[A](ctx)(f), f))

  protected inline def sameOnHost[A](name: String)(inline f: => A): Unit =
    test(s"[host] $name")(
      withContext("host", host)(ctx => assertEquals(run[A](ctx)(f), f))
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
