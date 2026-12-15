package polyregion

import scala.compiletime.*
import scala.reflect.ClassTag

trait CudaIntrinsicBase extends BaseSuite {

  protected lazy val hasCuda = CudaRuntime.hasDevice

  protected inline def onCuda[A](inline f: => A): A =
    BaseSuite
      .offloadResult(polyregion.scalalang.blocking.CUDA.devices.head.context)(f)
      .fold(throw _, identity)

  protected inline def offloadOutcome[A](inline f: => A): Either[Throwable, Unit] =
    BaseSuite
      .offloadResult(polyregion.scalalang.blocking.CUDA.devices.head.context)(f)
      .map(_ => ())

  protected inline def testFails[A](name: String, message: String = "by zero")(inline f: => A) =
    test(name) {
      assume(hasCuda, "no CUDA device")
      intercept[ArithmeticException](f)
      offloadOutcome[A](f) match {
        case Left(e)  => assert(e.getMessage.contains(message), e.getMessage)
        case Right(_) => fail(s"offload did not report $message")
      }
    }

  @SuppressWarnings(Array("bonsai:inline-parameter-reuse"))
  protected inline def cudaExpr[A <: AnyVal](inline r: A)(using C: ClassTag[A]) =
    test(s"${C.runtimeClass}=${codeOf(r)}=$r") {
      assume(hasCuda, "no CUDA device")
      val actual   = onCuda(r)
      val expected = r
      assertValEquals(actual, expected)
    }

}
