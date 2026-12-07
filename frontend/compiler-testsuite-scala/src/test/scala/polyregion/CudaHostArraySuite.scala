package polyregion

import polyregion.jvm.runtime as rt

class CudaHostArraySuite extends HostArrayBase {

  private lazy val cuda = rt.Context
    .platforms()
    .flatMap(_.devices)
    .find(d => d.platformKind == 2 && d.cudaArchitectureMajor > 0)
    .map(rt.Context.create(_))

  override protected def available: Boolean = cuda.isDefined

  protected def ctx: rt.Context = cuda.get

  override def afterAll(): Unit = {
    cuda.foreach(_.close())
    super.afterAll()
  }
}
