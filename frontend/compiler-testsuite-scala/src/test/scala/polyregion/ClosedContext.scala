package polyregion

import polyregion.jvm.runtime as rt

object ClosedContext {

  def host: rt.Context = {
    val device = DeviceFixtures.hostDevice.get
    val ctx    = rt.Context.create(device)
    ctx.close()
    ctx
  }
}
