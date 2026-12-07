package polyregion

import polyregion.jvm.runtime as rt

object ClosedContext {

  def host: rt.Context = {
    val device = rt.Context.platforms().flatMap(_.devices).find(d => d.platformKind == 1 && d.moduleFormat == 2).get
    val ctx    = rt.Context.create(device)
    ctx.close()
    ctx
  }
}
