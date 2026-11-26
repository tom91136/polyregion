package polyregion

import polyregion.jvm.runtime as rt
import polyregion.scalalang.blocking.Host

class HostArraySuite extends HostArrayBase {
  protected def ctx: rt.Context = Host.context
}
