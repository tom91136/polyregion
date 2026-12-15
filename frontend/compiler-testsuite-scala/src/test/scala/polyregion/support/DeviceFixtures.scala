package polyregion

import polyregion.jvm.runtime as rt

object DeviceFixtures {

  lazy val devices: Seq[rt.DeviceInfo] = rt.Context.platforms().flatMap(_.devices).toSeq

  def device(accept: rt.DeviceInfo => Boolean): Option[rt.DeviceInfo] = devices.find(accept)

  def hostDevice: Option[rt.DeviceInfo] = device(d => d.platformKind == 1 && d.moduleFormat == 2)

  def nvidiaDevice: Option[rt.DeviceInfo] = device(d => d.platformKind == 2 && d.cudaArchitectureMajor > 0)

  def vulkanDevice: Option[rt.DeviceInfo] =
    device(d => d.moduleFormat == 7 && sys.props.getOrElse("polyregion.platform", "").startsWith("spirv_glcompute"))
}

trait DeviceFixtures extends munit.FunSuite {

  protected def device(accept: rt.DeviceInfo => Boolean): Option[rt.DeviceInfo] = DeviceFixtures.device(accept)

  protected def hostDevice: Option[rt.DeviceInfo]   = DeviceFixtures.hostDevice
  protected def nvidiaDevice: Option[rt.DeviceInfo] = DeviceFixtures.nvidiaDevice
  protected def vulkanDevice: Option[rt.DeviceInfo] = DeviceFixtures.vulkanDevice

  protected def withContext(label: String, device: Option[rt.DeviceInfo])(f: rt.Context => Unit): Unit =
    device match {
      case None => assume(cond = false, s"no $label device in the catalogue")
      case Some(d) =>
        val ctx = rt.Context.create(d)
        try f(ctx)
        finally ctx.close()
    }

  protected def withContext(device: Option[rt.DeviceInfo])(f: rt.Context => Unit): Unit =
    withContext("matching", device)(f)
}
