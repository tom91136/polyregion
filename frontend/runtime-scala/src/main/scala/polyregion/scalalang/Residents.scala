package polyregion.scalalang

import polyregion.jvm.runtime as rt
import polyregion.jvm.marshal.Marshal

object Residents {

  class Launch(ctx: rt.Context) {
    private val arrays = rt.ReflectedSet(ctx)

    val residentPointer: Marshal.ResidentPointer = (root: AnyRef) =>
      reflectedOf(root) match {
        case Some(array) => arrays.adopt(array)
        case None        => pointerOf(ctx, root)
      }

    def read(): Unit = arrays.read()

    def fence(): Unit = arrays.fence()
  }

  def launch(ctx: rt.Context): Launch = Launch(ctx)

  @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
  def pointerOf(ctx: rt.Context, root: Any): Long = reflectedOf(root) match {
    case Some(array) => rt.ReflectedSet.address(ctx, array)
    case None =>
      root match {
        case b: Buffer[?] =>
          Option(rt.Residency.ownerOf(b.backing)) match {
            case None                                  => 0L
            case Some(owner) if owner == ctx.residency => owner.devicePointer(b.backing)
            case Some(owner) =>
              throw IllegalStateException(
                s"Buffer is resident on ${owner.context} but launched on $ctx, leave the scope or launch on that context"
              )
          }
        case _ => 0L
      }
  }

  private def reflectedOf(root: Any): Option[rt.ReflectedArray] = root match {
    case b: Buffer[?]         => Option(b.reflected)
    case a: rt.ReflectedArray => Some(a)
    case _                    => None
  }
}
