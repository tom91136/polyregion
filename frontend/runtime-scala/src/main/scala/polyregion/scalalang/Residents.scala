package polyregion.scalalang

import polyregion.jvm.runtime as rt
import polyregion.jvm.twin.Marshal

object Residents {

  final class Launch(ctx: rt.Context) {
    private val arrays = rt.ReflectedSet(ctx)

    val residentPointer: Marshal.ResidentPointer = (root: AnyRef) =>
      reflectedOf(root) match {
        case array: rt.ReflectedArray => arrays.adopt(array)
        case null                     => pointerOf(ctx, root)
      }

    def read(): Unit = arrays.read()

    def fence(): Unit = arrays.fence()
  }

  def launch(ctx: rt.Context): Launch = new Launch(ctx)

  def pointerOf(ctx: rt.Context, root: Any): Long = reflectedOf(root) match {
    case array: rt.ReflectedArray => rt.ReflectedSet.address(ctx, array)
    case null =>
      root match {
        case b: Buffer[?] =>
          rt.Queue.ownerOf(b.backing) match {
            case null                        => 0L
            case owner if owner == ctx.queue => owner.devicePointer(b.backing)
            case owner =>
              throw IllegalStateException(
                s"Buffer is resident on ${owner.context} but launched on $ctx, leave the scope or launch on that context"
              )
          }
        case _ => 0L
      }
  }

  private def reflectedOf(root: Any): rt.ReflectedArray = root match {
    case b: Buffer[?]         => b.reflected
    case a: rt.ReflectedArray => a
    case _                    => null
  }
}
