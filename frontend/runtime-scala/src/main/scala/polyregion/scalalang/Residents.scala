package polyregion.scalalang

import polyregion.jvm.runtime as rt
import polyregion.jvm.twin.Marshal

object Residents {

  final class Launch(ctx: rt.Context) {
    private val arrays = new java.util.LinkedHashMap[java.lang.Long, rt.ReflectedArray]()

    val residentPointer: Marshal.ResidentPointer = (root: AnyRef) =>
      reflectedOf(root) match {
        case array: rt.ReflectedArray =>
          val key     = java.lang.Long.valueOf(array.address())
          val address = key.longValue()
          if (!arrays.containsKey(key)) {
            array.requireContext(ctx)
            ctx.prepareHost(address, array.bytes())
            arrays.put(key, array)
          }
          address
        case null => pointerOf(ctx, root)
      }

    def read(): Unit = arrays.values().forEach(array => ctx.readHost(array.address()))

    def fence(): Unit = arrays.values().forEach(array => rt.HostArray.reachable(array))
  }

  def launch(ctx: rt.Context): Launch = new Launch(ctx)

  def pointerOf(ctx: rt.Context, root: Any): Long = reflectedOf(root) match {
    case array: rt.ReflectedArray =>
      array.requireContext(ctx)
      array.address()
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
