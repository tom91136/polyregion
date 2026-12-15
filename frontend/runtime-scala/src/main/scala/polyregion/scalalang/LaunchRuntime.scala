package polyregion.scalalang

import polyregion.ast.{MsgPack, PolyAST as p}
import polyregion.jvm.{Binary, Prim}
import polyregion.jvm.compiler.Target
import polyregion.jvm.runtime as rt
import polyregion.jvm.marshal.{Codecs, Marshal}

import java.math.BigInteger
import java.nio.{ByteBuffer, ByteOrder}
import java.util.concurrent.ConcurrentHashMap

object LaunchRuntime {

  @SuppressWarnings(Array("scalafix:DisableSyntax.var", "scalafix:NoPackagePrivate.package-private"))
  private[polyregion] var afterPack: () => Unit = () => ()

  sealed trait Arg {
    def address: Long
    def reflected: List[rt.ReflectedArray] = Nil
  }

  case class Cell(prim: Prim, buffer: ByteBuffer, address: Long) extends Arg {
    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    def read: Any = prim.get(buffer, 0)
  }

  private case class Pointer(address: Long) extends Arg

  private case class Reflected(array: rt.ReflectedArray) extends Arg {
    def address: Long                               = array.address()
    override def reflected: List[rt.ReflectedArray] = List(array)
  }

  private case class Captures(address: Long, arrays: List[rt.ReflectedArray]) extends Arg {
    override def reflected: List[rt.ReflectedArray] = arrays
  }

  def bundle(program: String, bundle: Array[String], hostOnly: Boolean): rt.LaunchBundle = {
    lazy val decoded: p.Compile.Bundle =
      MsgPack.decode[MsgPack.Versioned[p.Compile.Bundle]](Binary.decode(bundle)) match {
        case Left(error)      => throw error
        case Right(versioned) => versioned.t
      }

    lazy val modules: Array[rt.ModuleImage] = decoded.remoteModules.map { module =>
      rt.ModuleImage(
        module.moduleName,
        Target.of(module.target.toByte),
        module.features.toArray,
        module.image.toArray
      )
    }.toArray

    rt.LaunchBundle(program, () => decoded.hostObject.toArray, () => modules, hostOnly)
  }

  class Site(val entry: String, bundles: Array[rt.LaunchBundle], layouts: String) {

    val codecs: Codecs = Codecs.decode(layouts)

    def select(ctx: rt.Context): rt.LaunchBundle = rt.LaunchBundle.select(entry, bundles, ctx)
  }

  private val sites = ConcurrentHashMap[String, Site]()

  def marshal(site: Site, ctx: rt.Context): Marshal =
    Marshal.inPlace(ctx, site.codecs, Platforms.directBufferFromPointer(_, _))

  private def cell(m: Marshal, prim: Prim)(write: ByteBuffer => Unit): Cell = {
    val buffer = Marshal.allocate(prim.size)
    write(buffer)
    Cell(prim, buffer, m.stage(buffer))
  }

  @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
  def scalar(m: Marshal, code: Char, x: Any): Arg = {
    val prim = Prim.of(code)
    cell(m, prim)(prim.put(_, 0, x))
  }

  def cell(m: Marshal, code: Char): Cell = cell(m, Prim.of(code))(_ => ())

  def array(m: Marshal, xs: Array[?]): Arg = Pointer(m.array(xs))

  def reflected(xs: rt.ReflectedArray): Arg = Reflected(xs)

  class EnvironmentBuilder(marshal: Marshal, size: Int) {
    private val buffer = Marshal.allocate(size)
    @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
    def scalar(offset: Int, code: Char, x: Any): EnvironmentBuilder = { Prim.of(code).put(buffer, offset, x); this }
    def array(offset: Int, xs: Array[?]): EnvironmentBuilder = { buffer.putLong(offset, marshal.array(xs)); this }
    private val reflectedArrays                              = List.newBuilder[rt.ReflectedArray]
    def reflected(offset: Int, xs: rt.ReflectedArray): EnvironmentBuilder = {
      buffer.putLong(offset, xs.address())
      reflectedArrays += xs
      this
    }
    def done: Arg = {
      val arrays = reflectedArrays.result()
      if (arrays.isEmpty) Pointer(marshal.stage(buffer))
      else Captures(marshal.stage(buffer), arrays)
    }
  }

  def environment(m: Marshal, size: Int): EnvironmentBuilder = EnvironmentBuilder(m, size)

  def site(entry: String, bundles: Array[rt.LaunchBundle], layouts: String): Site =
    sites.computeIfAbsent(entry, _ => Site(entry, bundles, layouts))

  def scratch(dim: rt.Dim3, fnValues: ByteBuffer, offsets: Array[Int], strides: Array[Long]): Array[ByteBuffer] = {
    if (dim.x == 0 || dim.y == 0 || dim.z == 0)
      throw IllegalArgumentException("arena scratch needs a non-empty launch range")
    val items = BigInteger
      .valueOf(dim.x)
      .multiply(BigInteger.valueOf(dim.y))
      .multiply(BigInteger.valueOf(dim.z))
    val scratchBytes = items.multiply(BigInteger.valueOf(strides.sum))
    if (scratchBytes.bitLength > 31)
      throw IllegalArgumentException(s"arena scratch needs $scratchBytes bytes for $items items")
    val buffers = strides.map { stride =>
      ByteBuffer.allocateDirect(items.multiply(BigInteger.valueOf(stride)).intValue).order(ByteOrder.nativeOrder)
    }
    offsets.zip(buffers).foreach { (offset, buffer) =>
      rt.Context.recordHost(buffer)
      fnValues.putLong(offset, rt.Context.addressOf(buffer))
    }
    buffers
  }

  def releaseScratch(ctx: rt.Context, buffers: Array[ByteBuffer]): Unit = {
    rt.Context.reachable(buffers)
    buffers.foreach(ctx.releaseHost(_))
  }

  def invoke(ctx: rt.Context, site: Site, marshal: Marshal, args: Array[Arg]): Unit = {
    val bundle = site.select(ctx)
    bundle.load()
    val reflected = rt.ReflectedSet(ctx)
    args.flatMap(_.reflected).foreach(reflected.add(_))
    reflected.prepare()
    try {
      val types = Array.fill[Byte](args.length)(rt.Type.PTR.value)
      val data  = ByteBuffer.allocate(8 * args.length).order(ByteOrder.nativeOrder)
      args.foreach(arg => data.putLong(arg.address))
      afterPack()
      bundle.call(ctx, site.entry, types, data.array)
      marshal.settle()
      reflected.read()
    } finally reflected.fence()
  }
}
