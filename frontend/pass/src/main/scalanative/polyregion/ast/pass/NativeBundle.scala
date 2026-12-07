package polyregion.ast.pass

import polyregion.ast.{MsgPack, PackageLinker, ProgramLinker}
import polyregion.ast.PolyAST.{PolyPackageAbi, PolyPassAbi}
import polyregion.ast.PolyAST as p
import polyregion.ast.generated.PolyPackageWireSchema

import java.io.PrintWriter
import java.io.StringWriter
import scala.collection.mutable
import scala.scalanative.unsafe.*
import scala.scalanative.unsigned.*
import scala.scalanative.libc.stdlib
import scala.scalanative.runtime.{Intrinsics, RawPtr, RawSize, fromRawPtr}

@SuppressWarnings(Array("scalafix:DisableSyntax.var"))
object NativeBundle {

  @extern private object BoehmGC {
    def GC_gcollect_and_unmap(): Unit                     = extern
    def GC_allow_register_threads(): Unit                 = extern
    def GC_thread_is_registered(): CInt                   = extern
    def GC_get_stack_base(base: Ptr[Ptr[Byte]]): CInt     = extern
    def GC_register_my_thread(base: Ptr[Ptr[Byte]]): CInt = extern
    def GC_unregister_my_thread(): CInt                   = extern
  }

  @extern private object LibC {
    def free(p: RawPtr): Unit = extern
  }

  private val GCSuccess = 0

  private lazy val registrationAllowed: Unit = BoehmGC.GC_allow_register_threads()

  private val unregistrationFailed = IllegalStateException("PolyPass: GC_unregister_my_thread failed")

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private def register(): Option[String] = {
    val base = stackalloc[Ptr[Byte]](2)
    base(0) = null
    base(1) = null
    val stack = BoehmGC.GC_get_stack_base(base)
    if (stack != GCSuccess) Some(s"PolyPass: GC_get_stack_base failed with $stack")
    else {
      val registered = BoehmGC.GC_register_my_thread(base)
      if (registered != GCSuccess) Some(s"PolyPass: GC_register_my_thread failed with $registered") else None
    }
  }

  private inline def attached[A](inline failed: String => A)(inline body: => A): A = {
    registrationAllowed
    val owned = BoehmGC.GC_thread_is_registered() == 0
    (if (owned) register() else None) match {
      case Some(message) => failed(message)
      case None =>
        val result =
          try body
          catch {
            case thrown: Throwable =>
              if (owned) BoehmGC.GC_unregister_my_thread()
              throw thrown
          }
        if (owned && BoehmGC.GC_unregister_my_thread() != GCSuccess) throw unregistrationFailed
        result
    }
  }

  private val Plugin: PluginEntry = DefaultPlugin

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private var errorZone: Zone = null
  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private var errorCString: CString = null
  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private var packageErrorZone: Zone = null
  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private var packageErrorCString: CString = null
  private val nameZone                     = Zone.open()
  private val nameStrings: Array[CString] = {
    val arr = Array.ofDim[CString](Plugin.passNames.length)
    var i   = 0
    while (i < Plugin.passNames.length) {
      arr(i) = toCString(Plugin.passNames(i))(using nameZone)
      i += 1
    }
    arr
  }
  private val descrCache: mutable.HashMap[String, CString] = mutable.HashMap.empty

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private def setError(msg: String): Unit = {
    if (errorZone != null) errorZone.close()
    if (msg.isEmpty) { errorZone = null; errorCString = null }
    else {
      errorZone = Zone.open()
      errorCString = toCString(msg)(using errorZone)
    }
  }

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private def setPackageError(msg: String): Unit = {
    if (packageErrorZone != null) packageErrorZone.close()
    if (msg.isEmpty) { packageErrorZone = null; packageErrorCString = null }
    else {
      packageErrorZone = Zone.open()
      packageErrorCString = toCString(msg)(using packageErrorZone)
    }
  }

  @exported(PolyPassAbi.AbiVersion.Name)
  def abiVersion(): CUnsignedInt = PolyPassAbi.Version.toUInt

  @exported(PolyPassAbi.PassCount.Name)
  def passCount(): RawSize = Intrinsics.castIntToRawSize(nameStrings.length)

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  @exported(PolyPassAbi.PassName.Name)
  def passName(i: RawSize): CString = {
    val idx = Intrinsics.castRawSizeToInt(i)
    if (idx < 0 || idx >= nameStrings.length) null else nameStrings(idx)
  }

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  @exported(PolyPassAbi.PassDescr.Name)
  def passDescr(i: RawSize): CString = {
    val idx = Intrinsics.castRawSizeToInt(i)
    if (idx < 0 || idx >= nameStrings.length) null
    else
      attached { message =>
        setError(message); null
      }(
        Plugin.passDescr(Plugin.passNames(idx)) match {
          case None    => null
          case Some(d) => descrCache.getOrElseUpdate(d, toCString(d)(using nameZone))
        }
      )
  }

  @exported(PolyPassAbi.LastError.Name)
  def lastErrorPtr(): CString = errorCString

  @exported(PolyPassAbi.RunPasses.Name)
  def runPasses(steps: RawPtr, inPtr: RawPtr, inLen: RawSize, outPtr: RawPtr, outLen: RawPtr): CInt = attached {
    message =>
      setError(message); PolyPassAbi.Status.PipelineError
  }(
    runPassesAttached(
      fromRawPtr(steps),
      fromRawPtr(inPtr),
      Intrinsics.unsignedOf(inLen),
      fromRawPtr(outPtr),
      fromRawPtr(outLen)
    )
  )

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private def runPassesAttached(
      steps: Ptr[CString],
      inPtr: Ptr[Byte],
      inLen: CSize,
      outPtr: Ptr[Ptr[Byte]],
      outLen: Ptr[CSize]
  ): CInt =
    try {
      val collected = mutable.ArrayBuffer.empty[String]
      var k         = 0
      while ({ val s = !(steps + k); s != null }) {
        collected += fromCString(!(steps + k))
        k += 1
      }

      val inLenInt = inLen.toInt
      val inBytes  = Array.ofDim[Byte](inLenInt)
      var i        = 0
      while (i < inLenInt) {
        inBytes(i) = !(inPtr + i)
        i += 1
      }

      val outBytes = Plugin.runStepsMsgpack(collected.toVector, inBytes)

      if (copyToHeap(outBytes, outPtr, outLen) == null) {
        setError(s"PolyPass: malloc(${outBytes.length}) returned null")
        PolyPassAbi.Status.AllocFailed
      } else {
        setError("")
        PolyPassAbi.Status.Ok
      }
    } catch {
      case t: Throwable =>
        val sw = StringWriter()
        t.printStackTrace(PrintWriter(sw))
        setError(s"PolyPass: ${t.getClass.getName}: ${Option(t.getMessage).getOrElse("<no message>")}\n${sw.toString}")
        PolyPassAbi.Status.PipelineError
    }

  @exported(PolyPassAbi.Free.Name)
  def freeBuffer(p: RawPtr): Unit = release(p)

  private def release(p: RawPtr): Unit = LibC.free(p)

  private def readBytes(inPtr: Ptr[Byte], inLen: CSize): Array[Byte] = {
    val bytes = Array.ofDim[Byte](inLen.toInt)
    var i     = 0
    while (i < bytes.length) {
      bytes(i) = !(inPtr + i)
      i += 1
    }
    bytes
  }

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private def copyToHeap(bytes: Array[Byte], outPtr: Ptr[Ptr[Byte]], outLen: Ptr[CSize]): Ptr[Byte] = {
    @SuppressWarnings(Array("bonsai:as-instance-of"))
    val buffer = stdlib.malloc(bytes.length.toCSize).asInstanceOf[Ptr[Byte]]
    if (buffer != null) {
      var i = 0
      while (i < bytes.length) {
        !(buffer + i) = bytes(i)
        i += 1
      }
      !outPtr = buffer
      !outLen = bytes.length.toCSize
    }
    buffer
  }

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private def writeBytes(bytes: Array[Byte], outPtr: Ptr[Ptr[Byte]], outLen: Ptr[CSize]): CInt =
    if (copyToHeap(bytes, outPtr, outLen) == null) {
      setPackageError(s"PolyPackage: malloc(${bytes.length}) returned null")
      PolyPackageAbi.Status.AllocFailed
    } else {
      setPackageError("")
      PolyPackageAbi.Status.Ok
    }

  private def packageOperation[A: MsgPack.Codec, B: MsgPack.Codec](
      label: String,
      inPtr: RawPtr,
      inLen: RawSize,
      outPtr: RawPtr,
      outLen: RawPtr
  )(operation: A => Either[List[String], B]): CInt =
    attached(packageAttachFailed(_))(
      packageOperationAttached(
        label,
        fromRawPtr(inPtr),
        Intrinsics.unsignedOf(inLen),
        fromRawPtr(outPtr),
        fromRawPtr(outLen)
      )(operation)
    )

  private def packageOperationAttached[A: MsgPack.Codec, B: MsgPack.Codec](
      label: String,
      inPtr: Ptr[Byte],
      inLen: CSize,
      outPtr: Ptr[Ptr[Byte]],
      outLen: Ptr[CSize]
  )(operation: A => Either[List[String], B]): CInt = {
    val status: CInt =
      try
        MsgPack.decode[MsgPack.Versioned[A]](readBytes(inPtr, inLen)) match {
          case Left(error) =>
            setPackageError(s"PolyPackage $label: cannot decode request: ${error.getMessage}")
            PolyPackageAbi.Status.Invalid
          case Right(envelope) if envelope.hash != PolyPackageWireSchema.Hash =>
            setPackageError(
              s"PolyPackage $label: package-service wire hash differs: expected ${PolyPackageWireSchema.Hash}, got ${envelope.hash}"
            )
            PolyPackageAbi.Status.AbiMismatch
          case Right(envelope) =>
            val request = envelope.t
            operation(request) match {
              case Left(errors) =>
                setPackageError(s"PolyPackage $label: ${errors.mkString("\n")}")
                PolyPackageAbi.Status.Invalid
              case Right(result) =>
                writeBytes(MsgPack.encode(MsgPack.Versioned(PolyPackageWireSchema.Hash, result)), outPtr, outLen)
            }
        }
      catch {
        case error: Throwable =>
          val sw = StringWriter()
          error.printStackTrace(PrintWriter(sw))
          setPackageError(
            s"PolyPackage $label: ${error.getClass.getName}: ${Option(error.getMessage).getOrElse("<no message>")}\n${sw.toString}"
          )
          PolyPackageAbi.Status.Invalid
      }
    releaseHeap()
    status
  }

  private def packageAttachFailed(message: String): CInt = {
    setPackageError(message)
    PolyPackageAbi.Status.Invalid
  }

  private def releaseHeap(): Unit = BoehmGC.GC_gcollect_and_unmap()

  @exported(PolyPackageAbi.AbiVersion.Name)
  def packageAbiVersion(): CUnsignedInt = PolyPackageAbi.Version.toUInt

  @exported(PolyPackageAbi.LinkPackage.Name)
  def linkPackage(inPtr: RawPtr, inLen: RawSize, outPtr: RawPtr, outLen: RawPtr): CInt =
    packageOperation[p.Package.LinkRequest, p.Package]("link package", inPtr, inLen, outPtr, outLen)(
      PackageLinker.link(_)
    )

  @exported(PolyPackageAbi.LinkProgram.Name)
  def linkProgram(inPtr: RawPtr, inLen: RawSize, outPtr: RawPtr, outLen: RawPtr): CInt =
    packageOperation[p.Program.LinkRequest, p.Program]("link program", inPtr, inLen, outPtr, outLen)(
      ProgramLinker.link(_)
    )

  @exported(PolyPackageAbi.SelectImplementations.Name)
  def selectImplementations(inPtr: RawPtr, inLen: RawSize, outPtr: RawPtr, outLen: RawPtr): CInt =
    packageOperation[p.Program.LinkRequest, p.Program]("select implementations", inPtr, inLen, outPtr, outLen)(
      ProgramLinker.select(_)
    )

  @exported(PolyPackageAbi.LastError.Name)
  def packageLastErrorPtr(): CString = packageErrorCString

  @exported(PolyPackageAbi.Free.Name)
  def freePackageBuffer(p: RawPtr): Unit = release(p)
}
