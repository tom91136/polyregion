package polyregion.ast.pass

import polyregion.ast.{MsgPack, PackageLinker, ProgramLinker}
import polyregion.ast.PolyAST.{PolyPackageAbi, PolyPassAbi}
import polyregion.ast.PolyAST as p
import polyregion.ast.generated.PolyPackageWireSchema

import scala.scalajs.js
import scala.scalajs.js.annotation.JSExportTopLevel
import scala.scalajs.js.typedarray.Uint8Array

object JsBundle {

  private val Plugin: PluginEntry = DefaultPlugin

  @JSExportTopLevel(PolyPassAbi.AbiVersion.Name)
  def abiVersion(): Int = PolyPassAbi.Version

  @JSExportTopLevel(PolyPassAbi.PassCount.Name)
  def passCount(): Int = Plugin.passNames.length

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  @JSExportTopLevel(PolyPassAbi.PassName.Name)
  def passName(i: Int): String =
    if (i < 0 || i >= Plugin.passNames.length) null else Plugin.passNames(i)

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  @JSExportTopLevel(PolyPassAbi.PassDescr.Name)
  def passDescr(i: Int): String =
    if (i < 0 || i >= Plugin.passNames.length) null
    else Plugin.passDescr(Plugin.passNames(i)).orNull

  @JSExportTopLevel(PolyPassAbi.RunPasses.Name)
  def runPasses(steps: js.Array[String], bytes: Uint8Array): Uint8Array = {
    val inBytes  = JsBytes.toArray(bytes)
    val outBytes = Plugin.runStepsMsgpack(steps.toVector, inBytes)
    JsBytes.fromArray(outBytes)
  }

  private def packageOperation[A: MsgPack.Codec, B: MsgPack.Codec](
      label: String,
      bytes: Uint8Array
  )(operation: A => Either[List[String], B]): Uint8Array =
    MsgPack.decode[MsgPack.Versioned[A]](JsBytes.toArray(bytes)) match {
      case Left(error) =>
        throw js.JavaScriptException(s"PolyPackage $label: cannot decode request: ${error.getMessage}")
      case Right(envelope) if envelope.hash != PolyPackageWireSchema.Hash =>
        throw js.JavaScriptException(
          s"PolyPackage $label: package-service wire hash differs: expected ${PolyPackageWireSchema.Hash}, got ${envelope.hash}"
        )
      case Right(envelope) =>
        operation(envelope.t) match {
          case Left(errors) => throw js.JavaScriptException(s"PolyPackage $label: ${errors.mkString("\n")}")
          case Right(result) =>
            JsBytes.fromArray(MsgPack.encode(MsgPack.Versioned(PolyPackageWireSchema.Hash, result)))
        }
    }

  @JSExportTopLevel(PolyPackageAbi.AbiVersion.Name)
  def packageAbiVersion(): Int = PolyPackageAbi.Version

  @JSExportTopLevel(PolyPackageAbi.LinkPackage.Name)
  def linkPackage(bytes: Uint8Array): Uint8Array =
    packageOperation[p.Package.LinkRequest, p.Package]("link package", bytes)(PackageLinker.link(_))

  @JSExportTopLevel(PolyPackageAbi.LinkProgram.Name)
  def linkProgram(bytes: Uint8Array): Uint8Array =
    packageOperation[p.Program.LinkRequest, p.Program]("link program", bytes)(ProgramLinker.link(_))

  @JSExportTopLevel(PolyPackageAbi.SelectImplementations.Name)
  def selectImplementations(bytes: Uint8Array): Uint8Array =
    packageOperation[p.Program.LinkRequest, p.Program]("select implementations", bytes)(ProgramLinker.select(_))

  private object JsBytes {
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def toArray(bytes: Uint8Array): Array[Byte] = {
      val out = Array.ofDim[Byte](bytes.length)
      var i   = 0
      while (i < bytes.length) {
        out(i) = bytes(i).toByte
        i += 1
      }
      out
    }

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def fromArray(bytes: Array[Byte]): Uint8Array = {
      val out = Uint8Array(bytes.length)
      var i   = 0
      while (i < bytes.length) {
        out(i) = (bytes(i).toInt & 0xff).toShort
        i += 1
      }
      out
    }
  }
}
