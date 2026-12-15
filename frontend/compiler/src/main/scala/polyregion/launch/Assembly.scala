package polyregion.launch

import cats.syntax.all.*
import polyregion.ast.ScalarTypes.JvmPrim
import polyregion.ast.generated.PolyPackageWireSchema
import polyregion.ast.{MsgPack, PolyAST as p, *}
import polyregion.bytecode.CodecEmitter
import polyregion.intrinsic.IntrinsicTable
import polyregion.javalang.LaunchDescriptor
import polyregion.javalang.LaunchDescriptor.Source
import polyregion.jvm.compiler.Target
import polyregion.jvm.marshal.TypeLayout
import polyregion.jvm.runtime.{LaunchBundle, ModuleImage}

import java.nio.file.{Files, Path, Paths}
import java.security.MessageDigest
import scala.jdk.CollectionConverters.*

object Assembly {

  object Identity {
    val Core: Result[Identity] = parse(polyregion.ast.Core.identity("for_each"))

    def parse(text: String): Result[Identity] = text.split(":", 2) match {
      case Array(packageName, declaration) => Identity(packageName, declaration).success
      case _                               => s"malformed launch identity `$text`".fail
    }
  }

  case class Identity(packageName: String, declaration: String)

  @SuppressWarnings(Array("scalafix:MutableExposure.exposed-mutable"))
  case class Linked(program: String, encoded: Array[Byte], bundle: p.Compile.Bundle)

  @SuppressWarnings(Array("scalafix:MutableExposure.exposed-mutable"))
  case class Assembled(descriptor: LaunchDescriptor, binary: Array[Byte], codecs: List[CodecEmitter.Emitted])

  def normalise(s: String): String = s.map(c => if (c.isLetterOrDigit || c == '_') c else '_')

  def entryNameOf(fqcn: String): String = normalise(fqcn.substring(fqcn.lastIndexOf('.') + 1))

  def storedEntryNameOf(owner: String, method: String, bytes: Array[Byte]): String =
    normalise(s"${owner}_$method") + "_" + fingerprint(bytes)

  def fingerprint(bytes: Array[Byte]): String =
    MessageDigest.getInstance("SHA-256").digest(bytes).take(8).map(b => f"${b & 0xff}%02x").mkString

  def ofRegion(
      options: CompileOptions,
      fqcn: String,
      region: LoweredCallable[Source],
      sourceFile: String
  ): Result[Assembly] =
    Identity.Core.map(core =>
      Assembly(options, fqcn, core, List(Operand.Literal(1), Operand.Callable(region)), None, region.result, sourceFile)
    )

  private def importRoot(entryName: String, declaration: String, args: List[p.Type], rtn: p.Type): p.Function =
    p.Function(
      p.FunctionDecl(
        p.Sym(entryName),
        Nil,
        None,
        args.zipWithIndex.map((tpe, index) => p.Arg(p.Named(s"arg$index", tpe))),
        Nil,
        Nil,
        rtn,
        p.Function.Affinity.Host
      ),
      Nil,
      p.Function.Visibility.Exported,
      p.Function.FpMode.Relaxed,
      p.CallConvention.RegularCall,
      Some(p.Sym(declaration))
    )

  private def requestOf(
      entryName: String,
      identity: Identity,
      operands: List[Operand[Any]],
      result: Option[JvmPrim]
  ): p.Program.LinkRequest = {
    val callables = operands.flatMap(_.callable)
    val root =
      importRoot(entryName, identity.declaration, operands.map(_.tpe), result.fold(p.Type.Unit0: p.Type)(_.tpe))
    val functions = IntrinsicTable.dedupe(root :: callables.flatMap(c => c.function :: c.dependencies))
    val defs      = (callables.flatMap(_.environment).map(_.definition) ++ callables.flatMap(_.defs)).distinct
    val sizes     = operands.flatMap(_.typeSize) ++ result.map(prim => p.Program.TypeSize(prim.tpe, prim.size))
    p.Program.LinkRequest(Nil, p.Program(None, functions, defs), Nil, sizes.distinct)
  }

  def link(
      options: CompileOptions,
      entryName: String,
      identity: Identity,
      operands: List[Operand[Any]],
      result: Option[JvmPrim]
  ): Result[List[Linked]] = {
    val request = requestOf(entryName, identity, operands, result)
    for {
      encoded <- Either.catchNonFatal(MsgPack.encode(MsgPack.Versioned(PolyPackageWireSchema.Hash, request)))
      _ = dump(entryName, "polyast.txt", request.consumer.repr.getBytes)
      _ = dump(entryName, "polyast.msgpack", encoded)
      raw <- StructLayouts.withCompiler(compiler =>
        Either.catchNonFatal(
          compiler.compileInterface(
            identity.packageName,
            options.roots,
            identity.declaration,
            entryName,
            encoded,
            options.capabilityList,
            options.targetList,
            options.opt,
            0
          )
        )
      )
      bundles <- raw.toList.traverse(bytes =>
        MsgPack.decode[MsgPack.Versioned[p.Compile.Bundle]](bytes).map(versioned => bytes -> versioned.t)
      )
      usable = bundles.filter(_._2.unfit.isEmpty)
      _ <-
        if (usable.isEmpty)
          s"`${identity.declaration}` cannot be linked for the configured targets: ${bundles.flatMap(_._2.unfit).distinct.mkString("; ")}".fail
        else ().success
    } yield usable.zipWithIndex.map { case ((bytes, bundle), index) => Linked(s"$entryName@g$index", bytes, bundle) }
  }

  def assemble(a: Assembly): Result[Assembled] = {
    val entryName = entryNameOf(a.fqcn)
    val callables = a.operands.flatMap(_.callable)
    val codecs    = callables.flatMap(_.codecs)
    link(a.options, entryName, a.identity, a.operands, a.result).map { linked =>
      val binary = LaunchBundle.encodeAll(linked.map { case Linked(program, _, bundle) =>
        val images = bundle.remoteModules.map(m =>
          ModuleImage(m.moduleName, Target.of(m.target.toByte), m.features.toArray, m.image.toArray)
        )
        LaunchBundle.of(program, bundle.hostObject.toArray, images.toArray)
      }.asJava)
      dump(entryName, "module.bin", binary)
      Assembled(
        LaunchDescriptor(
          entryName,
          a.operands.map(_.argument).asJava,
          a.result.map(LoweredCallable.hostPrim(_)).orNull,
          a.regionResult.map(LoweredCallable.hostPrim(_)).orNull,
          TypeLayout.encodeAll(callables.flatMap(_.layouts).asJava),
          codecs.map(_.fqcn).asJava
        ),
        binary,
        codecs
      )
    }
  }

  private val dumpDir: Option[Path] =
    sys.env.get(Env.PolyregionAstDump).filter(_.nonEmpty).map(Paths.get(_))

  private def dump(entryName: String, file: String, bytes: Array[Byte]): Unit =
    dumpDir.foreach { root =>
      val dir = root.resolve(normalise(entryName))
      Files.createDirectories(dir)
      Files.write(dir.resolve(file), bytes)
    }
}

case class Assembly(
    options: CompileOptions,
    fqcn: String,
    identity: Assembly.Identity,
    operands: List[Operand[Source]],
    result: Option[JvmPrim],
    regionResult: Option[JvmPrim],
    sourceFile: String
)
