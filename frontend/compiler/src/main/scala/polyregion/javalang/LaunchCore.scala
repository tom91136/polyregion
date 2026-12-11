package polyregion.javalang

import cats.syntax.all.*
import polyregion.ast.generated.PolyPackageWireSchema
import polyregion.ast.pass.{Devirtualise, PluginEntry, WriteSetAnalysis}
import polyregion.ast.Traversal.*
import polyregion.ast.{CodeGen, MsgPack, PolyAST as p, *}
import polyregion.intrinsic.IntrinsicTable
import polyregion.jvm.compiler as ct
import polyregion.jvm.twin.Layout
import polyregion.scalalang.LaunchConfig

import java.io.{ByteArrayOutputStream, DataOutputStream}
import java.nio.file.{Files, Path, Paths}
import javax.lang.model.`type`.TypeKind
import scala.jdk.CollectionConverters.*

// everything a launch needs once its callables are lowered; nothing here may touch javac internals, the run-time path loads it too
object LaunchCore {

  val CoreIdentity: String = "polyregion.core:polyregion.core.for_each"

  case class Prim(code: Char, tpe: p.Type, size: Int)

  val Prims: Map[TypeKind, Prim] = Map(
    TypeKind.INT     -> Prim('I', p.Type.IntS32, 4),
    TypeKind.LONG    -> Prim('J', p.Type.IntS64, 8),
    TypeKind.FLOAT   -> Prim('F', p.Type.Float32, 4),
    TypeKind.DOUBLE  -> Prim('D', p.Type.Float64, 8),
    TypeKind.SHORT   -> Prim('S', p.Type.IntS16, 2),
    TypeKind.BYTE    -> Prim('B', p.Type.IntS8, 1),
    TypeKind.CHAR    -> Prim('C', p.Type.IntU16, 2),
    TypeKind.BOOLEAN -> Prim('Z', p.Type.Bool1, 1)
  )

  val PrimOfType: Map[p.Type, Prim] = Prims.values.map(prim => prim.tpe -> prim).toMap

  def normalise(s: String): String = s.map(c => if (c.isLetterOrDigit || c == '_') c else '_')

  def entryNameOf(fqcn: String): String = normalise(fqcn.substring(fqcn.lastIndexOf('.') + 1))

  class Inexpressible(message: String) extends Exception(message)

  def inexpressible(message: String): Result[Nothing] = Left(Inexpressible(message))

  def returnTypeError(tpe: p.Type): String = tpe match {
    case p.Type.Ptr(_, _) => s"result of type `${tpe.repr}` escapes the region"
    case _                => s"result of type `${tpe.repr}` cannot be returned from the region"
  }

  enum Mode {
    case Site
    case Region
    case Helper
  }

  case class Callable(
      function: p.Function,
      dependencies: List[p.Function],
      environment: Option[Environment],
      defs: List[p.StructDef],
      result: Char,
      layouts: List[Layout],
      twins: List[TwinEmitter.Emitted]
  )

  case class Field(offset: Int, kind: Char, source: String)

  object Identity {
    def parse(text: String): Result[Identity] = text.split(":", 2) match {
      case Array(packageName, declaration) => Identity(packageName, declaration).success
      case _                               => s"malformed launch identity `$text`".fail
    }
  }

  case class Identity(packageName: String, declaration: String)

  case class Twinned(layouts: List[Layout], twins: List[TwinEmitter.Emitted])

  case class EnvField(named: p.Named, kind: Char, source: String)

  case class Param(arg: p.Arg, index: Int)

  case class Split(envFields: List[EnvField], params: List[Param])

  @SuppressWarnings(Array("scalafix:MutableExposure.exposed-mutable"))
  case class Assembled(descriptor: String, binary: Array[Byte], twins: List[TwinEmitter.Emitted])

  case class Environment(definition: p.StructDef, size: Int, fields: List[Field])

  def agreedLayout(definition: p.StructDef, layouts: List[(String, ct.Layout)]): Result[ct.Layout] = {
    val shape = (layout: ct.Layout) =>
      (layout.sizeInBytes, layout.alignment, layout.members.map(m => (m.name, m.offsetInBytes, m.sizeInBytes)).toList)
    if (layouts.map(entry => shape(entry._2)).distinct.size == 1) layouts.head._2.success
    else s"the layout of `${definition.name.repr}` differs between the targets ${layouts.map(_._1).mkString(", ")}".fail
  }

  private def layoutOf(
      definition: p.StructDef,
      others: List[p.StructDef],
      config: LaunchConfig
  ): Result[ct.Layout] =
    Offloader.withCompiler { compiler =>
      for {
        encoded <- Either.catchNonFatal(MsgPack.encode(CodeGen.structDefsVersioned(others :+ definition)))
        layouts <- (LaunchConfig.Default.targets ::: config.targets).distinct.traverse { target =>
          Either.catchNonFatal(
            s"${target.name}@${target.arch}" ->
              compiler
                .layoutOf(encoded, ct.Options.of(compiler.targetByName(target.name), target.arch))
                .find(_.name == definition.name.repr)
                .get
          )
        }
        agreed <- agreedLayout(definition, layouts)
      } yield agreed
    }

  private def stored(named: p.Named): p.Named = named.tpe match {
    case p.Type.Ptr(referent @ p.Type.Struct(_, _), p.Type.Space.Private) =>
      named.copy(tpe = p.Type.Ptr(referent, p.Type.Space.Global))
    case _ => named
  }

  @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
  def candidatesOf(resolved: BytecodeResolver.Resolved): (Map[p.Sym, Int], Map[p.Sym, List[Devirtualise.Candidate]]) = {
    val tags = Devirtualise.tagsOf(resolved.dispatch.values.flatten.map(_.cls))
    val candidates = resolved.dispatch.view.mapValues { arms =>
      arms.map(a => Devirtualise.Candidate(p.Type.Struct(a.cls, Nil), a.impl, tags(a.cls), Some(a.args)))
    }.toMap
    (tags, candidates)
  }

  def uniquelyNamed(program: p.Program): p.Program = {
    val unique = withUniqueNames(program.entry.toList ::: program.functions)
    program.copy(
      entry = unique.headOption.filter(_ => program.entry.isDefined),
      functions = unique.drop(program.entry.toList.size)
    )
  }

  private def withUniqueNames(functions: List[p.Function]): List[p.Function] = {
    val overloaded = functions.groupBy(_.name).filter(_._2.map(_.decl).distinct.sizeIs > 1)
    if (overloaded.isEmpty) functions
    else {
      val renamed = overloaded.map { (name, group) =>
        name -> group.distinctBy(_.decl).zipWithIndex.map((fn, i) => fn.decl -> (name :+ s"$$$i"))
      }
      def choose(name: p.Sym, args: List[p.Type], rtn: p.Type): p.Sym = {
        val candidates = overloaded(name).distinctBy(_.decl)
        val arity      = args.size
        val found = candidates
          .find(fn => fn.args.map(_.named.tpe) == args && fn.rtn == rtn)
          .orElse(candidates.find(fn => fn.args.sizeIs == arity && fn.rtn == rtn))
          .getOrElse(candidates.head)
        renamed(name).find(_._1 == found.decl).get._2
      }
      functions.map { fn =>
        val rewritten = fn.modifyAll[p.Expr] {
          case invoke @ p.Expr.Invoke(p.Type.FnRef(name), _, _, args, rtn) if overloaded.contains(name) =>
            invoke.copy(callee = p.Type.FnRef(choose(name, args.map(_.tpe), rtn)))
          case other => other
        }
        if (overloaded.contains(fn.name))
          rewritten.modifyDecl(_.copy(name = renamed(fn.name).find(_._1 == fn.decl).get._2))
        else rewritten
      }
    }
  }

  def callableOf(
      config: LaunchConfig,
      entryName: String,
      index: Int,
      symbol: String,
      mode: Mode,
      entry: p.Function,
      program: p.Program,
      resultCode: Char,
      twinned: Twinned,
      split: Split,
      results: List[p.Arg]
  ): Result[Callable] =
    for {
      receiver = entry.decl.receiver.map(r => EnvField(r.named, 'a', "0")).toList
      fields   = receiver ++ split.envFields ++ results.map(arg => EnvField(arg.named, 'r', "0"))
      definition = Option.when(fields.nonEmpty)(
        p.StructDef(p.Sym(s"${entryName}_env$index"), Nil, fields.map(f => stored(f.named)), Nil)
      )
      self = definition.map(d =>
        p.Named(p.Conventions.EnvCapture, p.Type.Ptr(p.Type.Struct(d.name, Nil), p.Type.Space.Global))
      )
      loads = self.toList.flatMap { s =>
        fields.map { case EnvField(named, _, _) =>
          val steps = List(p.PathStep.Deref, p.PathStep.Field(named.symbol))
          val field = p.Term.Select(s, steps, stored(named).tpe)
          p.Stmt.Var(
            named,
            Some(named.tpe match {
              case p.Type.Ptr(referent @ p.Type.Struct(_, _), p.Type.Space.Private) =>
                p.Expr.RefTo(
                  p.Term.Select(s, steps :+ p.PathStep.Deref, referent),
                  None,
                  referent,
                  p.Type.Space.Private,
                  p.Region.Rooted(s)
                )
              case _ => p.Expr.Alias(field)
            })
          )
        }
      }
      callable = entry.copy(
        decl = entry.decl.copy(
          name = p.Sym(symbol),
          receiver = self.map(p.Arg(_)),
          args = mode match {
            case Mode.Region => List(p.Arg(p.Named("#i", p.Type.IntS64)))
            case _           => split.params.sortBy(_.index).map(_.arg)
          },
          termCaptures = Nil,
          affinity = p.Function.Affinity.Host
        ),
        body = loads ::: entry.body,
        visibility = p.Function.Visibility.Internal,
        convention = p.CallConvention.RegularCall
      )
      environment <- definition match {
        case None => Option.empty[Environment].success
        case Some(d) =>
          val analysed = WriteSetAnalysis()(
            p.Program(Some(callable), program.functions, (d :: program.defs).distinctBy(_.name)),
            PluginEntry.defaultLog
          )
          val env = analysed.defs.find(_.name == d.name).getOrElse(d)
          layoutOf(env, program.defs, config).map { layout =>
            val offsets = layout.members.map(m => m.name -> m.offsetInBytes.toInt).toMap
            Some(
              Environment(
                env,
                layout.sizeInBytes.toInt,
                fields.map(f => Field(offsets(f.named.symbol), f.kind, f.source))
              )
            )
          }
      }
    } yield Callable(
      callable,
      program.functions,
      environment,
      program.defs,
      resultCode,
      twinned.layouts,
      twinned.twins
    )

  def importRoot(entryName: String, declaration: p.Sym, args: List[p.Type], rtn: p.Type): p.Function =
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
      Some(declaration)
    )

  def compileBundles(
      identity: Identity,
      entryName: String,
      request: Array[Byte],
      config: LaunchConfig
  ): Result[List[(String, p.Compile.Bundle)]] =
    Offloader.withCompiler { compiler =>
      for {
        raw <- Either.catchNonFatal(
          compiler.compileInterface(
            identity.packageName,
            config.roots,
            identity.declaration,
            entryName,
            request,
            config.capabilityList,
            config.targetList,
            config.opt,
            0
          )
        )
        bundles <- raw.toList.traverse(bytes => MsgPack.decode[MsgPack.Versioned[p.Compile.Bundle]](bytes).map(_.t))
        usable = bundles.filter(_.unfit.isEmpty)
        _ <-
          if (usable.isEmpty)
            s"`${identity.declaration}` cannot be linked for the configured targets: ${bundles.flatMap(_.unfit).distinct.mkString("; ")}".fail
          else ().success
      } yield usable.zipWithIndex.map((bundle, group) => (s"$entryName@g$group", bundle))
    }

  def encodeGroups(groups: List[(String, p.Compile.Bundle)]): Array[Byte] = {
    val bytes = ByteArrayOutputStream()
    val out   = DataOutputStream(bytes)
    out.writeInt(groups.size)
    groups.foreach { (program, bundle) =>
      out.writeUTF(program)
      out.writeInt(bundle.hostObject.size)
      out.write(bundle.hostObject.toArray)
      out.writeInt(bundle.remoteModules.size)
      bundle.remoteModules.foreach { module =>
        out.writeUTF(module.moduleName)
        out.writeByte(module.target)
        out.writeInt(module.features.size)
        module.features.foreach(out.writeUTF(_))
        out.writeInt(module.image.size)
        out.write(module.image.toArray)
      }
    }
    out.flush()
    bytes.toByteArray
  }

  private val dumpDir: Option[Path] =
    sys.env.get(Env.PolyregionAstDump).filter(_.nonEmpty).map(Paths.get(_))

  private def dumpAssembly(
      name: String,
      request: p.Program.LinkRequest,
      encoded: Array[Byte],
      binary: Array[Byte]
  ): Unit =
    dumpDir.foreach { root =>
      val dir = root.resolve(normalise(name))
      Files.createDirectories(dir)
      Files.writeString(dir.resolve("polyast.txt"), request.consumer.repr)
      Files.write(dir.resolve("polyast.msgpack"), encoded)
      Files.write(dir.resolve("module.bin"), binary)
    }

  def specOf(environment: Option[Environment]): String =
    environment.fold("C0:") { e =>
      s"C${e.size}:${e.fields.map(f => s"${f.offset}${f.kind}${f.source}").mkString(",")}"
    }

  def callableType(callable: Callable): p.Type = callable.environment match {
    case None              => p.Type.FnRef(callable.function.name)
    case Some(environment) => p.Type.Struct(environment.definition.name, Nil)
  }

  case class Assembly(
      config: LaunchConfig,
      fqcn: String,
      identity: Identity,
      rtn: p.Type,
      rtnCode: Char,
      argumentTypes: List[p.Type],
      argumentSizes: List[p.Program.TypeSize],
      specs: List[String],
      callables: List[Callable],
      regionResult: Char,
      sourceFile: String
  )

  def regionAssembly(config: LaunchConfig, fqcn: String, callable: Callable, sourceFile: String): Result[Assembly] =
    Identity.parse(CoreIdentity).map { core =>
      Assembly(
        config,
        fqcn,
        core,
        p.Type.Unit0,
        'V',
        List(p.Type.IntS64, callableType(callable)),
        List(p.Program.TypeSize(p.Type.IntS64, 8)),
        List("LJ1", specOf(callable.environment)),
        List(callable),
        callable.result,
        sourceFile
      )
    }

  def assemble(a: Assembly, parent: Class[?]): Result[Offloader.Executable] =
    assembleParts(a).flatMap(assembled =>
      Offloader
        .emitClass(a.fqcn, assembled.binary, assembled.descriptor, parent, a.sourceFile)
        .map(Offloader.Executable(a.fqcn, _, assembled.twins))
    )

  def assembleParts(a: Assembly): Result[Assembled] = {
    val entryName    = entryNameOf(a.fqcn)
    val environments = a.callables.flatMap(_.environment)
    val typeSizes = environments.map(e => p.Program.TypeSize(p.Type.Struct(e.definition.name, Nil), e.size)) ++
      a.argumentSizes ++ PrimOfType.get(a.rtn).map(prim => p.Program.TypeSize(prim.tpe, prim.size))
    val functions = IntrinsicTable.dedupe(
      importRoot(entryName, p.Sym(a.identity.declaration), a.argumentTypes, a.rtn) :: a.callables.flatMap(c =>
        c.function :: c.dependencies
      )
    )
    val defs    = (environments.map(_.definition) ++ a.callables.flatMap(_.defs)).distinct
    val request = p.Program.LinkRequest(Nil, p.Program(None, functions, defs), Nil, typeSizes.distinct)
    for {
      encoded <- Either.catchNonFatal(MsgPack.encode(MsgPack.Versioned(PolyPackageWireSchema.Hash, request)))
      groups  <- compileBundles(a.identity, entryName, encoded, a.config)
      twins   = a.callables.flatMap(_.twins)
      layouts = Layout.encodeAll(a.callables.flatMap(_.layouts).asJava)
      descriptor =
        s"$entryName|${a.rtnCode}|${a.specs.mkString(";")}|${a.regionResult}|$layouts|${twins.map(_.fqcn).mkString(",")}"
    } yield {
      val binary = encodeGroups(groups)
      dumpAssembly(entryName, request, encoded, binary)
      Assembled(descriptor, binary, twins)
    }
  }
}
