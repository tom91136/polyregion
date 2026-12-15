package polyregion.javalang

import cats.syntax.all.*
import polyregion.ast.pass.*
import polyregion.ast.{PolyAST as p, *}
import polyregion.bytecode.BytecodeRemapper.symbolOf
import polyregion.bytecode.{BytecodeResolver, MethodRef}
import polyregion.jvm.runtime.PolyregionRuntimeException
import polyregion.launch.LoweredCallable.{EmittedCodecs, EnvField, Inputs, Mode}
import polyregion.launch.{Assembly, LoweredCallable}

import java.lang.invoke.{MethodHandleInfo, SerializedLambda}
import scala.jdk.CollectionConverters.*

object LambdaLowering {

  def compile(lambda: SerializedLambda, loader: ClassLoader): Result[RuntimeLowering.Compiled] = {
    val owner      = lambda.getImplClass.replace('/', '.')
    val name       = lambda.getImplMethodName
    val describe   = s"`$owner.$name`"
    val bytesOf    = BytecodeResolver.classes(loader)
    val parameters = lambda.getCapturedArgCount
    for {
      implBytes <- bytesOf(owner).failIfEmpty(s"No class file for `$owner` while lowering $describe")
      entryName = Assembly.storedEntryNameOf(owner, name, implBytes)
      fqcn      = s"${CompiledLaunch.PACKAGE}.$entryName"
      symbol    = s"${entryName}_callable0"
      options <- StoredLambdas.options
      _ <-
        if (lambda.getImplMethodKind == MethodHandleInfo.REF_invokeStatic) ().success
        else
          s"$describe is not static, so it uses `this`; a lambda lowered at run time cannot capture its receiver".fail
      root = MethodRef(owner, name, lambda.getImplMethodSignature)
      resolved <- BytecodeResolver.resolve(List(root), bytesOf)
      entryFn <- resolved.functions
        .find(_.name == symbolOf(owner, name))
        .failIfEmpty(s"$describe was not lowered")
      _ <-
        if (entryFn.args.sizeIs == parameters) ().success
        else s"$describe takes ${entryFn.args.size} parameters but captures $parameters".fail
      result <- LoweredCallable.resultOf(entryFn.rtn)
      origins            = entryFn.args.zipWithIndex.map((arg, i) => arg.named.symbol -> i).toMap
      depFns             = resolved.functions.filterNot(_.decl == entryFn.decl)
      (tags, candidates) = LoweredCallable.candidatesOf(resolved)
      raw                = p.Program(Some(entryFn), depFns, resolved.structs.distinctBy(_.name))
      treeTags           = tags.map((cls, tag) => cls.fqn.mkString(".") -> tag)
      captured           = entryFn.copy(decl = entryFn.decl.copy(args = Nil, termCaptures = entryFn.args))
      routed             = LoweredCallable.routeReturnThroughCapture(captured)
      optimised <- LoweredCallable.optimise(
        treeTags,
        candidates,
        resolved.owners,
        raw,
        routed,
        symbol,
        PluginEntry.defaultLog
      )
      (_, optimisedProgram) = optimised
      program               = LoweredCallable.uniquelyNamed(optimisedProgram)
      entry <- program.entry.failIfEmpty(s"$describe lost its entry")
      (results, plain) = entry.decl.termCaptures.partition(_.named.symbol == LoweredCallable.ResultCapture)
      envFields <- plain.traverse { arg =>
        for {
          index <- origins.get(arg.named.symbol).failIfEmpty(s"$describe parameter `${arg.named.symbol}` has no source")
          source <- LoweredCallable
            .sourceOf(arg.named.tpe, index)
            .failIfEmpty(
              s"$describe capture ${index + 1} of type `${arg.named.tpe.repr}` is not supported at run time; " +
                "only primitives and primitive arrays are"
            )
        } yield EnvField(arg.named, source)
      }
      callable <- LoweredCallable.of(
        options,
        symbol,
        Mode.Region,
        entry,
        program,
        result,
        EmittedCodecs(Nil, Nil),
        Inputs(envFields, Nil),
        results
      )
      assembled <- Assembly.ofRegion(options, fqcn, callable, sourceFile = "").flatMap(Assembly.assemble(_))
    } yield RuntimeLowering.Compiled(assembled.descriptor, assembled.binary)
  }
}

class LambdaLowering extends RuntimeLowering {

  override def configuration(): String =
    StoredLambdas.settings.fold(identity, c => s"${c.targetList}|${c.opt}|${c.roots}|${c.capabilityList}")

  override def lower(lambda: SerializedLambda, loader: ClassLoader): RuntimeLowering.Compiled =
    LambdaLowering
      .compile(lambda, loader)
      .fold(e => throw PolyregionRuntimeException(e.getMessage), identity)

  override def lowerChain(
      shape: String,
      steps: Array[SerializedLambda],
      loader: ClassLoader
  ): java.util.Map[String, RuntimeLowering.Compiled] =
    ChainLowering
      .compile(shape, steps.toList, loader)
      .fold(e => throw PolyregionRuntimeException(e.getMessage), _.asJava)
}
