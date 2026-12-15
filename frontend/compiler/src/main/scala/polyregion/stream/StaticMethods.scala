package polyregion.stream

import cats.syntax.all.*
import polyregion.ast.pass.PluginEntry
import polyregion.ast.{PolyAST as p, *}
import polyregion.bytecode.{BytecodeRemapper, BytecodeResolver, MethodRef}
import polyregion.javalang.LaunchDescriptor
import polyregion.launch.LoweredCallable.{EmittedCodecs, Inputs, Mode, Param}
import polyregion.launch.{CompileOptions, LoweredCallable}

object StaticMethods {

  type Callable = LoweredCallable[LaunchDescriptor.Source]

  def lower(
      root: MethodRef,
      bytesOf: BytecodeResolver.ClassBytes,
      options: CompileOptions,
      symbol: String,
      mode: Mode,
      captured: Int
  ): Result[Callable] =
    for {
      resolved <- BytecodeResolver.resolve(List(root), bytesOf)
      target = BytecodeRemapper.symbolOf(root.owner, root.name)
      entryFn <- resolved.functions.find(_.name == target).failIfEmpty(s"`${root.repr}` was not lowered")
      _ <-
        if (entryFn.args.sizeIs >= captured) ().success
        else s"`${root.repr}` takes ${entryFn.args.size} parameters but captures $captured".fail
      _ <- entryFn.args.take(captured).zipWithIndex.traverse { (arg, i) =>
        LoweredCallable
          .sourceOf(arg.named.tpe, i)
          .toRight(
            CompilerException(
              s"capture ${i + 1} of type `${arg.named.tpe.repr}` is not supported at run time; " +
                "only primitives and primitive arrays are"
            )
          )
          .void
      }
      result <- LoweredCallable.resultOf(entryFn.rtn)
      origins            = entryFn.args.zipWithIndex.map((arg, i) => arg.named.symbol -> i).toMap
      (tags, candidates) = LoweredCallable.candidatesOf(resolved)
      wrapped            = entryFn.copy(decl = entryFn.decl.copy(args = Nil, termCaptures = entryFn.args))
      raw                = p.Program(Some(wrapped), resolved.functions, resolved.structs.distinctBy(_.name))
      (_, optimised) <- LoweredCallable.optimise(
        tags.map((cls, tag) => cls.fqn.mkString(".") -> tag),
        candidates,
        resolved.owners,
        raw,
        wrapped,
        symbol,
        PluginEntry.defaultLog
      )
      program = LoweredCallable.uniquelyNamed(optimised)
      entry <- program.entry.failIfEmpty(s"`${root.repr}` lost its entry")
      params <- entry.decl.termCaptures.traverse { arg =>
        origins
          .get(arg.named.symbol)
          .map(i => Param(arg, i))
          .failIfEmpty(s"parameter `${arg.named.symbol}` has no source")
      }
      callable <- LoweredCallable.of(
        options,
        symbol,
        mode,
        entry,
        program,
        result,
        EmittedCodecs(Nil, Nil),
        Inputs(Nil, params),
        Nil
      )
    } yield callable
}
