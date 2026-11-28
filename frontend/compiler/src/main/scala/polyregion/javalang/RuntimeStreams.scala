package polyregion.javalang

import cats.syntax.all.*
import org.jetbrains.java.decompiler.struct.gen.MethodDescriptor
import polyregion.ast.pass.{Devirtualise, PluginEntry}
import polyregion.ast.{PolyAST as p, *}
import polyregion.javalang.LaunchCore.{Callable, Mode, Param, PrimOfType, Split, Twinned, callableOf, normalise}
import polyregion.javalang.StreamProgram.*
import polyregion.scalalang.LaunchConfig

import java.lang.invoke.SerializedLambda
import java.nio.charset.StandardCharsets
import java.security.MessageDigest

object RuntimeStreams {

  case class CompiledStep(role: String, descriptor: String, binary: Array[Byte])

  private val Ops = "polyregion.javalang.Ops"

  private def classBytes(loader: ClassLoader): BytecodeResolver.ClassBytes = owner =>
    Option(Launch.lookupClassBytes(loader, owner.replace('.', '/')))
      .orElse(BytecodeResolver.runtimeClasses(owner))

  private def fingerprint(bytes: Array[Byte]): String = {
    val digest = MessageDigest.getInstance("SHA-256")
    digest.update(bytes)
    digest.digest().take(8).map(b => f"${b & 0xff}%02x").mkString
  }

  private def chainKey(shape: String, steps: List[SerializedLambda]): String = {
    val text = shape + "|" + steps
      .map { lambda =>
        s"${lambda.getImplClass}.${lambda.getImplMethodName}.${lambda.getImplMethodSignature}.${lambda.getImplMethodKind}"
      }
      .mkString(",")
    fingerprint(text.getBytes(StandardCharsets.UTF_8))
  }

  private def config: Either[String, LaunchConfig] = {
    def value(key: String, env: String): Option[String] =
      sys.props.get(key).orElse(sys.env.get(env)).map(_.trim).filter(_.nonEmpty)
    def listed(key: String, env: String): List[String] =
      value(key, env).toList.flatMap(_.split(',')).map(_.trim).filter(_.nonEmpty)
    LaunchConfig.fromSettings(
      listed(LaunchConfig.TargetsKey, "POLYREGION_TARGETS").map(LaunchConfig.TargetsKey + "=" + _) ++
        value(LaunchConfig.OptKey, "POLYREGION_OPT").map(LaunchConfig.OptKey + "=" + _) ++
        value(LaunchConfig.RootsKey, "POLYFRONT_LIBRARY_PATH").map(LaunchConfig.RootsKey + "=" + _) ++
        listed(LaunchConfig.CapabilitiesKey, "POLYFRONT_LIBRARY_CAPABILITIES").map(
          LaunchConfig.CapabilitiesKey + "=" + _
        )
    )
  }

  private def arity(descriptor: String): Int =
    MethodDescriptor.parseDescriptor(descriptor).params.length

  private def captureKind(tpe: p.Type): Option[Char] = tpe match {
    case p.Type.Ptr(component, _) if PrimOfType.contains(component) => Some('a')
    case other                                                      => PrimOfType.get(other).map(_.code)
  }

  private def terminalHasLam(op: Streams.Op): Boolean = op match {
    case Streams.Op.SUM | Streams.Op.COUNT | Streams.Op.MIN | Streams.Op.MAX | Streams.Op.AVERAGE |
        Streams.Op.TO_ARRAY | Streams.Op.SORTED | Streams.Op.SORT =>
      false
    case _ => true
  }

  private def terminalOf(op: Streams.Op, lam: Option[Lam]): Result[Terminal] = {
    def one: Result[Lam] = lam.failIfEmpty(s"`${op.name}` needs a stored step")
    op match {
      case Streams.Op.SUM       => Terminal.Sum.success
      case Streams.Op.COUNT     => Terminal.Count.success
      case Streams.Op.MIN       => Terminal.Min.success
      case Streams.Op.MAX       => Terminal.Max.success
      case Streams.Op.AVERAGE   => Terminal.Average.success
      case Streams.Op.TO_ARRAY  => Terminal.ToArray.success
      case Streams.Op.SORTED    => Terminal.ToArray.success
      case Streams.Op.SORT      => Terminal.SortInPlace.success
      case Streams.Op.ANY       => one.map(Terminal.Matches(Match.Any, _))
      case Streams.Op.ALL       => one.map(Terminal.Matches(Match.All, _))
      case Streams.Op.NONE      => one.map(Terminal.Matches(Match.None, _))
      case Streams.Op.FOR_EACH  => one.map(Terminal.ForEach(_))
      case Streams.Op.REDUCE_ID => one.map(Terminal.ReduceId(_))
      case Streams.Op.REDUCE    => one.map(Terminal.Reduce(_))
      case Streams.Op.SET_ALL   => one.map(Terminal.SetAll(_))
      case Streams.Op.PREFIX    => one.map(Terminal.Prefix(_))
    }
  }

  private def chainOf(shape: String, lambdas: List[SerializedLambda]): Result[(Chain, List[String])] = {
    val parts = shape.split(":", -1)
    if (parts.length != 6) s"malformed chain shape `$shape`".fail
    else
      for {
        op <- Either
          .catchNonFatal(Streams.Op.valueOf(parts(0)))
          .leftMap(e => CompilerException(s"unsupported operation `${parts(0)}`", e))
        in = parts(2).charAt(0)
        source <- parts(1).charAt(0) match {
          case 'A' => Source.Array(in).success
          case 'C' => Source.Range(in, closed = true).success
          case 'R' => Source.Range(in, closed = false).success
          case c   => s"unsupported source `$c`".fail
        }
        pattern       = parts(4)
        stageCount    = pattern.length
        terminalCount = if (terminalHasLam(op)) 1 else 0
        _ <-
          if (lambdas.sizeIs == stageCount + terminalCount) ().success
          else s"shape `$shape` takes ${stageCount + terminalCount} stored steps, got ${lambdas.size}".fail
        lams = lambdas.zipWithIndex.map { (lambda, i) =>
          val captured = lambda.getCapturedArgCount
          Lam(s"$$stored$i", s"stored$i", captured, arity(lambda.getImplMethodSignature) - captured, stored = true)
        }
        kinds = (in +: pattern.toList.scanLeft(in) { (kind, ch) =>
          if (ch == Streams.FILTER_STAGE) kind else ch
        }).toVector
        stages = lams
          .take(stageCount)
          .zipWithIndex
          .map { (lam, i) =>
            val from = kinds(i)
            val ch   = pattern.charAt(i)
            if (ch == Streams.FILTER_STAGE) Stage.Filter(lam, from) else Stage.Map(lam, from, kinds(i + 1))
          }
        sortedStages = if (op == Streams.Op.SORTED) List(Stage.Sorted(in)) else Nil
        terminal <- terminalOf(op, lams.drop(stageCount).headOption)
        constructs = pattern.toList.map(ch => if (ch == Streams.FILTER_STAGE) "filter" else "map") :+
          op.name.toLowerCase
      } yield (
        Chain(Via.Jdk, source, stages ::: sortedStages, terminal, parts(5) == "1", parallel = true),
        constructs
      )
  }

  private def lower(
      root: MethodRef,
      bytesOf: BytecodeResolver.ClassBytes,
      config: LaunchConfig,
      entryName: String,
      index: Int,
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
        captureKind(arg.named.tpe)
          .toRight(
            CompilerException(
              s"capture ${i + 1} of type `${arg.named.tpe.repr}` is not supported at run time; " +
                "only primitives and primitive arrays are"
            )
          )
          .void
      }
      resultCode <- entryFn.rtn match {
        case p.Type.Unit0 => 'V'.success
        case other =>
          PrimOfType.get(other).map(_.code).failIfEmpty(LaunchCore.returnTypeError(other))
      }
      origins = entryFn.args.zipWithIndex.map((arg, i) => arg.named.symbol -> i).toMap
      tags    = Devirtualise.tagsOf(resolved.dispatch.values.flatten.map(_.cls))
      candidates = resolved.dispatch.view.mapValues { arms =>
        arms.map(a => Devirtualise.Candidate(p.Type.Struct(a.cls, Nil), a.impl, tags(a.cls), Some(a.args)))
      }.toMap
      wrapped = entryFn.copy(decl = entryFn.decl.copy(args = Nil, termCaptures = entryFn.args))
      raw     = p.Program(Some(wrapped), resolved.functions, resolved.structs.distinctBy(_.name))
      (_, optimised) <- Offloader.optimise(
        tags.map((cls, tag) => cls.fqn.mkString(".") -> tag),
        candidates,
        resolved.owners,
        raw,
        wrapped,
        symbol,
        PluginEntry.defaultLog
      )
      unique = LaunchCore.withUniqueNames(optimised.entry.toList ::: optimised.functions)
      program = optimised.copy(
        entry = unique.headOption.filter(_ => optimised.entry.isDefined),
        functions = unique.drop(optimised.entry.toList.size)
      )
      entry <- program.entry.failIfEmpty(s"`${root.repr}` lost its entry")
      params <- entry.decl.termCaptures.traverse { arg =>
        origins
          .get(arg.named.symbol)
          .map(i => Param(arg, i))
          .failIfEmpty(s"parameter `${arg.named.symbol}` has no source")
      }
      callable <- callableOf(
        config,
        entryName,
        index,
        symbol,
        mode,
        entry,
        program,
        resultCode,
        Twinned(Nil, Nil),
        Split(Nil, params),
        Nil
      )
    } yield callable

  private def descriptorOf(name: String, bytesOf: BytecodeResolver.ClassBytes): Result[String] =
    for {
      bytes <- bytesOf(Ops).failIfEmpty(s"No class file for `$Ops`")
      ds    <- Vineflower.staticDescriptors(bytes, name)
      desc  <- ds.failIfNotSingleton(s"`$Ops.$name` has ${ds.size} static overloads")
    } yield desc

  def compile(shape: String, steps: List[SerializedLambda], loader: ClassLoader): Result[List[CompiledStep]] = {
    val bytesOf = classBytes(loader)
    for {
      (chain, constructs) <- chainOf(shape, steps)
      loaded              <- config.leftMap(CompilerException(_))
      _                   <- if (loaded.roots.nonEmpty) ().success else "polyregion.library.path is not set".fail
      config      = loaded.copy(targets = (LaunchConfig.Default.targets ::: loaded.targets).distinct)
      key         = chainKey(shape, steps)
      entryOfStep = (role: String) => normalise(Streams.siteName(key, role).split("\\.").last)
      planned <- plan(chain).leftMap(e =>
        CompilerException(s"`${shape.split(":")(0).toLowerCase}` step, shape `$shape`: ${e.getMessage}", e)
      )
      bindings <- chain.lams.zip(steps).zipWithIndex.traverse { case ((lam, lambda), i) =>
        val owner = lambda.getImplClass.replace('/', '.')
        val root  = MethodRef(owner, lambda.getImplMethodName, lambda.getImplMethodSignature)
        val bytes = bytesOf(owner).getOrElse(Array.emptyByteArray)
        val name  = normalise(s"${owner}_${root.name}") + "_" + fingerprint(bytes)
        lower(root, bytesOf, config, entryOfStep(Streams.MAIN), i, name, Mode.Helper, lam.captured)
          .leftMap(e => CompilerException(s"`${constructs(i)}` step: ${e.getMessage}", e))
          .map(c => LamBinding(lam, StreamProgram.helper(c)))
      }
      frame  = Frame(entryOfStep(Streams.MAIN), config, chain, bindings, Map.empty[String, Callable])
      allOps = planned.flatMap(_.args.collect { case Arg.Fn(spec) => opsOf(spec) }).flatten.distinct
      ops <- allOps.traverse { name =>
        for {
          desc <- descriptorOf(name, bytesOf)
          callable <- lower(
            MethodRef(Ops, name, desc),
            bytesOf,
            config,
            entryOfStep(Streams.MAIN),
            0,
            s"helper_$name",
            Mode.Helper,
            0
          )
          helper <- stageHelper(callable, BytecodeRemapper.symbolOf(Ops, name))
        } yield name -> helper
      }
      frameWithOps = frame.copy(ops = ops.toMap)
      lowered <- planned.traverse { step =>
        val entryName = entryOfStep(step.role)
        step.args.zipWithIndex
          .traverse {
            case (Arg.Scalar(kind), _) => StepArg.Scalar(prim(kind)).success
            case (Arg.Array(kind), _)  => StepArg.Array(prim(kind)).success
            case (Arg.Forward(name), i) =>
              for {
                desc <- descriptorOf(name, bytesOf)
                callable <- lower(
                  MethodRef(Ops, name, desc),
                  bytesOf,
                  config,
                  entryName,
                  i,
                  s"${entryName}_forward$name",
                  Mode.Site,
                  0
                )
              } yield StepArg.Fn(callable)
            case (Arg.Fn(spec), i) =>
              program(frameWithOps, s"stream_${step.role}_$i", spec, entryName, i).map(StepArg.Fn(_))
          }
          .leftMap(e => CompilerException(s"step `${step.role}`: ${e.getMessage}", e))
          .map(step -> _)
      }
      assembled <- lowered.traverse { (step, args) =>
        val parsed         = LaunchCore.Identity.parse(step.identity)
        val (rtn, rtnCode) = step.result.fold((p.Type.Unit0: p.Type, 'V'))(k => (prim(k).tpe, prim(k).code))
        val specs = args.map {
          case StepArg.Scalar(pr) => s"P${pr.code}"
          case StepArg.Array(pr)  => s"A${pr.code}"
          case StepArg.Fn(c)      => LaunchCore.specOf(c.environment)
        }
        val argumentTypes = args.map {
          case StepArg.Scalar(pr) => pr.tpe
          case StepArg.Array(pr)  => p.Type.Ptr(pr.tpe, p.Type.Space.Global)
          case StepArg.Fn(c)      => LaunchCore.callableType(c)
        }
        val sizes = args.collect {
          case StepArg.Scalar(pr) => p.Program.TypeSize(pr.tpe, pr.size)
          case StepArg.Array(pr)  => p.Program.TypeSize(pr.tpe, pr.size)
        }
        for {
          identity <- parsed
          built <- LaunchCore.assembleParts(
            LaunchCore.Assembly(
              config,
              Streams.siteName(key, step.role),
              identity,
              rtn,
              rtnCode,
              argumentTypes,
              sizes,
              specs,
              args.collect { case StepArg.Fn(c) => c },
              'V'
            )
          )
        } yield CompiledStep(step.role, built.descriptor, built.binary)
      }
    } yield assembled
  }
}
