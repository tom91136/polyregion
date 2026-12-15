package polyregion.javalang

import cats.syntax.all.*
import org.jetbrains.java.decompiler.struct.gen.MethodDescriptor
import polyregion.ast.*
import polyregion.bytecode.{BytecodeResolver, MethodRef}
import polyregion.launch.LoweredCallable.Mode
import polyregion.launch.Assembly
import polyregion.stream.*
import polyregion.stream.Chain.{Combiner, Lam, Quantifier, Source, Stage, Terminal}

import java.lang.invoke.SerializedLambda
import java.nio.charset.StandardCharsets

object ChainLowering {

  private def chainKey(shape: String, steps: List[SerializedLambda]): String = {
    val text = shape + "|" + steps
      .map { lambda =>
        s"${lambda.getImplClass}.${lambda.getImplMethodName}.${lambda.getImplMethodSignature}.${lambda.getImplMethodKind}"
      }
      .mkString(",")
    Assembly.fingerprint(text.getBytes(StandardCharsets.UTF_8))
  }

  private def arity(descriptor: String): Int =
    MethodDescriptor.parseDescriptor(descriptor).params.length

  private def terminalOf(op: Streams.Op, lam: Option[Lam]): Result[Terminal] = {
    def one: Result[Lam] = lam.failIfEmpty(s"`${op.name}` needs a stored step")
    op match {
      case Streams.Op.SUM       => Terminal.Total(Combiner.Sum).success
      case Streams.Op.PRODUCT   => Terminal.Total(Combiner.Product).success
      case Streams.Op.MIN       => Terminal.Extremum(Combiner.Min).success
      case Streams.Op.MAX       => Terminal.Extremum(Combiner.Max).success
      case Streams.Op.LEAST     => Terminal.Extremum(Combiner.Least).success
      case Streams.Op.GREATEST  => Terminal.Extremum(Combiner.Greatest).success
      case Streams.Op.COUNT     => Terminal.Count.success
      case Streams.Op.AVERAGE   => Terminal.Average.success
      case Streams.Op.TO_ARRAY  => Terminal.ToArray.success
      case Streams.Op.SORTED    => Terminal.Sorted.success
      case Streams.Op.SORT      => Terminal.SortInPlace.success
      case Streams.Op.SORTED_BY => one.map(Terminal.SortedBy(_))
      case Streams.Op.ANY       => one.map(Terminal.Matches(Quantifier.Any, _))
      case Streams.Op.ALL       => one.map(Terminal.Matches(Quantifier.All, _))
      case Streams.Op.NONE      => one.map(Terminal.Matches(Quantifier.None, _))
      case Streams.Op.FOR_EACH  => one.map(Terminal.ForEach(_))
      case Streams.Op.FOLD      => one.map(Terminal.Fold(_))
      case Streams.Op.REDUCE    => one.map(Terminal.Reduce(_))
      case Streams.Op.SET_ALL   => one.map(Terminal.SetAll(_))
      case Streams.Op.PREFIX    => one.map(Terminal.Prefix(_))
    }
  }

  private def chainOf(shape: String, lambdas: List[SerializedLambda]): Result[Chain] =
    shape.split(":", -1) match {
      case Array(opName, origin, in, _, pattern, contextFirst) =>
        val lams = lambdas.zipWithIndex.map { (lambda, i) =>
          val captured = lambda.getCapturedArgCount
          Lam(s"$$stored$i", s"stored$i", captured, arity(lambda.getImplMethodSignature) - captured)
        }
        val kind = in.head
        val stages = pattern.toList.zip(lams).map { (code, lam) =>
          if (code == Streams.FILTER_STAGE) Stage.Filter(lam) else Stage.Map(lam, code)
        }
        for {
          op <- Either
            .catchNonFatal(Streams.Op.valueOf(opName))
            .leftMap(e => CompilerException(s"unsupported operation `$opName`", e))
          source <- origin.head match {
            case Streams.ARRAY  => Source.Array(kind).success
            case Streams.CLOSED => Source.Range(kind, closed = true).success
            case Streams.RANGE  => Source.Range(kind, closed = false).success
            case c              => s"unsupported source `$c`".fail
          }
          terminal <- terminalOf(op, lams.lift(pattern.length))
          chain = Chain(source, stages, terminal, contextFirst == "1")
          _ <-
            if (chain.lams.sizeIs == lambdas.size) ().success
            else s"shape `$shape` takes ${chain.lams.size} stored steps, got ${lambdas.size}".fail
        } yield chain
      case _ => s"malformed chain shape `$shape`".fail
    }

  private def constructOf(chain: Chain, i: Int): String = chain.stages.lift(i) match {
    case Some(Stage.Filter(_)) => "filter"
    case Some(Stage.Map(_, _)) => "map"
    case None                  => chain.terminal.op.name.toLowerCase
  }

  def compile(
      shape: String,
      steps: List[SerializedLambda],
      loader: ClassLoader
  ): Result[Map[String, RuntimeLowering.Compiled]] = {
    val bytesOf = BytecodeResolver.classes(loader)
    for {
      chain   <- chainOf(shape, steps)
      options <- StoredLambdas.options
      key = chainKey(shape, steps)
      bindings <- chain.lams.zip(steps).zipWithIndex.traverse { case ((lam, lambda), i) =>
        val owner = lambda.getImplClass.replace('/', '.')
        val root  = MethodRef(owner, lambda.getImplMethodName, lambda.getImplMethodSignature)
        val bytes = bytesOf(owner).getOrElse(Array.emptyByteArray)
        val name  = Assembly.storedEntryNameOf(owner, root.name, bytes)
        StaticMethods
          .lower(root, bytesOf, options, name, Mode.Function, lam.captured)
          .bimap(
            e => CompilerException(s"`${constructOf(chain, i)}` step: ${e.getMessage}", e),
            StepPrograms.Binding(lam, _)
          )
      }
      lowered <- StepPrograms.lower(options, key, chain, bindings)
      compiled <- lowered.traverse { step =>
        step
          .assembly(options, key, sourceFile = "")
          .flatMap(Assembly.assemble(_))
          .map(built => step.step.role -> RuntimeLowering.Compiled(built.descriptor, built.binary))
      }
    } yield compiled.toMap
  }
}
