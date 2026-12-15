package polyregion.scalalang

import cats.syntax.all.*
import polyregion.ast.{PolyAST as p, *}
import polyregion.javalang.{LaunchDescriptor, RuntimeLowering, Streams}
import polyregion.jvm.Binary
import polyregion.launch.LoweredCallable.{EmittedCodecs, Inputs, Mode, Param}
import polyregion.launch.{Assembly, CompileOptions, LoweredCallable}
import polyregion.stream.*
import polyregion.stream.Chain.{Combiner, Lam, Quantifier, Source, Terminal}

import scala.annotation.tailrec
import scala.jdk.CollectionConverters.*
import scala.quoted.*

object ParLowering {

  def toArray[T: Type](xs: Expr[Any])(using Quotes): Expr[Array[T]]  = ParLowering().toArray[T](xs)
  def foreach(xs: Expr[Any], f: Expr[Any])(using Quotes): Expr[Unit] = ParLowering().foreach(xs, f)
  def sum[T: Type](xs: Expr[Any])(using Quotes): Expr[T]             = ParLowering().total[T](xs, "sum", Combiner.Sum)
  def product[T: Type](xs: Expr[Any])(using Quotes): Expr[T] = ParLowering().total[T](xs, "product", Combiner.Product)
  def min[T: Type](xs: Expr[Any])(using Quotes): Expr[T]     = ParLowering().min[T](xs)
  def max[T: Type](xs: Expr[Any])(using Quotes): Expr[T]     = ParLowering().max[T](xs)
  def size(xs: Expr[Any])(using Quotes): Expr[Int]           = ParLowering().size(xs)
  def count(xs: Expr[Any], f: Expr[Any])(using Quotes): Expr[Int]      = ParLowering().count(xs, f)
  def exists(xs: Expr[Any], f: Expr[Any])(using Quotes): Expr[Boolean] = ParLowering().matches(xs, f, Quantifier.Any)
  def forall(xs: Expr[Any], f: Expr[Any])(using Quotes): Expr[Boolean] = ParLowering().matches(xs, f, Quantifier.All)
  def fold[T: Type](xs: Expr[Any], z: Expr[T], op: Expr[Any])(using Quotes): Expr[T] =
    ParLowering().fold[T](xs, z, op)
  def reduce[T: Type](xs: Expr[Any], op: Expr[Any])(using Quotes): Expr[T] = ParLowering().reduce[T](xs, op)
  def sorted[T: Type](xs: Expr[Any])(using Quotes): Expr[Array[T]]         = ParLowering().sorted[T](xs)
  def sortWith[T: Type](xs: Expr[Any], lt: Expr[Any])(using Quotes): Expr[Array[T]] =
    ParLowering().sortWith[T](xs, lt)
}

class ParLowering(using val q: Quotes) {
  import q.reflect.*

  private enum Surface(val fn: Term) {
    case Map(of: Term, to: TypeRepr) extends Surface(of)
    case Filter(of: Term)            extends Surface(of)
  }

  private enum Elements {
    case Held(array: Term, elem: TypeRepr)
    case Indices(range: Term)
  }

  private case class Decoded(
      elements: Elements,
      context: Term,
      stages: List[Surface] = Nil,
      selected: Boolean = false,
      bindings: List[Definition] = Nil
  )

  private case class Lowered(binding: StepPrograms.Binding, captures: List[Expr[Any]])

  private def refuse(message: String): Nothing = report.errorAndAbort(message, Position.ofMacroExpansion)

  private def kindOf(tpe: TypeRepr): Char =
    ScalarTypes.JvmPrims
      .find(prim => Symbol.requiredClass(s"scala.${prim.name.capitalize}").typeRef =:= tpe.widen.dealias)
      .fold(
        refuse(s".par supports elements of Int, Long, Float, Double, Short, Byte, Char and Boolean, found ${tpe.show}")
      )(_.code)

  private def stored(tpe: TypeRepr): Unit =
    if (
      !Set(TypeRepr.of[Int], TypeRepr.of[Long], TypeRepr.of[Float], TypeRepr.of[Double]).exists(_ =:= tpe.widen.dealias)
    )
      refuse(
        s".par arrays hold Int, Long, Float or Double elements (Spectra implements 4 and 8 byte elements), found ${tpe.show}"
      )

  private def peel(term: Term): (List[Definition], Term) = {
    @tailrec
    def go(term: Term, definitions: List[Definition]): (List[Definition], Term) = term match {
      case Inlined(_, bindings, body) => go(body, definitions ::: bindings)
      case Block(stats, body)         => go(body, definitions ::: stats.collect { case d: Definition => d })
      case Typed(body, _)             => go(body, definitions)
      case other                      => (definitions, other)
    }
    go(term, Nil)
  }

  private def decode(chain: Term): Decoded = {
    val (bindings, term) = peel(chain)
    val decoded = term match {
      case Apply(TypeApply(Select(_, "array"), List(elem)), List(xs, context)) =>
        val tpe = elem.tpe
        stored(tpe)
        Decoded(Elements.Held(xs, tpe), context)
      case Apply(Select(_, "range"), List(xs, context)) => Decoded(Elements.Indices(xs), context)
      case Apply(TypeApply(Select(_, "on"), _), List(previous, context)) =>
        val up = decode(previous)
        if (up.selected) report.errorAndAbort("a .par chain selects its context once", context.pos)
        up.copy(context = context, selected = true)
      case Apply(TypeApply(Select(_, "map"), List(_, to)), List(previous, fn)) =>
        val up = decode(previous)
        up.copy(stages = up.stages :+ Surface.Map(fn, to.tpe))
      case Apply(TypeApply(Select(_, "filter"), _), List(previous, fn)) =>
        val up = decode(previous)
        up.copy(stages = up.stages :+ Surface.Filter(fn))
      case other =>
        report.errorAndAbort(
          s"a .par chain must be a single expression ending in a terminal operation, found `${other.show}`",
          other.pos
        )
    }
    decoded.copy(bindings = bindings ::: decoded.bindings)
  }

  @tailrec
  private def stripped(term: Term): Term = term match {
    case Inlined(_, Nil, body) => stripped(body)
    case Typed(body, _)        => stripped(body)
    case other                 => other
  }

  private def lower(options: CompileOptions, fn: Term, position: Int): Result[Lowered] =
    LaunchMacro.lower(using Quoted(q))(RenderedLog(""), options, stripped(fn).asExpr).flatMap {
      case LaunchMacro.Lambda(entry, program, captured) =>
        val name   = s"step$position"
        val args   = captured.map((named, _) => p.Arg(named)) ::: entry.args
        val lambda = entry.copy(decl = entry.decl.copy(termCaptures = Nil))
        val inputs = Inputs(Nil, args.zipWithIndex.map((arg, i) => Param(arg, i)))
        LoweredCallable
          .of(options, name, Mode.Function, lambda, program, None, EmittedCodecs(Nil, Nil), inputs, Nil)
          .map { callable =>
            val key = s"${callable.function}|${callable.dependencies}|${callable.defs}"
            Lowered(StepPrograms.Binding(Lam(name, key, captured.size, args.size), callable), captured.map(_._2.expr))
          }
    }

  private def compiled(step: Steps.Step, assembled: Assembly.Assembled): Expr[(String, RuntimeLowering.Compiled)] = {
    val binary = Expr(Binary.encode(assembled.binary).toList)
    '{
      ${ Expr(step.role) } -> RuntimeLowering.Compiled(
        LaunchDescriptor.decode(${ Expr(assembled.descriptor.encode) }),
        Binary.decode($binary.toArray)
      )
    }
  }

  private def launch(chain: Decoded, operator: Option[Term], neutral: Option[Expr[Any]])(
      terminal: List[Lam] => Terminal
  ): Expr[Any] = {
    val owner = Symbol.spliceOwner
    val body = chain.elements match {
      case Elements.Held(array, elem) =>
        run(chain, Source.Array(kindOf(elem)), List(array.asExpr), chain.stages, operator, neutral)(terminal).asTerm
      case Elements.Indices(range) =>
        ValDef.let(owner, "range", range) { r =>
          ValDef.let(owner, "start", Select.unique(r, "start")) { start =>
            ValDef.let(owner, "step", Select.unique(r, "step")) { step =>
              val at     = '{ (i: Int) => ${ start.asExprOf[Int] } + i * ${ step.asExprOf[Int] } }
              val stages = Surface.Map(at.asTerm, TypeRepr.of[Int]) :: chain.stages
              val bounds = List('{ 0 }, Select.unique(r, "length").asExpr)
              run(chain, Source.Range('I', closed = false), bounds, stages, operator, neutral)(terminal).asTerm
            }
          }
        }
    }
    (if (chain.bindings.isEmpty) body else Block(chain.bindings, body)).asExpr
  }

  private def run(
      chain: Decoded,
      source: Source,
      origin: List[Expr[Any]],
      stages: List[Surface],
      operator: Option[Term],
      neutral: Option[Expr[Any]]
  )(terminal: List[Lam] => Terminal): Expr[Any] = {
    val result = for {
      options <- CompileOptions.fromSettings(CompileOptions.macroSettings).leftMap(CompilerException(_))
      lambdas <- (stages.map(_.fn) ::: operator.toList).zipWithIndex.traverse((fn, i) => lower(options, fn, i))
      bindings = lambdas.map(_.binding)
      lams     = bindings.map(_.lam)
      described = Chain(
        source,
        stages.zip(lams).map {
          case (Surface.Map(_, to), lam) => Chain.Stage.Map(lam, kindOf(to))
          case (Surface.Filter(_), lam)  => Chain.Stage.Filter(lam)
        },
        terminal(lams.drop(stages.size))
      )
      provisional = StepPrograms.provisionalKey(described)
      lowered <- StepPrograms.lower(options, provisional, described, bindings)
      key = StepPrograms.finalKey(provisional, lowered)
      steps <- lowered.traverse(step =>
        step.assembly(options, key, sourceFile = "").flatMap(Assembly.assemble(_)).map(compiled(step.step, _))
      )
    } yield {
      val values = origin ::: chain.context.asExpr :: neutral.toList ::: lambdas.flatMap(_.captures)
      '{
        Streams.run(
          ${ Expr(key) },
          ${ Expr(described.shape) },
          () => Map(${ Varargs(steps) }*).asJava,
          ${ typed[Array[Object]]('{ Array[Any](${ Varargs(values) }*) }) }
        )
      }
    }
    result.fold(error => refuse(Option(error.getMessage).getOrElse(error.toString)), identity)
  }

  private def ending(xs: Expr[Any], terminal: Terminal): Expr[Any] =
    launch(decode(xs.asTerm), None, None)(_ => terminal)

  private def taking(xs: Expr[Any], f: Expr[Any], neutral: Option[Expr[Any]] = None)(
      terminal: Lam => Terminal
  ): Expr[Any] = launch(decode(xs.asTerm), Some(f.asTerm), neutral)(lams => terminal(lams.head))

  private def numeric[T: Type](what: String): Char = {
    val tpe  = TypeRepr.of[T]
    val kind = kindOf(tpe)
    if (!"IJFD".contains(kind)) refuse(s"$what is only defined for Int, Long, Float and Double, found ${tpe.show}")
    kind
  }

  @SuppressWarnings(Array("bonsai:as-instance-of"))
  private def typed[T: Type](result: Expr[Any]): Expr[T] = '{ $result.asInstanceOf[T] }

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private def nonEmpty[T: Type](result: Expr[Any], what: String): Expr[T] = '{
    val value = $result
    if (value == null) throw UnsupportedOperationException(${ Expr(s"empty.$what") })
    ${ typed[T]('value) }
  }

  private def extremum[T: Type](xs: Expr[Any], what: String, whole: Combiner, floating: Combiner): Expr[T] = {
    val combiner = if ("FD".contains(numeric[T](what))) floating else whole
    nonEmpty[T](ending(xs, Terminal.Extremum(combiner)), what)
  }

  def toArray[T: Type](xs: Expr[Any]): Expr[Array[T]] = {
    stored(TypeRepr.of[T])
    typed[Array[T]](ending(xs, Terminal.ToArray))
  }

  def foreach(xs: Expr[Any], f: Expr[Any]): Expr[Unit] = '{ ${ taking(xs, f)(Terminal.ForEach(_)) }; () }

  def total[T: Type](xs: Expr[Any], what: String, combiner: Combiner): Expr[T] = {
    numeric[T](what)
    typed[T](ending(xs, Terminal.Total(combiner)))
  }

  def min[T: Type](xs: Expr[Any]): Expr[T] = extremum[T](xs, "min", Combiner.Min, Combiner.Least)

  def max[T: Type](xs: Expr[Any]): Expr[T] = extremum[T](xs, "max", Combiner.Max, Combiner.Greatest)

  private def counted(chain: Decoded): Expr[Int] =
    '{ ${ typed[Long](launch(chain, None, None)(_ => Terminal.Count)) }.toInt }

  def size(xs: Expr[Any]): Expr[Int] = counted(decode(xs.asTerm))

  def count(xs: Expr[Any], f: Expr[Any]): Expr[Int] = {
    val chain = decode(xs.asTerm)
    counted(chain.copy(stages = chain.stages :+ Surface.Filter(f.asTerm)))
  }

  def matches(xs: Expr[Any], f: Expr[Any], quantifier: Quantifier): Expr[Boolean] =
    typed[Boolean](taking(xs, f)(Terminal.Matches(quantifier, _)))

  def fold[T: Type](xs: Expr[Any], z: Expr[T], op: Expr[Any]): Expr[T] =
    typed[T](taking(xs, op, Some(z))(Terminal.Fold(_)))

  def reduce[T: Type](xs: Expr[Any], op: Expr[Any]): Expr[T] =
    nonEmpty[T](taking(xs, op)(Terminal.Reduce(_)), "reduceLeft")

  def sorted[T: Type](xs: Expr[Any]): Expr[Array[T]] = {
    stored(TypeRepr.of[T])
    typed[Array[T]](ending(xs, Terminal.Sorted))
  }

  def sortWith[T: Type](xs: Expr[Any], lt: Expr[Any]): Expr[Array[T]] = {
    stored(TypeRepr.of[T])
    typed[Array[T]](taking(xs, lt)(Terminal.SortedBy(_)))
  }
}
