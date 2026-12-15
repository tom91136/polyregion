package polyregion.stream

import polyregion.ast.Core
import polyregion.javalang.Streams

import Chain.{Combiner, Lam, Quantifier, Source, Stage, Terminal}

object Steps {

  @SuppressWarnings(Array("bonsai:identical-cases"))
  enum Leaf {
    case Identity
    case Widen
    case One
    case True
    case Bit(predicate: Lam)
    case NotBit(predicate: Lam)
    case Consume(consumer: Lam)

    def lams: List[Lam] = this match {
      case Bit(lam)                      => List(lam)
      case NotBit(lam)                   => List(lam)
      case Consume(lam)                  => List(lam)
      case Identity | Widen | One | True => Nil
    }
  }

  // where a step that is launched over an index reads its element from
  enum Origin {
    case Iota
    case Element(read: ElementRead, kind: Char)

    def elem: Char = this match {
      case Iota             => 'I'
      case Element(_, kind) => kind
    }

    def readOp: Option[String] = this match {
      case Iota                => None
      case Element(read, kind) => Some(s"${read.op}$kind")
    }
  }

  enum ElementRead(val op: String) {
    case Held       extends ElementRead("get")
    case AfterFirst extends ElementRead("next")
    case Counted    extends ElementRead("at")
  }

  enum StepFunction {
    case Element(kind: Char, stages: List[Stage], leaf: Leaf, result: Char, neutral: Option[Char] = None)
    case Index(
        kind: Char,
        origin: Origin,
        stages: List[Stage],
        leaf: Leaf,
        result: Char,
        neutral: Option[Char] = None
    )
    case Binary(operator: Lam, kind: Char, result: Char, neutral: Option[Char] = None)
    case CompensatedSums(origin: Origin, stages: List[Stage])
    case Extrema(origin: Origin, stages: List[Stage], combiner: Combiner, kind: Char)

    def lams: List[Lam] = this match {
      case Element(stages = stages, leaf = leaf) => stages.map(_.lam) ::: leaf.lams
      case Index(stages = stages, leaf = leaf)   => stages.map(_.lam) ::: leaf.lams
      case Binary(operator = operator)           => List(operator)
      case CompensatedSums(stages = stages)      => stages.map(_.lam)
      case Extrema(stages = stages)              => stages.map(_.lam)
    }

    def returned: Char = this match {
      case Element(result = result)                    => result
      case Index(result = result)                      => result
      case Binary(result = result)                     => result
      case CompensatedSums(_, _) | Extrema(_, _, _, _) => 'V'
    }
  }

  enum Arg {
    case Scalar(kind: Char)
    case Array(kind: Char)
    case Fn(function: StepFunction)
    case Op(name: String)
  }

  case class Step(role: String, identity: String, args: List[Arg], result: Option[Char] = None)

  private enum Order(val reduction: String) {
    case Ordered   extends Order("transform_reduce")
    case Unordered extends Order("transform_reduce_unordered")
  }

  private def spectra(name: String): String = s"spectra:spectra.$name"

  private def originOf(source: Source, held: ElementRead = ElementRead.Held): Origin = source match {
    case Source.Array(kind)    => Origin.Element(held, kind)
    case Source.Range(kind, _) => Origin.Element(ElementRead.Counted, kind)
  }

  def of(chain: Chain): List[Step] = {
    val out  = chain.elem
    val held = Streams.held(out)
    chain.terminal match {
      case Terminal.Total(Combiner.Sum) if out == 'D' => List(compensatedSums(chain))
      case Terminal.Total(combiner) =>
        List(reduction(chain, Order.Unordered, out, Leaf.Identity, Arg.Op(combiner.kernelOp(out))))
      case Terminal.Extremum(combiner) =>
        if (chain.filtered)
          List(
            forEach(Streams.EXTREMA, StepFunction.Extrema(originOf(chain.source), chain.stages, combiner, out))
          )
        else List(reduction(chain, Order.Unordered, out, Leaf.Identity, Arg.Op(combiner.kernelOp(out))))
      case Terminal.Count                 => if (chain.filtered) List(counting(chain, Leaf.One)) else Nil
      case Terminal.Average if out == 'D' => List(compensatedSums(chain))
      case Terminal.Average =>
        val leaf = if (out == 'I') Leaf.Widen else Leaf.Identity
        val sum  = Arg.Op(Combiner.Sum.kernelOp('J'))
        if (chain.filtered)
          materialise(chain) :+ reduction(
            Chain(Source.Array(out), Nil, chain.terminal),
            Order.Unordered,
            'J',
            leaf,
            sum
          )
        else List(reduction(chain, Order.Unordered, 'J', leaf, sum))
      case Terminal.Matches(Quantifier.All, predicate) => List(counting(chain, Leaf.NotBit(predicate)))
      case Terminal.Matches(_, predicate)              => List(counting(chain, Leaf.Bit(predicate)))
      case Terminal.ForEach(consumer) =>
        val function = StepFunction.Index('J', originOf(chain.source), chain.stages, Leaf.Consume(consumer), 'V')
        List(forEach(Streams.EACH, function))
      case Terminal.Fold(operator) =>
        reduction(chain, Order.Ordered, held, Leaf.Identity, combining(operator, out, Some(held))) ::
          Option.when(chain.source.isRange)(tail(operator, out)).toList
      case Terminal.Reduce(operator) if chain.filtered => materialise(chain) :+ tail(operator, out)
      case Terminal.Reduce(operator) =>
        val origin   = originOf(chain.source, ElementRead.AfterFirst)
        val combiner = combining(operator, out, Some(held))
        materialise(chain) ::: indexed(origin, chain.stages, Order.Ordered, held, Leaf.Identity, combiner) ::
          Option.when(chain.source.isRange)(tail(operator, out)).toList
      case Terminal.ToArray     => materialise(chain)
      case Terminal.Sorted      => materialise(chain) :+ sort("sort", out, Arg.Op(s"lt$out"))
      case Terminal.SortInPlace => List(sort("sort", out, Arg.Op(s"lt$out")))
      case Terminal.SortedBy(less) =>
        materialise(chain) :+ sort("stable_sort", out, Arg.Fn(StepFunction.Binary(less, out, 'Z')))
      case Terminal.SetAll(generator) => List(tabulate(Streams.FILL, Origin.Iota, List(Stage.Map(generator, out)), out))
      case Terminal.Prefix(operator) =>
        val args = List(Arg.Array(out), Arg.Array(out), Arg.Scalar('I'), combining(operator, out))
        List(Step(Streams.SCAN, spectra("inclusive_scan"), args))
    }
  }

  private def reduction(chain: Chain, order: Order, result: Char, leaf: Leaf, combiner: Arg): Step =
    chain.source match {
      case Source.Array(kind) =>
        val function = StepFunction.Element(kind, chain.stages, leaf, result, Some(result))
        Step(
          Streams.MAIN,
          spectra(order.reduction),
          List(Arg.Array(kind), Arg.Scalar('I'), Arg.Scalar(result), Arg.Fn(function), combiner),
          Some(result)
        )
      case Source.Range(kind, _) =>
        indexed(Origin.Element(ElementRead.Counted, kind), chain.stages, order, result, leaf, combiner)
    }

  private def indexed(
      origin: Origin,
      stages: List[Stage],
      order: Order,
      result: Char,
      leaf: Leaf,
      combiner: Arg
  ): Step = {
    val function = StepFunction.Index('J', origin, stages, leaf, result, Some(result))
    Step(
      Streams.MAIN,
      Core.identity(order.reduction),
      List(Arg.Scalar('J'), Arg.Scalar(result), Arg.Fn(function), combiner),
      Some(result)
    )
  }

  private def counting(chain: Chain, leaf: Leaf): Step =
    reduction(chain, Order.Unordered, 'J', leaf, Arg.Op(Combiner.Sum.kernelOp('J')))

  private def forEach(role: String, function: StepFunction): Step =
    Step(role, Core.identity("for_each"), List(Arg.Scalar('J'), Arg.Fn(function)))

  private def compensatedSums(chain: Chain): Step =
    forEach(Streams.SUMS, StepFunction.CompensatedSums(originOf(chain.source), chain.stages))

  private def combining(operator: Lam, kind: Char, neutral: Option[Char] = None): Arg =
    Arg.Fn(StepFunction.Binary(operator, kind, Streams.held(kind), neutral))

  private def tail(operator: Lam, kind: Char): Step = {
    val held = Streams.held(kind)
    val args = List(Arg.Array(held), Arg.Scalar('I'), Arg.Scalar(held), combining(operator, kind))
    Step(Streams.TAIL, spectra("reduce"), args, Some(held))
  }

  private def sort(name: String, kind: Char, less: Arg): Step =
    Step(Streams.ORDER, spectra(name), List(Arg.Array(kind), Arg.Scalar('I'), less))

  private def tabulate(role: String, origin: Origin, stages: List[Stage], result: Char): Step = {
    val held     = Streams.held(result)
    val function = StepFunction.Index('I', origin, stages, Leaf.Identity, held)
    Step(role, spectra("tabulate"), List(Arg.Array(held), Arg.Scalar('I'), Arg.Fn(function)))
  }

  private def transform(role: String, from: Char, stages: List[Stage], to: Char): Step = {
    val function = StepFunction.Element(from, stages, Leaf.Identity, Streams.held(to))
    Step(
      role,
      spectra("transform"),
      List(Arg.Array(Streams.held(from)), Arg.Array(Streams.held(to)), Arg.Scalar('I'), Arg.Fn(function))
    )
  }

  private def copyIf(role: String, kind: Char, stages: List[Stage]): Step = {
    val held = Arg.Array(Streams.held(kind))
    Step(
      role,
      spectra("copy_if"),
      List(held, Arg.Scalar('I'), held, Arg.Fn(StepFunction.Element(kind, stages, Leaf.True, 'Z'))),
      Some('I')
    )
  }

  private def materialise(chain: Chain): List[Step] = {
    val runs  = chain.runs
    val kinds = runs.scanLeft(chain.source.elem)(Stage.result(_, _))
    runs.lazyZip(kinds).lazyZip(kinds.drop(1)).toList.zipWithIndex.map {
      case ((run @ Stage.Filter(_) :: _, from, _), i) => copyIf(Streams.KEEP + i, from, run)
      case ((run, from, to), 0) if chain.source.isRange =>
        tabulate(Streams.MAP + 0, Origin.Element(ElementRead.Counted, from), run, to)
      case ((run, from, to), i) => transform(Streams.MAP + i, from, run, to)
    }
  }
}
