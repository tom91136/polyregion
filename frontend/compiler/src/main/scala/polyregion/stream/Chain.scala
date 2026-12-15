package polyregion.stream

import polyregion.javalang.Streams

import scala.jdk.CollectionConverters.*

object Chain {

  // element kinds are JVM descriptor characters throughout
  case class Lam(symbol: String, key: String, captured: Int, params: Int)

  enum Source(val elem: Char) {
    case Array(kind: Char)                  extends Source(kind)
    case Range(kind: Char, closed: Boolean) extends Source(kind)

    def isRange: Boolean = this match {
      case Range(_, _) => true
      case Array(_)    => false
    }
  }

  object Stage {
    def result(from: Char, stages: List[Stage]): Char =
      stages.reverseIterator.collectFirst { case Map(_, to) => to }.getOrElse(from)
  }

  enum Stage(val lam: Lam) {
    case Map(fn: Lam, to: Char) extends Stage(fn)
    case Filter(predicate: Lam) extends Stage(predicate)
  }

  enum Quantifier {
    case Any, All, None
  }

  // Min and Max follow Math.min and Math.max, Least and Greatest order NaN last and -0.0 before 0.0
  enum Combiner(val op: Streams.Op) {
    case Sum      extends Combiner(Streams.Op.SUM)
    case Product  extends Combiner(Streams.Op.PRODUCT)
    case Min      extends Combiner(Streams.Op.MIN)
    case Max      extends Combiner(Streams.Op.MAX)
    case Least    extends Combiner(Streams.Op.LEAST)
    case Greatest extends Combiner(Streams.Op.GREATEST)

    def kernelOp(kind: Char): String = s"${op.name.toLowerCase}$kind"
  }

  @SuppressWarnings(Array("bonsai:identical-cases"))
  enum Terminal {
    case Total(combiner: Combiner)
    case Extremum(combiner: Combiner)
    case Count
    case Average
    case ToArray
    case Sorted
    case SortedBy(less: Lam)
    case Matches(quantifier: Quantifier, predicate: Lam)
    case ForEach(consumer: Lam)
    case Fold(operator: Lam)
    case Reduce(operator: Lam)
    case SetAll(generator: Lam)
    case Prefix(operator: Lam)
    case SortInPlace

    def lam: Option[Lam] = this match {
      case SortedBy(less)                                                            => Some(less)
      case Matches(_, predicate)                                                     => Some(predicate)
      case ForEach(consumer)                                                         => Some(consumer)
      case Fold(operator)                                                            => Some(operator)
      case Reduce(operator)                                                          => Some(operator)
      case SetAll(generator)                                                         => Some(generator)
      case Prefix(operator)                                                          => Some(operator)
      case Total(_) | Extremum(_) | Count | Average | ToArray | Sorted | SortInPlace => scala.None
    }

    def op: Streams.Op = this match {
      case Total(combiner)             => combiner.op
      case Extremum(combiner)          => combiner.op
      case Count                       => Streams.Op.COUNT
      case Average                     => Streams.Op.AVERAGE
      case ToArray                     => Streams.Op.TO_ARRAY
      case Sorted                      => Streams.Op.SORTED
      case SortedBy(_)                 => Streams.Op.SORTED_BY
      case Matches(Quantifier.Any, _)  => Streams.Op.ANY
      case Matches(Quantifier.All, _)  => Streams.Op.ALL
      case Matches(Quantifier.None, _) => Streams.Op.NONE
      case ForEach(_)                  => Streams.Op.FOR_EACH
      case Fold(_)                     => Streams.Op.FOLD
      case Reduce(_)                   => Streams.Op.REDUCE
      case SetAll(_)                   => Streams.Op.SET_ALL
      case Prefix(_)                   => Streams.Op.PREFIX
      case SortInPlace                 => Streams.Op.SORT
    }
  }
}

case class Chain(
    source: Chain.Source,
    stages: List[Chain.Stage],
    terminal: Chain.Terminal,
    contextFirst: Boolean = false
) {

  def lams: List[Chain.Lam] = stages.map(_.lam) ::: terminal.lam.toList

  def filtered: Boolean = stages.exists {
    case Chain.Stage.Map(_, _) => false
    case Chain.Stage.Filter(_) => true
  }

  def elem: Char = Chain.Stage.result(source.elem, stages)

  private def pattern: String = stages.map {
    case Chain.Stage.Map(_, to) => to
    case Chain.Stage.Filter(_)  => Streams.FILTER_STAGE
  }.mkString

  def runs: List[List[Chain.Stage]] = {
    val sizes = Streams.runs(pattern, source.isRange).asScala.toList.map(_.length)
    sizes.scanLeft(0)(_ + _).zip(sizes).map((from, size) => stages.slice(from, from + size))
  }

  def shape: String = {
    val origin = source match {
      case Chain.Source.Array(_)        => Streams.ARRAY
      case Chain.Source.Range(_, true)  => Streams.CLOSED
      case Chain.Source.Range(_, false) => Streams.RANGE
    }
    Streams.shape(terminal.op, origin, source.elem, elem, pattern, contextFirst)
  }
}
