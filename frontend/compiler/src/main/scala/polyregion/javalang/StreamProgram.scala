package polyregion.javalang

import cats.syntax.all.*
import polyregion.ast.pass.{Devirtualise, PluginEntry}
import polyregion.ast.{PolyAST as p, *}
import polyregion.intrinsic.IntrinsicTable
import polyregion.javalang.LaunchCore.{
  Callable,
  EnvField,
  Inexpressible,
  Mode,
  Param,
  Prim,
  PrimOfType,
  Split,
  Twinned,
  callableOf,
  normalise
}
import polyregion.scalalang.LaunchConfig

import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import scala.annotation.tailrec
import scala.collection.mutable
import scala.jdk.CollectionConverters.*

object StreamProgram {

  private val Spectra = "spectra:spectra."
  private val Core    = "polyregion.core:polyregion.core."

  enum Via {
    case Jdk
    case Par
  }

  case class Lam(symbol: String, key: String, captured: Int, params: Int, stored: Boolean = false)

  enum Source {
    case Array(kind: Char)
    case Range(kind: Char, closed: Boolean)

    def elem: Char = this match {
      case Array(kind)    => kind
      case Range(kind, _) => kind
    }

    def isRange: Boolean = this match {
      case Range(_, _) => true
      case _           => false
    }
  }

  enum Stage {
    case Map(lam: Lam, from: Char, to: Char)
    case Filter(lam: Lam, kind: Char)
    case Sorted(kind: Char)
  }

  enum Match {
    case Any
    case All
    case None
  }

  @SuppressWarnings(Array("bonsai:identical-cases"))
  enum Terminal {
    case Sum
    case Count
    case Min
    case Max
    case Average
    case ToArray
    case Matches(kind: Match, predicate: Lam)
    case ForEach(consumer: Lam)
    case ReduceId(op: Lam)
    case Reduce(op: Lam)
    case SetAll(lam: Lam)
    case Prefix(op: Lam)
    case SortInPlace
  }

  case class Chain(
      via: Via,
      source: Source,
      stages: List[Stage],
      terminal: Terminal,
      contextFirst: Boolean,
      parallel: Boolean
  ) {
    def lams: List[Lam] = stages.collect {
      case Stage.Map(lam, _, _) => lam
      case Stage.Filter(lam, _) => lam
    } ::: (terminal match {
      case Terminal.Matches(_, lam) => List(lam)
      case Terminal.ForEach(lam)    => List(lam)
      case Terminal.ReduceId(op)    => List(op)
      case Terminal.Reduce(op)      => List(op)
      case Terminal.SetAll(lam)     => List(lam)
      case Terminal.Prefix(op)      => List(op)
      case _                        => Nil
    })

    def filtered: Boolean = stages.exists {
      case Stage.Filter(_, _) => true
      case _                  => false
    }

    def sorted: Boolean = stages.exists {
      case Stage.Sorted(_) => true
      case _               => false
    }

    def elem: Char = stages.reverse.collectFirst { case Stage.Map(_, _, to) => to }.getOrElse(source.elem)
  }

  @SuppressWarnings(Array("bonsai:identical-cases"))
  enum Leaf {
    case Identity
    case Widen
    case One
    case True
    case Bit(lam: Lam)
    case NotBit(lam: Lam)
    case Consume(lam: Lam)
    case Accumulate(high: p.Named, compensation: p.Named, simple: p.Named, kept: p.Named)
    case Extreme(best: p.Named, seen: p.Named, min: Boolean, kind: Char)
  }

  private enum Order {
    case Ordered, Unordered
  }

  @SuppressWarnings(Array("bonsai:identical-cases"))
  enum Origin {
    case Held(kind: Char)
    case Counted(kind: Char)
    case Iota
  }

  enum Program {
    case Element(kind: Char, stages: List[Stage], leaf: Leaf, ret: Char, neutral: Option[Char] = None)
    case Index(
        indexKind: Char,
        origin: Origin,
        stages: List[Stage],
        leaf: Leaf,
        ret: Char,
        neutral: Option[Char] = None
    )
    case Binary(lam: Lam, kind: Char, ret: Char, neutral: Option[Char] = None)
    case Blocks(kind: Char, held: Boolean, stages: List[Stage])
    case Extrema(kind: Char, held: Boolean, stages: List[Stage], min: Boolean)
  }

  @SuppressWarnings(Array("bonsai:identical-cases"))
  enum Arg {
    case Scalar(kind: Char)
    case Array(kind: Char)
    case Fn(program: Program)
    case Forward(name: String)
  }

  @SuppressWarnings(Array("bonsai:identical-cases"))
  enum StepArg {
    case Scalar(prim: Prim)
    case Array(prim: Prim)
    case Fn(callable: Callable)
  }

  case class Step(role: String, identity: String, args: List[Arg], result: Option[Char])

  case class LamBinding(desc: Lam, callable: Callable)

  def helper(callable: Callable): Callable =
    callable.copy(function =
      callable.function.copy(
        decl = callable.function.decl.copy(affinity = p.Function.Affinity.Offload),
        visibility = p.Function.Visibility.Exported
      )
    )

  def stageHelper(lowered: Callable, target: p.Sym): Result[Callable] = {
    def matches(name: p.Sym): Boolean =
      name == target || name.repr.startsWith(target.repr + ".$")
    lowered.dependencies
      .find(d => matches(d.name))
      .toRight(CompilerException(s"`${target.repr}` was not lowered as a stage helper"))
      .map { real =>
        helper(
          lowered.copy(
            function = real,
            dependencies = lowered.dependencies.filterNot(d => matches(d.name)),
            environment = None
          )
        )
      }
  }

  case class Frame(
      entryName: String,
      config: LaunchConfig,
      chain: Chain,
      lams: List[LamBinding],
      ops: Map[String, Callable]
  ) {
    def offsetOf(lam: Lam): Int = lams.view.takeWhile(_.desc != lam).map(_.desc.captured).sum

    def bindingOf(lam: Lam): Callable = lams.find(_.desc == lam).get.callable
  }

  private class Emit(val counter: Iterator[Int]) {
    private val names                     = mutable.Set.empty[String]
    val stmts: mutable.ListBuffer[p.Stmt] = mutable.ListBuffer.empty

    def fresh(tpe: p.Type): p.Named = p.Named(s"_v${counter.next()}", tpe)

    def named(base: String, tpe: p.Type): p.Named = {
      @tailrec
      def go(candidate: String, i: Int): String =
        if (names.add(candidate)) candidate else go(s"$base$$$i", i + 1)
      p.Named(go(base, 1), tpe)
    }

    def term(named: p.Named): p.Term.Select = p.Term.Select(named, Nil, named.tpe)

    def bind(expr: p.Expr): p.Term = expr match {
      case p.Expr.Alias(t) => t
      case other =>
        val n = fresh(other.tpe)
        stmts += p.Stmt.Var(n, Some(other))
        term(n)
    }

    def ret(expr: p.Expr): Unit = stmts += p.Stmt.Return(p.Expr.Alias(bind(expr)))

    def exec(expr: p.Expr): Unit = { bind(expr); () }

    def mutate(target: p.Named, expr: p.Expr): Unit =
      stmts += p.Stmt.Mut(term(target), p.Expr.Alias(bind(expr)))

    def declare(target: p.Named, expr: p.Term): Unit =
      stmts += p.Stmt.Var(target, Some(p.Expr.Alias(expr)), isMutable = true)
  }

  private def suffix(kind: Char): String = kind.toString

  private def tpe(kind: Char): p.Type = if (kind == 'V') p.Type.Unit0 else prim(kind).tpe

  def prim(kind: Char): Prim = LaunchCore.Prims.values.find(_.code == kind).get

  private def extremum(kind: Char, min: Boolean): p.Term = kind match {
    case 'I' => p.Term.IntS32Const(if (min) Int.MaxValue else Int.MinValue)
    case 'J' => p.Term.IntS64Const(if (min) Long.MaxValue else Long.MinValue)
    case 'D' => p.Term.Float64Const(if (min) Double.PositiveInfinity else Double.NegativeInfinity)
    case _   => p.Term.Float32Const(if (min) Float.PositiveInfinity else Float.NegativeInfinity)
  }

  private def invoke(sym: p.Sym, args: List[p.Term], rtn: p.Type): p.Expr =
    p.Expr.Invoke(p.Type.FnRef(sym), Nil, None, args, rtn)

  private def staticsOf(lam: Lam, callable: Callable): List[(p.Named, String)] =
    callable.function.args.drop(lam.params).collect {
      case p.Arg(n, _, _) if n.origin.source.nonEmpty => n -> n.origin.source.get
    }

  private def callLam(frame: Frame, lam: Lam, g: List[p.Term], args: List[p.Term]): p.Expr = {
    val fn      = frame.bindingOf(lam).function
    val offset  = frame.offsetOf(lam)
    val statics = staticsOf(lam, frame.bindingOf(lam)).map((n, _) => p.Term.Select(n, Nil, n.tpe))
    invoke(fn.name, g.slice(offset, offset + lam.captured) ::: args ::: statics, fn.rtn)
  }

  private def callOp(frame: Frame, name: String, args: List[p.Term]): p.Expr = {
    val fn = frame.ops(name).function
    invoke(fn.name, args, fn.rtn)
  }

  private def body(
      frame: Frame,
      em: Emit,
      sn: List[p.Term],
      g: List[p.Term],
      start: p.Term,
      stages: List[Stage],
      leaf: Leaf
  ): Unit = {
    val neutral = sn(1)

    def fallback(target: Emit): Unit = leaf match {
      case Leaf.Consume(_) | Leaf.Accumulate(_, _, _, _) | Leaf.Extreme(_, _, _, _) => ()
      case Leaf.True => target.ret(p.Expr.Alias(p.Term.Bool1Const(false)))
      case _         => target.ret(p.Expr.Alias(neutral))
    }

    def finish(cur: p.Term, target: Emit): Unit = leaf match {
      case Leaf.Identity => target.ret(p.Expr.Alias(cur))
      case Leaf.Widen    => target.ret(callOp(frame, "widenI", List(cur)))
      case Leaf.One      => target.ret(p.Expr.Alias(p.Term.IntS64Const(1L)))
      case Leaf.True     => target.ret(p.Expr.Alias(p.Term.Bool1Const(true)))
      case Leaf.Bit(lam) =>
        val value = target.bind(callLam(frame, lam, g, List(cur)))
        target.ret(callOp(frame, "bit", List(value)))
      case Leaf.NotBit(lam) =>
        val value = target.bind(callLam(frame, lam, g, List(cur)))
        target.ret(callOp(frame, "notBit", List(value)))
      case Leaf.Consume(lam) => target.exec(callLam(frame, lam, g, List(cur)))
      case Leaf.Accumulate(high, compensation, simple, kept) =>
        val delta = target.named("delta", tpe('D'))
        val d     = target.bind(callOp(frame, "compensation", List(target.term(high), target.term(compensation), cur)))
        target.stmts += p.Stmt.Var(delta, Some(p.Expr.Alias(d)), isMutable = true)
        target.mutate(high, callOp(frame, "compensated", List(target.term(high), target.term(compensation), cur)))
        target.stmts += p.Stmt.Mut(target.term(compensation), p.Expr.Alias(target.term(delta)))
        target.mutate(simple, callOp(frame, "sumD", List(target.term(simple), cur)))
        target.mutate(kept, callOp(frame, "sumD", List(target.term(kept), p.Term.Float64Const(1.0))))
      case Leaf.Extreme(best, seen, min, kind) =>
        val op = s"${if (min) "min" else "max"}${suffix(kind)}"
        target.mutate(best, callOp(frame, op, List(target.term(best), cur)))
        target.mutate(seen, callOp(frame, "sumJ", List(target.term(seen), p.Term.IntS64Const(1L))))
    }

    def go(rest: List[Stage], cur: p.Term, n: Int, target: Emit): Unit = rest match {
      case Nil => finish(cur, target)
      case Stage.Map(lam, _, to) :: tail =>
        val y     = target.named(s"y$n", tpe(to))
        val value = target.bind(callLam(frame, lam, g, List(cur)))
        target.declare(y, value)
        go(tail, target.term(y), n + 1, target)
      case Stage.Filter(lam, _) :: tail =>
        val cond  = target.bind(callLam(frame, lam, g, List(cur)))
        val inner = Emit(target.counter)
        val alt   = Emit(target.counter)
        go(tail, cur, n + 1, inner)
        fallback(alt)
        target.stmts += p.Stmt.Cond(cond, inner.stmts.toList, alt.stmts.toList)
      case Stage.Sorted(_) :: tail => go(tail, cur, n, target)
    }
    go(stages, start, 0, em)
  }

  private def combine(op: String, kind: Char): Arg = Arg.Forward(s"$op${suffix(kind)}")

  private def compensated(chain: Chain): Boolean = chain.elem == 'D' && (chain.terminal match {
    case Terminal.Sum | Terminal.Average => true
    case _                               => false
  })

  private def orderOf(chain: Chain): Order = chain.terminal match {
    case Terminal.Reduce(_) | Terminal.ReduceId(_) => Order.Ordered
    case _                                         => Order.Unordered
  }

  private def reduction(library: String, chain: Chain): String = orderOf(chain) match {
    case Order.Ordered   => s"${library}transform_reduce"
    case Order.Unordered => s"${library}transform_reduce_unordered"
  }

  private def reduceStep(chain: Chain, role: String, w: Char, leaf: Leaf, combiner: Arg): Step = chain.source match {
    case Source.Array(k) =>
      Step(
        role,
        reduction(Spectra, chain),
        List(
          Arg.Array(k),
          Arg.Scalar('I'),
          Arg.Scalar(w),
          Arg.Fn(Program.Element(k, chain.stages, leaf, w, Some(w))),
          combiner
        ),
        Some(w)
      )
    case Source.Range(k, _) =>
      Step(
        role,
        reduction(Core, chain),
        List(
          Arg.Scalar('J'),
          Arg.Scalar(w),
          Arg.Fn(Program.Index('J', Origin.Counted(k), chain.stages, leaf, w, Some(w))),
          combiner
        ),
        Some(w)
      )
  }

  private def counting(chain: Chain, role: String): Step = reduceStep(chain, role, 'J', Leaf.One, combine("sum", 'J'))

  private def activeStages(chain: Chain): List[Stage] = chain.stages.filter {
    case Stage.Sorted(_) => false
    case _               => true
  }

  private def pattern(chain: Chain): String = activeStages(chain).map {
    case Stage.Map(_, _, to) => to
    case _                   => Streams.FILTER_STAGE
  }.mkString

  private def materialise(chain: Chain): List[Step] = {
    val active = activeStages(chain)
    val kinds = active
      .scanLeft(chain.source.elem) {
        case (_, Stage.Map(_, _, to)) => to
        case (kind, _)                => kind
      }
      .toVector
    val origin = chain.source.elem
    Streams.segments(pattern(chain), chain.source.isRange).asScala.toList.map { segment =>
      val in     = kinds(segment.from)
      val to     = kinds(segment.to)
      val within = active.slice(segment.from, segment.to)
      segment.kind match {
        case Streams.Kind.TABULATE =>
          Step(
            segment.role,
            s"${Spectra}tabulate",
            List(
              Arg.Array(to),
              Arg.Scalar('I'),
              Arg.Fn(Program.Index('I', Origin.Counted(origin), within, Leaf.Identity, to))
            ),
            None
          )
        case Streams.Kind.TRANSFORM =>
          Step(
            segment.role,
            s"${Spectra}transform",
            List(Arg.Array(in), Arg.Array(to), Arg.Scalar('I'), Arg.Fn(Program.Element(in, within, Leaf.Identity, to))),
            None
          )
        case Streams.Kind.FILTER =>
          Step(
            segment.role,
            s"${Spectra}copy_if",
            List(
              Arg.Array(in),
              Arg.Scalar('I'),
              Arg.Array(in),
              Arg.Fn(Program.Element(in, within, Leaf.True, 'Z'))
            ),
            Some('I')
          )
      }
    }
  }

  private def survivorStep(chain: Chain, w: Char, leaf: Leaf, combiner: Arg): Step =
    Step(
      Streams.MAIN,
      reduction(Spectra, chain),
      List(
        Arg.Array(chain.elem),
        Arg.Scalar('I'),
        Arg.Scalar(w),
        Arg.Fn(Program.Element(chain.elem, Nil, leaf, w, Some(w))),
        combiner
      ),
      Some(w)
    )

  private def tailStep(lam: Lam, out: Char): Step =
    Step(
      Streams.TAIL,
      s"${Spectra}reduce",
      List(Arg.Array(out), Arg.Scalar('I'), Arg.Scalar(out), Arg.Fn(Program.Binary(lam, out, out))),
      Some(out)
    )

  def plan(chain: Chain): Result[List[Step]] = {
    val out      = chain.elem
    val filtered = chain.filtered
    chain.terminal match {
      case _ if chain.sorted && (chain.terminal != Terminal.ToArray || !chain.stages.lastOption.exists {
            case Stage.Sorted(_) => true
            case _               => false
          }) =>
        "`sorted` is only lowered as the last stage before `toArray`".fail
      case Terminal.Sum | Terminal.Average if compensated(chain) =>
        val (kind, held) = chain.source match {
          case Source.Array(k)    => (k, true)
          case Source.Range(k, _) => (k, false)
        }
        List(
          Step(
            Streams.SUMS,
            s"${Core}for_each",
            List(Arg.Scalar('J'), Arg.Fn(Program.Blocks(kind, held, chain.stages))),
            None
          )
        ).success
      case Terminal.Sum => List(reduceStep(chain, Streams.MAIN, out, Leaf.Identity, combine("sum", out))).success
      case Terminal.Count =>
        if (filtered) List(counting(chain, Streams.MAIN)).success else Nil.success
      case Terminal.Min | Terminal.Max =>
        val min      = chain.terminal == Terminal.Min
        val combiner = combine(if (min) "min" else "max", out)
        if (filtered) {
          val (kind, held) = chain.source match {
            case Source.Array(k)    => (k, true)
            case Source.Range(k, _) => (k, false)
          }
          List(
            Step(
              Streams.EXT,
              s"${Core}for_each",
              List(Arg.Scalar('J'), Arg.Fn(Program.Extrema(kind, held, chain.stages, min))),
              None
            )
          ).success
        } else List(reduceStep(chain, Streams.MAIN, out, Leaf.Identity, combiner)).success
      case Terminal.Average =>
        val wide     = if (out == 'D') 'D' else 'J'
        val leaf     = if (out == 'I') Leaf.Widen else Leaf.Identity
        val combiner = combine("sum", wide)
        if (filtered) (materialise(chain) :+ survivorStep(chain, wide, leaf, combiner)).success
        else List(reduceStep(chain, Streams.MAIN, wide, leaf, combiner)).success
      case Terminal.Matches(kind, lam) =>
        val leaf = if (kind == Match.All) Leaf.NotBit(lam) else Leaf.Bit(lam)
        List(reduceStep(chain, Streams.MAIN, 'J', leaf, combine("sum", 'J'))).success
      case Terminal.ReduceId(op) =>
        (reduceStep(chain, Streams.MAIN, out, Leaf.Identity, Arg.Fn(Program.Binary(op, out, out, Some(out)))) ::
          Option.when(chain.source.isRange)(tailStep(op, out)).toList).success
      case Terminal.ForEach(lam) =>
        val k = chain.source.elem
        val origin = chain.source match {
          case Source.Array(_) => Origin.Held(k)
          case _               => Origin.Counted(k)
        }
        List(
          Step(
            Streams.EACH,
            s"${Core}for_each",
            List(Arg.Scalar('J'), Arg.Fn(Program.Index('J', origin, chain.stages, Leaf.Consume(lam), 'V'))),
            None
          )
        ).success
      case Terminal.ToArray =>
        (materialise(chain) ::: Option.when(chain.sorted)(sortStep(out)).toList).success
      case Terminal.Reduce(lam) => (materialise(chain) :+ tailStep(lam, out)).success
      case Terminal.SortInPlace => List(sortStep(out)).success
      case Terminal.SetAll(lam) =>
        val to = chain.source.elem
        List(
          Step(
            Streams.FILL,
            s"${Spectra}tabulate",
            List(
              Arg.Array(to),
              Arg.Scalar('I'),
              Arg.Fn(Program.Index('I', Origin.Iota, List(Stage.Map(lam, 'I', to)), Leaf.Identity, to))
            ),
            None
          )
        ).success
      case Terminal.Prefix(lam) =>
        List(
          Step(
            Streams.SCAN,
            s"${Spectra}inclusive_scan",
            List(Arg.Array(out), Arg.Array(out), Arg.Scalar('I'), Arg.Fn(Program.Binary(lam, out, out))),
            None
          )
        ).success
    }
  }

  private def sortStep(kind: Char): Step =
    Step(
      Streams.ORDER,
      s"${Spectra}sort",
      List(Arg.Array(kind), Arg.Scalar('I'), Arg.Forward(s"lt${suffix(kind)}")),
      None
    )

  private case class Layout(
      sn: List[p.Term],
      g: List[p.Term],
      split: Split,
      extra: List[p.Named],
      trailing: List[p.Named],
      all: List[p.Arg]
  )

  private def layout(
      frame: Frame,
      neutral: Option[Char],
      trailingTypes: List[p.Type],
      extraTypes: List[p.Type]
  ): Layout = {
    val sourceTpe = frame.chain.source match {
      case Source.Array(k)    => p.Type.Ptr(tpe(k), p.Type.Space.Global)
      case Source.Range(k, _) => tpe(k)
    }
    val neutralT    = tpe(neutral.getOrElse(Streams.NO_NEUTRAL))
    val captures    = frame.lams.flatMap(b => b.callable.function.args.take(b.desc.captured).map(_.named.tpe))
    val em          = Emit(Iterator.from(0))
    val origin      = em.named("p0", sourceTpe)
    val sn          = em.named("p1", neutralT)
    val g           = captures.zipWithIndex.map((t, i) => em.named(s"p${2 + i}", t))
    val extraAt     = 2 + captures.size
    val prefixCount = extraAt + extraTypes.size
    val extra       = extraTypes.zipWithIndex.map((t, i) => em.named(s"p${extraAt + i}", t))
    val trailing    = trailingTypes.zipWithIndex.map((t, i) => em.named(s"p${prefixCount + i}", t))
    val all         = origin :: sn :: g ::: extra ::: trailing
    val lengths = all.zipWithIndex.collect {
      case (n, i) if n.tpe.isPtr =>
        (em.named(s"#len$i", p.Type.IntS32), i)
    }
    def kindOf(t: p.Type): Char = t match {
      case p.Type.Ptr(_, _) => 'a'
      case other            => PrimOfType.get(other).fold('I')(_.code)
    }
    val statics = frame.lams.flatMap(b => staticsOf(b.desc, b.callable).map((n, source) => EnvField(n, 's', source)))
    val env = all.take(prefixCount).zipWithIndex.map((n, i) => EnvField(n, kindOf(n.tpe), i.toString)) :::
      lengths.map((n, i) => EnvField(n, 'l', i.toString)) ::: statics
    val split = Split(env, trailing.zipWithIndex.map((n, i) => Param(p.Arg(n), i)))
    val allArgs: List[p.Arg] =
      all.map(p.Arg(_)) ::: lengths.map((n, _) => p.Arg(n)) ::: statics.map(f => p.Arg(f.named))
    Layout(List(em.term(origin), em.term(sn)), g.map(em.term(_)), split, extra, trailing, allArgs)
  }

  private def buildEntry(frame: Frame, name: String, spec: Program): (p.Function, Split) = {
    val em = Emit(Iterator.from(0))
    val (rtn, lay): (p.Type, Layout) = spec match {
      case Program.Binary(lam, kind, ret, neutral) =>
        val lay = layout(frame, neutral, List(tpe(kind), tpe(kind)), Nil)
        em.ret(callLam(frame, lam, lay.g, lay.trailing.map(em.term(_))))
        (tpe(ret), lay)
      case Program.Element(kind, stages, leaf, ret, neutral) =>
        val lay = layout(frame, neutral, List(tpe(kind)), Nil)
        body(frame, em, lay.sn, lay.g, em.term(lay.trailing.head), stages, leaf)
        (tpe(ret), lay)
      case Program.Index(indexKind, origin, stages, leaf, ret, neutral) =>
        val lay = layout(frame, neutral, List(tpe(indexKind)), Nil)
        val i   = em.term(lay.trailing.head)
        val start = origin match {
          case Origin.Iota => i
          case other =>
            val (op, kind) = origin match {
              case Origin.Held(k)    => (s"get${suffix(k)}", k)
              case Origin.Counted(k) => (s"at${suffix(k)}J", k)
              case Origin.Iota       => ("iota", 'I')
            }
            val x = em.named("x", tpe(kind))
            val index = (other, i.tpe) match {
              case (Origin.Counted(_), p.Type.IntS32) => em.bind(p.Expr.Cast(i, p.Type.IntS64))
              case _                                  => i
            }
            em.declare(x, em.bind(callOp(frame, op, List(lay.sn.head, index))))
            em.term(x)
        }
        body(frame, em, lay.sn, lay.g, start, stages, leaf)
        (tpe(ret), lay)
      case Program.Blocks(kind, held, stages) =>
        val lay    = layout(frame, Some('J'), List(tpe('J')), List(p.Type.Ptr(tpe('D'), p.Type.Space.Global)))
        val block  = lay.trailing.head
        val out    = lay.extra.head
        val j      = em.named("j", tpe('J'))
        val from   = em.named("from", tpe('J'))
        val to     = em.named("to", tpe('J'))
        val high   = em.named("high", tpe('D'))
        val error  = em.named("error", tpe('D'))
        val simple = em.named("simple", tpe('D'))
        val kept   = em.named("kept", tpe('D'))
        val x      = em.named("x", tpe(kind))
        declareBlockRange(em, frame, lay, block, from, to)
        List(high, error, simple, kept).foreach(n => em.declare(n, p.Term.Float64Const(0.0)))
        emitLoop(em, frame, lay, kind, held, x, j, from, to) { loop =>
          body(
            frame,
            loop,
            lay.sn,
            lay.g,
            loop.term(x),
            stages,
            Leaf.Accumulate(high, error, simple, kept)
          )
        }
        List(high, error, simple, kept).zipWithIndex.foreach { (slot, i) =>
          val idx = em.bind(callOp(frame, "slot", List(em.term(block), p.Term.IntS32Const(4), p.Term.IntS32Const(i))))
          em.exec(callOp(frame, "putD", List(em.term(out), idx, em.term(slot))))
        }
        em.ret(p.Expr.Alias(p.Term.Unit0Const))
        (p.Type.Unit0, lay)
      case Program.Extrema(kind, held, stages, min) =>
        val lay = layout(
          frame,
          Some('J'),
          List(tpe('J')),
          List(p.Type.Ptr(tpe(kind), p.Type.Space.Global), p.Type.Ptr(tpe('J'), p.Type.Space.Global))
        )
        val block  = lay.trailing.head
        val ext    = lay.extra.head
        val counts = lay.extra(1)
        val j      = em.named("j", tpe('J'))
        val from   = em.named("from", tpe('J'))
        val to     = em.named("to", tpe('J'))
        val best   = em.named("best", tpe(kind))
        val seen   = em.named("seen", tpe('J'))
        val x      = em.named("x", tpe(kind))
        declareBlockRange(em, frame, lay, block, from, to)
        em.declare(best, extremum(kind, min))
        em.declare(seen, p.Term.IntS64Const(0L))
        emitLoop(em, frame, lay, kind, held, x, j, from, to) { loop =>
          body(frame, loop, lay.sn, lay.g, loop.term(x), stages, Leaf.Extreme(best, seen, min, kind))
        }
        val extIdx = em.bind(callOp(frame, "slot", List(em.term(block), p.Term.IntS32Const(2), p.Term.IntS32Const(0))))
        em.exec(callOp(frame, s"put${suffix(kind)}", List(em.term(ext), extIdx, em.term(best))))
        val cntIdx = em.bind(callOp(frame, "slot", List(em.term(block), p.Term.IntS32Const(2), p.Term.IntS32Const(1))))
        em.exec(callOp(frame, "putJ", List(em.term(counts), cntIdx, em.term(seen))))
        em.ret(p.Expr.Alias(p.Term.Unit0Const))
        (p.Type.Unit0, lay)
    }
    val entryBody = em.stmts.lastOption match {
      case Some(p.Stmt.Return(_))   => em.stmts.toList
      case _ if rtn == p.Type.Unit0 => em.stmts.toList :+ p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      case _                        => em.stmts.toList
    }
    val entry = p.Function(
      p.FunctionDecl(p.Sym(name), Nil, None, Nil, Nil, lay.all, rtn, p.Function.Affinity.Offload),
      entryBody,
      p.Function.Visibility.Exported,
      p.Function.FpMode.Relaxed,
      p.CallConvention.OffloadEntry
    )
    (entry, lay.split)
  }

  private def declareBlockRange(
      em: Emit,
      frame: Frame,
      lay: Layout,
      block: p.Named,
      from: p.Named,
      to: p.Named
  ): Unit = {
    em.declare(from, em.bind(callOp(frame, "blockFrom", List(em.term(block)))))
    em.declare(to, em.bind(callOp(frame, "blockTo", List(lay.sn(1), em.term(block)))))
  }

  private def emitLoop(
      em: Emit,
      frame: Frame,
      lay: Layout,
      kind: Char,
      held: Boolean,
      x: p.Named,
      j: p.Named,
      from: p.Named,
      to: p.Named
  )(inner: Emit => Unit): Unit = {
    em.declare(j, em.term(from))
    val cond = em.fresh(tpe('Z'))
    em.stmts += p.Stmt.Var(cond, None, isMutable = true)
    def reeval(target: Emit): p.Stmt =
      p.Stmt.Mut(target.term(cond), callOp(frame, "ltJ", List(target.term(j), target.term(to))))
    em.stmts += reeval(em)
    val loop = Emit(em.counter)
    val read = if (held) s"get${suffix(kind)}" else s"at${suffix(kind)}J"
    loop.declare(x, loop.bind(callOp(frame, read, List(lay.sn.head, loop.term(j)))))
    inner(loop)
    loop.stmts += p.Stmt.Mut(
      loop.term(j),
      p.Expr.Alias(loop.bind(callOp(frame, "sumJ", List(loop.term(j), p.Term.IntS64Const(1L)))))
    )
    em.stmts += p.Stmt.While(em.term(cond), loop.stmts.toList :+ reeval(em))
  }

  def lamsOf(spec: Program): List[Lam] = {
    def stageLams(stages: List[Stage]): List[Lam] = stages.collect {
      case Stage.Map(lam, _, _) => lam
      case Stage.Filter(lam, _) => lam
    }
    def leafLam(leaf: Leaf): List[Lam] = leaf match {
      case Leaf.Bit(lam)     => List(lam)
      case Leaf.NotBit(lam)  => List(lam)
      case Leaf.Consume(lam) => List(lam)
      case _                 => Nil
    }
    spec match {
      case Program.Binary(lam = lam)                     => List(lam)
      case Program.Element(stages = stages, leaf = leaf) => stageLams(stages) ::: leafLam(leaf)
      case Program.Index(stages = stages, leaf = leaf)   => stageLams(stages) ::: leafLam(leaf)
      case Program.Blocks(_, _, stages)                  => stageLams(stages)
      case Program.Extrema(stages = stages)              => stageLams(stages)
    }
  }

  def opsOf(spec: Program): List[String] = {
    def leafOps(leaf: Leaf): List[String] = leaf match {
      case Leaf.Widen                  => List("widenI")
      case Leaf.Bit(_)                 => List("bit")
      case Leaf.NotBit(_)              => List("notBit")
      case Leaf.Accumulate(_, _, _, _) => List("compensation", "compensated", "sumD")
      case Leaf.Extreme(_, _, min, kind) =>
        List(s"${if (min) "min" else "max"}${suffix(kind)}", "sumJ")
      case _ => Nil
    }
    def originOps(origin: Origin): List[String] = origin match {
      case Origin.Iota          => Nil
      case Origin.Held(kind)    => List(s"get${suffix(kind)}")
      case Origin.Counted(kind) => List(s"at${suffix(kind)}J")
    }
    spec match {
      case Program.Binary(_, _, _, _)                  => Nil
      case Program.Element(leaf = leaf)                => leafOps(leaf)
      case Program.Index(origin = origin, leaf = leaf) => originOps(origin) ::: leafOps(leaf)
      case Program.Blocks(kind, held, _) =>
        List(
          "blockFrom",
          "blockTo",
          "ltJ",
          "sumJ",
          "slot",
          "putD",
          if (held) s"get${suffix(kind)}" else s"at${suffix(kind)}J"
        ) :::
          leafOps(
            Leaf.Accumulate(
              p.Named("h", tpe('D')),
              p.Named("c", tpe('D')),
              p.Named("s", tpe('D')),
              p.Named("k", tpe('D'))
            )
          )
      case Program.Extrema(kind, held, _, min) =>
        List(
          "blockFrom",
          "blockTo",
          "ltJ",
          "sumJ",
          "slot",
          s"put${suffix(kind)}",
          "putJ",
          if (held) s"get${suffix(kind)}" else s"at${suffix(kind)}J"
        ) :::
          leafOps(Leaf.Extreme(p.Named("b", tpe(kind)), p.Named("s", tpe('J')), min, kind))
    }
  }

  private def resultCodeOf(spec: Program): Char = spec match {
    case Program.Element(ret = ret) => ret
    case Program.Index(ret = ret)   => ret
    case Program.Binary(ret = ret)  => ret
    case _                          => 'V'
  }

  def program(frame: Frame, name: String, spec: Program, entryName: String, index: Int): Result[Callable] = {
    val (entry, split) = buildEntry(frame, name, spec)
    val used           = lamsOf(spec).toSet
    val usedOps        = opsOf(spec).toSet
    val selLams        = frame.lams.filter(b => used.contains(b.desc))
    val selOps         = frame.ops.filter((name, _) => usedOps.contains(name)).values.toList
    val deps = selLams.flatMap(b => b.callable.function :: b.callable.dependencies) ++
      selOps.flatMap(c => c.function :: c.dependencies)
    val defs = selLams.flatMap(_.callable.defs) ++ selOps.flatMap(_.defs)
    val raw  = p.Program(Some(entry), IntrinsicTable.dedupe(deps), defs.distinct)
    for {
      (_, optimised) <- Offloader
        .optimise(
          Map.empty[String, Int],
          Map.empty[p.Sym, List[Devirtualise.Candidate]],
          Map.empty[p.Sym, List[p.Sym]],
          raw,
          entry,
          name,
          PluginEntry.defaultLog
        )
      finalEntry <- optimised.entry.toRight(Inexpressible(s"staged `$name` lost its entry"))
      callable <- callableOf(
        frame.config,
        entryName,
        index,
        s"${entryName}_callable$index",
        Mode.Site,
        finalEntry,
        optimised,
        resultCodeOf(spec),
        Twinned(Nil, Nil),
        split,
        Nil
      )
    } yield callable
  }

  def shapeOf(chain: Chain): String = {
    val op = chain.terminal match {
      case Terminal.Sum                     => Streams.Op.SUM
      case Terminal.Count                   => Streams.Op.COUNT
      case Terminal.Min                     => Streams.Op.MIN
      case Terminal.Max                     => Streams.Op.MAX
      case Terminal.Average                 => Streams.Op.AVERAGE
      case Terminal.ToArray if chain.sorted => Streams.Op.SORTED
      case Terminal.ToArray                 => Streams.Op.TO_ARRAY
      case Terminal.Matches(Match.Any, _)   => Streams.Op.ANY
      case Terminal.Matches(Match.All, _)   => Streams.Op.ALL
      case Terminal.Matches(Match.None, _)  => Streams.Op.NONE
      case Terminal.ForEach(_)              => Streams.Op.FOR_EACH
      case Terminal.ReduceId(_)             => Streams.Op.REDUCE_ID
      case Terminal.Reduce(_)               => Streams.Op.REDUCE
      case Terminal.SetAll(_)               => Streams.Op.SET_ALL
      case Terminal.Prefix(_)               => Streams.Op.PREFIX
      case Terminal.SortInPlace             => Streams.Op.SORT
    }
    val source = chain.source match {
      case Source.Array(_)        => 'A'
      case Source.Range(_, true)  => 'C'
      case Source.Range(_, false) => 'R'
    }
    Streams.shape(op, source, chain.source.elem, chain.elem, pattern(chain), chain.contextFirst)
  }

  case class Identity(key: String, shape: String)

  def identify(chain: Chain): Identity = {
    val shape = shapeOf(chain)
    Identity(provisionalKey(chain, shape), shape)
  }

  private def digest(text: String): String = {
    val sha = MessageDigest.getInstance("SHA-1").digest(text.getBytes(StandardCharsets.UTF_8))
    sha.take(8).map(b => f"${b & 0xff}%02x").mkString
  }

  def provisionalKey(chain: Chain, shape: String): String =
    digest(s"$shape|${chain.lams.map(_.key).mkString(",")}")

  def finalKey(provisional: String, lowered: List[(Step, List[StepArg])]): String =
    digest(
      (provisional :: lowered.map { (step, args) =>
        val parts = args.map {
          case StepArg.Scalar(p) => s"P${p.code}"
          case StepArg.Array(p)  => s"A${p.code}"
          case StepArg.Fn(c) =>
            s"${c.function}|${c.dependencies}|${c.environment}|${c.defs}|${c.result}"
        }
        s"${step.role}:${step.identity}:${step.result}:${parts.mkString(",")}"
      }).mkString("\n")
    )

  trait LamLowering {
    def apply(lam: Lam, entryName: String, index: Int): Result[Callable]
  }

  trait HelperLowering {
    def apply(name: String, entryName: String, index: Int, mode: Mode): Result[Callable]
  }

  def compose(
      chain: Chain,
      config: LaunchConfig,
      key: String,
      lowerLam: LamLowering,
      lowerHelper: HelperLowering
  ): Result[List[(Step, List[StepArg])]] = {
    val entryOfStep = (role: String) => normalise(Streams.siteName(key, role).split("\\.").last)
    for {
      steps <- plan(chain)
      bindings <- chain.lams.zipWithIndex.traverse { case (lam, i) =>
        lowerLam(lam, entryOfStep(Streams.MAIN), i).map(c => LamBinding(lam, c))
      }
      frame  = Frame(entryOfStep(Streams.MAIN), config, chain, bindings, Map.empty[String, Callable])
      allOps = steps.flatMap(_.args.collect { case Arg.Fn(spec) => opsOf(spec) }).flatten.distinct
      ops <- allOps.traverse { name =>
        lowerHelper(name, entryOfStep(Streams.MAIN), 0, Mode.Helper).map(c => name -> c)
      }
      frameWithOps = frame.copy(ops = ops.toMap)
      lowered <- steps.traverse { step =>
        val entryName = entryOfStep(step.role)
        step.args.zipWithIndex
          .traverse {
            case (Arg.Scalar(kind), _) => StepArg.Scalar(prim(kind)).success
            case (Arg.Array(kind), _)  => StepArg.Array(prim(kind)).success
            case (Arg.Forward(name), i) =>
              lowerHelper(name, entryName, i, Mode.Site).map(StepArg.Fn(_))
            case (Arg.Fn(spec), i) =>
              program(frameWithOps, s"stream_${step.role}_$i", spec, entryName, i).map(StepArg.Fn(_))
          }
          .map(step -> _)
      }
    } yield lowered
  }
}
