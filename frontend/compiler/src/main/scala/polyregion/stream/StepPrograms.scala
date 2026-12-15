package polyregion.stream

import cats.syntax.all.*
import polyregion.ast.pass.PluginEntry
import polyregion.ast.{PolyAST as p, *}
import polyregion.intrinsic.IntrinsicTable
import polyregion.javalang.{LaunchDescriptor, Streams}
import polyregion.jvm.Prim
import polyregion.launch.LoweredCallable.{EmittedCodecs, EnvField, Inexpressible, Inputs, Mode, Param}
import polyregion.launch.{Assembly, CompileOptions, LoweredCallable, Operand}
import Steps.{Arg, Leaf, Origin, Step, StepFunction}
import Chain.{Combiner, Source, Stage}
import StaticMethods.Callable

import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import scala.annotation.tailrec
import scala.collection.mutable

case class LoweredStep(step: Step, operands: List[Operand[LaunchDescriptor.Source]]) {

  def assembly(options: CompileOptions, key: String, sourceFile: String): Result[Assembly] =
    Assembly.Identity
      .parse(step.identity)
      .map(
        Assembly(
          options,
          Streams.siteName(key, step.role),
          _,
          operands,
          step.result.map(StepPrograms.prim(_)),
          None,
          sourceFile
        )
      )
}

object StepPrograms {

  case class Binding(lam: Chain.Lam, callable: Callable) {
    @SuppressWarnings(Array("scalafix:NoPackagePrivate.package-private"))
    private[stream] def statics: List[(p.Named, String)] =
      callable.function.args.drop(lam.params).flatMap(arg => arg.named.origin.source.map(arg.named -> _))
  }

  def prim(kind: Char): ScalarTypes.JvmPrim = ScalarTypes.jvmPrimOfCode(kind).get

  private def tpe(kind: Char): p.Type = if (kind == 'V') p.Type.Unit0 else prim(kind).tpe

  private def pointer(kind: Char): p.Type = p.Type.Ptr(tpe(kind), p.Type.Space.Global)

  private def digest(text: String): String = {
    val sha = MessageDigest.getInstance("SHA-1").digest(text.getBytes(StandardCharsets.UTF_8))
    sha.take(8).map(b => f"${b & 0xff}%02x").mkString
  }

  def provisionalKey(chain: Chain): String = digest(s"${chain.shape}|${chain.lams.map(_.key).mkString(",")}")

  def finalKey(provisional: String, lowered: List[LoweredStep]): String =
    digest(
      (provisional :: lowered.map { case LoweredStep(step, operands) =>
        val parts = operands.map {
          case Operand.Callable(c) => s"${c.function}|${c.dependencies}|${c.environment}|${c.defs}|${c.result}"
          case other               => other.argument.toString
        }
        s"${step.role}:${step.identity}:${step.result}:${parts.mkString(",")}"
      }).mkString("\n")
    )

  private def exported(callable: Callable): Callable =
    callable.copy(function =
      callable.function.copy(
        decl = callable.function.decl.copy(affinity = p.Function.Affinity.Offload),
        visibility = p.Function.Visibility.Exported
      )
    )

  def lower(options: CompileOptions, key: String, chain: Chain, bindings: List[Binding]): Result[List[LoweredStep]] = {
    val steps     = Steps.of(chain)
    val functions = steps.flatMap(_.args.collect { case Arg.Fn(function) => function })
    for {
      ops <- functions
        .flatMap(opsOf(_))
        .distinct
        .traverse(name => KernelOps.function(options, name).map(op => name -> exported(op)))
      builder = StepPrograms(options, chain, bindings.map(b => b.copy(callable = exported(b.callable))), ops.toMap)
      lowered <- steps.traverse { step =>
        val entryName = Assembly.entryNameOf(Streams.siteName(key, step.role))
        step.args.zipWithIndex
          .traverse {
            case (Arg.Scalar(kind), _) => Operand.Scalar(prim(kind)).success
            case (Arg.Array(kind), _)  => Operand.Array(prim(kind)).success
            case (Arg.Op(name), _)     => KernelOps.argument(options, name, entryName).map(Operand.Callable(_))
            case (Arg.Fn(function), i) =>
              builder.callable(s"stream_${step.role}_$i", function, s"${entryName}_callable$i").map(Operand.Callable(_))
          }
          .map(LoweredStep(step, _))
      }
    } yield lowered
  }

  private val BlockOps = List("blockFrom", "blockTo", "ltJ", "sumJ", "slot", "putJ")

  private def opsOf(function: StepFunction): List[String] = {
    def leafOps(leaf: Leaf): List[String] = leaf match {
      case Leaf.Widen                                             => List("widenI")
      case Leaf.Bit(_)                                            => List("bit")
      case Leaf.NotBit(_)                                         => List("notBit")
      case Leaf.Identity | Leaf.One | Leaf.True | Leaf.Consume(_) => Nil
    }
    def narrow(what: String, kind: Char): List[String] =
      Option.when(Streams.held(kind) != kind)(s"$what$kind").toList
    function match {
      case StepFunction.Binary(kind = kind) => narrow("take", kind) ::: narrow("hold", kind)
      case StepFunction.Element(kind = kind, stages = stages, leaf = leaf) =>
        narrow("take", kind) ::: leafOps(leaf) ::: narrow("hold", Stage.result(kind, stages))
      case StepFunction.Index(origin = origin, stages = stages, leaf = leaf) =>
        origin.readOp.toList ::: leafOps(leaf) ::: narrow("hold", Stage.result(origin.elem, stages))
      case StepFunction.CompensatedSums(origin = origin) =>
        origin.readOp.toList ::: List("compensation", "compensated", "sumD", "putD") ::: BlockOps
      case StepFunction.Extrema(origin = origin, combiner = combiner, kind = kind) =>
        origin.readOp.toList ::: List(combiner.kernelOp(kind), s"put$kind") ::: BlockOps
    }
  }

  private def neutralOf(combiner: Combiner, kind: Char): p.Term = {
    val highest = combiner == Combiner.Min
    (combiner, kind) match {
      case (Combiner.Least, 'D') => p.Term.Float64Const(Double.NaN)
      case (Combiner.Least, 'F') => p.Term.Float32Const(Float.NaN)
      case (_, 'I')              => p.Term.IntS32Const(if (highest) Int.MaxValue else Int.MinValue)
      case (_, 'J')              => p.Term.IntS64Const(if (highest) Long.MaxValue else Long.MinValue)
      case (_, 'D') => p.Term.Float64Const(if (highest) Double.PositiveInfinity else Double.NegativeInfinity)
      case _        => p.Term.Float32Const(if (highest) Float.PositiveInfinity else Float.NegativeInfinity)
    }
  }

  private class Names {
    private val taken = mutable.Set.empty[String]
    private val ids   = Iterator.from(0)

    def fresh(tpe: p.Type): p.Named = p.Named(s"_v${ids.next()}", tpe)

    def named(base: String, tpe: p.Type): p.Named = {
      @tailrec
      def go(candidate: String, i: Int): String =
        if (taken.add(candidate)) candidate else go(s"$base$$$i", i + 1)
      p.Named(go(base, 1), tpe)
    }
  }

  private def term(named: p.Named): p.Term.Select = p.Term.Select(named, Nil, named.tpe)

  private class Emit(names: Names) {
    private val stmts = List.newBuilder[p.Stmt]

    def result: List[p.Stmt] = stmts.result()

    def block(f: Emit => Unit): List[p.Stmt] = {
      val inner = Emit(names)
      f(inner)
      inner.result
    }

    def add(stmt: p.Stmt): Unit = stmts += stmt

    def bind(expr: p.Expr): p.Term = expr match {
      case p.Expr.Alias(term) => term
      case other =>
        val value = names.fresh(other.tpe)
        add(p.Stmt.Var(value, Some(other)))
        term(value)
    }

    def run(expr: p.Expr): Unit = { bind(expr); () }

    def ret(expr: p.Expr): Unit = add(p.Stmt.Return(p.Expr.Alias(bind(expr))))

    def variable(base: String, initial: p.Term): p.Term.Select = {
      val named = names.named(base, initial.tpe)
      add(p.Stmt.Var(named, Some(p.Expr.Alias(initial)), isMutable = true))
      term(named)
    }

    def assign(target: p.Term.Select, expr: p.Expr): Unit = add(p.Stmt.Mut(target, p.Expr.Alias(bind(expr))))
  }

  // every step takes the source, a neutral value, the captures of every lambda, then any output arrays
  private case class Layout(
      origin: p.Term,
      neutral: p.Term,
      captures: List[p.Term],
      outputs: List[p.Term],
      trailing: List[p.Term],
      inputs: Inputs,
      args: List[p.Arg]
  )
}

class StepPrograms(
    options: CompileOptions,
    chain: Chain,
    bindings: List[StepPrograms.Binding],
    ops: Map[String, Callable]
) {
  import StepPrograms.*

  private val captured = bindings.flatMap(b => b.callable.function.args.take(b.lam.captured).map(_.named.tpe))
  private val statics  = bindings.flatMap(_.statics)

  private def invoke(function: p.Function, args: List[p.Term]): p.Expr =
    p.Expr.Invoke(p.Type.FnRef(function.name), Nil, None, args, function.rtn)

  private def op(name: String, args: p.Term*): p.Expr = invoke(ops(name).function, args.toList)

  private def take(kind: Char, held: p.Term, em: Emit): p.Term =
    if (Streams.held(kind) == kind) held else em.bind(op(s"take$kind", held))

  private def hold(kind: Char, value: p.Expr, em: Emit): p.Expr =
    if (Streams.held(kind) == kind) value else op(s"hold$kind", em.bind(value))

  private def layout(
      names: Names,
      neutral: Option[Char],
      trailing: List[p.Type],
      outputs: List[p.Type] = Nil
  ): Layout = {
    val source = chain.source match {
      case Source.Array(kind)    => pointer(kind)
      case Source.Range(kind, _) => tpe(kind)
    }
    val leading = source :: tpe(neutral.getOrElse(Streams.NO_NEUTRAL)) :: captured ::: outputs
    val all     = (leading ::: trailing).zipWithIndex.map((tpe, i) => names.named(s"p$i", tpe))
    val lengths = all.zipWithIndex.collect { case (n, i) if n.tpe.isPtr => names.named(s"#len$i", p.Type.IntS32) -> i }
    val (env, in) = all.splitAt(leading.size)
    val fields =
      env.zipWithIndex.map((n, i) =>
        EnvField(n, LoweredCallable.sourceOf(n.tpe, i).getOrElse(LaunchDescriptor.Source.scalar(Prim.INT, i)))
      ) :::
        lengths.map((n, i) => EnvField(n, LaunchDescriptor.Source.length(i))) :::
        statics.map((n, field) => EnvField(n, LaunchDescriptor.Source.staticField(field)))
    val (lams, outs) = env.drop(2).map(term(_)).splitAt(captured.size)
    Layout(
      origin = term(env(0)),
      neutral = term(env(1)),
      captures = lams,
      outputs = outs,
      trailing = in.map(term(_)),
      inputs = Inputs(fields, in.zipWithIndex.map((n, i) => Param(p.Arg(n), i))),
      args = (all ::: lengths.map(_._1) ::: statics.map(_._1)).map(p.Arg(_))
    )
  }

  private def call(lay: Layout, lam: Chain.Lam, args: p.Term*): p.Expr = {
    val (before, binding :: _) = bindings.span(_.lam != lam): @unchecked
    val offset                 = before.map(_.lam.captured).sum
    val captures               = lay.captures.slice(offset, offset + lam.captured)
    invoke(binding.callable.function, captures ::: args.toList ::: binding.statics.map((n, _) => term(n)))
  }

  private def walk(lay: Layout, stages: List[Stage], start: p.Term, em: Emit)(
      keep: (Emit, p.Term) => Unit,
      drop: Emit => Unit
  ): Unit = {
    @tailrec
    def go(rest: List[Stage], current: p.Term): Unit = rest match {
      case Nil                       => keep(em, current)
      case Stage.Map(lam, _) :: tail => go(tail, em.variable("y", em.bind(call(lay, lam, current))))
      case Stage.Filter(lam) :: tail =>
        val kept = em.bind(call(lay, lam, current))
        em.add(p.Stmt.Cond(kept, em.block(walk(lay, tail, current, _)(keep, drop)), em.block(drop)))
    }
    go(stages, start)
  }

  private def returning(lay: Layout, kind: Char, stages: List[Stage], leaf: Leaf, start: p.Term, em: Emit): Unit = {
    def keep(em: Emit, value: p.Term): Unit = leaf match {
      case Leaf.Identity     => em.ret(hold(Stage.result(kind, stages), p.Expr.Alias(value), em))
      case Leaf.Widen        => em.ret(op("widenI", value))
      case Leaf.One          => em.ret(p.Expr.Alias(p.Term.IntS64Const(1L)))
      case Leaf.True         => em.ret(p.Expr.Alias(p.Term.Bool1Const(true)))
      case Leaf.Bit(lam)     => em.ret(op("bit", em.bind(call(lay, lam, value))))
      case Leaf.NotBit(lam)  => em.ret(op("notBit", em.bind(call(lay, lam, value))))
      case Leaf.Consume(lam) => em.run(call(lay, lam, value))
    }
    def drop(em: Emit): Unit = leaf match {
      case Leaf.Consume(_) => ()
      case Leaf.True       => em.ret(p.Expr.Alias(p.Term.Bool1Const(false)))
      case _               => em.ret(p.Expr.Alias(lay.neutral))
    }
    walk(lay, stages, start, em)(keep(_, _), drop(_))
  }

  private def read(lay: Layout, origin: Origin, index: p.Term, em: Emit): p.Term =
    origin.readOp.fold(index) { name =>
      val wide = if (index.tpe == p.Type.IntS32) em.bind(p.Expr.Cast(index, p.Type.IntS64)) else index
      em.variable("x", em.bind(op(name, lay.origin, wide)))
    }

  private def overBlock(lay: Layout, origin: Origin, stages: List[Stage], em: Emit)(
      keep: (Emit, p.Term) => Unit
  ): Unit = {
    val block = lay.trailing.head
    val index = em.variable("j", em.bind(op("blockFrom", block)))
    val to    = em.bind(op("blockTo", lay.neutral, block))
    val more  = em.variable("more", em.bind(op("ltJ", index, to)))
    em.add(
      p.Stmt.While(
        more,
        em.block { loop =>
          walk(lay, stages, read(lay, origin, index, loop), loop)(keep, _ => ())
          loop.assign(index, op("sumJ", index, p.Term.IntS64Const(1L)))
          loop.assign(more, op("ltJ", index, to))
        }
      )
    )
  }

  private def store(lay: Layout, put: String, output: p.Term, width: Int, field: Int, value: p.Term, em: Emit): Unit = {
    val slot = op("slot", lay.trailing.head, p.Term.IntS32Const(width), p.Term.IntS32Const(field))
    em.run(op(put, output, em.bind(slot), value))
  }

  private def body(names: Names, function: StepFunction, em: Emit): Layout = function match {
    case StepFunction.Binary(operator, kind, result, neutral) =>
      val held  = tpe(Streams.held(kind))
      val lay   = layout(names, neutral, List(held, held))
      val value = call(lay, operator, lay.trailing.map(take(kind, _, em))*)
      em.ret(if (value.tpe == tpe(result)) value else hold(kind, value, em))
      lay
    case StepFunction.Element(kind, stages, leaf, _, neutral) =>
      val lay = layout(names, neutral, List(tpe(Streams.held(kind))))
      returning(lay, kind, stages, leaf, take(kind, lay.trailing.head, em), em)
      lay
    case StepFunction.Index(index, origin, stages, leaf, _, neutral) =>
      val lay = layout(names, neutral, List(tpe(index)))
      returning(lay, origin.elem, stages, leaf, read(lay, origin, lay.trailing.head, em), em)
      lay
    case StepFunction.CompensatedSums(origin, stages) =>
      val lay    = layout(names, Some('J'), List(tpe('J')), List(pointer('D')))
      val fields = List("high", "error", "simple", "kept").map(em.variable(_, p.Term.Float64Const(0.0)))
      val List(high, error, simple, kept) = fields: @unchecked
      overBlock(lay, origin, stages, em) { (loop, value) =>
        val delta = loop.bind(op("compensation", high, error, value))
        loop.assign(high, op("compensated", high, error, value))
        loop.assign(error, p.Expr.Alias(delta))
        loop.assign(simple, op("sumD", simple, value))
        loop.assign(kept, op("sumD", kept, p.Term.Float64Const(1.0)))
      }
      fields.zipWithIndex.foreach((field, i) => store(lay, "putD", lay.outputs.head, width = 4, field = i, field, em))
      lay
    case StepFunction.Extrema(origin, stages, combiner, kind) =>
      val lay  = layout(names, Some('J'), List(tpe('J')), List(pointer(kind), pointer('J')))
      val best = em.variable("best", neutralOf(combiner, kind))
      val seen = em.variable("seen", p.Term.IntS64Const(0L))
      overBlock(lay, origin, stages, em) { (loop, value) =>
        loop.assign(best, op(combiner.kernelOp(kind), best, value))
        loop.assign(seen, op("sumJ", seen, p.Term.IntS64Const(1L)))
      }
      store(lay, s"put$kind", lay.outputs(0), width = 2, field = 0, best, em)
      store(lay, "putJ", lay.outputs(1), width = 2, field = 1, seen, em)
      lay
  }

  def callable(name: String, function: StepFunction, symbol: String): Result[Callable] = {
    val names  = Names()
    val em     = Emit(names)
    val result = function.returned
    val lay    = body(names, function, em)
    if (result == 'V') em.ret(p.Expr.Alias(p.Term.Unit0Const))
    val entry = p.Function(
      p.FunctionDecl(p.Sym(name), Nil, None, Nil, Nil, lay.args, tpe(result), p.Function.Affinity.Offload),
      em.result,
      p.Function.Visibility.Exported,
      p.Function.FpMode.Relaxed,
      p.CallConvention.OffloadEntry
    )
    val lams = function.lams.toSet
    val used = bindings.filter(b => lams(b.lam)).map(_.callable) ::: opsOf(function).distinct.map(ops)
    val raw = p.Program(
      Some(entry),
      IntrinsicTable.dedupe(used.flatMap(c => c.function :: c.dependencies)),
      used.flatMap(_.defs).distinct
    )
    for {
      (_, optimised) <- LoweredCallable.optimise(
        Map.empty,
        Map.empty,
        Map.empty,
        raw,
        entry,
        name,
        PluginEntry.defaultLog
      )
      finalEntry <- optimised.entry.toRight(Inexpressible(s"staged `$name` lost its entry"))
      callable <- LoweredCallable.of(
        options,
        symbol,
        Mode.Callable,
        finalEntry,
        optimised,
        Option.when(result != 'V')(prim(result)),
        EmittedCodecs(Nil, Nil),
        lay.inputs,
        Nil
      )
    } yield callable
  }
}
