package polyregion.scalalang

import scala.annotation.tailrec
import scala.collection.mutable
import scala.quoted.*

trait ParChain {
  val q: Quotes
  import q.reflect.*
  given Quotes = q

  enum StageKind { case Map, Filter }

  case class Stage(kind: StageKind, fn: Term, to: TypeRepr)

  enum Source {
    case Elements(array: Term, elem: TypeRepr)
    case Indices(range: Term)
  }

  case class Chain(source: Source, stages: List[Stage], context: Term, bindings: List[Definition]) {
    def elem: TypeRepr = stages.lastOption.fold(source match {
      case Source.Elements(_, elem) => elem
      case Source.Indices(_)        => TypeRepr.of[Int]
    })(_.to)
  }

  case class Peeled(term: Term, definitions: List[Definition], wrap: Term => Term)

  object Call {
    def unapply(term: Term): Option[(Symbol, List[TypeTree], List[Term])] = term match {
      case Apply(TypeApply(fn, targs), args) => Some((fn.symbol, targs, args))
      case Apply(fn, args)                   => Some((fn.symbol, Nil, args))
      case _                                 => None
    }
  }

  final def peel(term: Term): Peeled = {
    val definitions = mutable.ListBuffer.empty[Definition]
    val wrappers    = mutable.ListBuffer.empty[Term => Term]

    def go(t: Term): Term = t match {
      case Inlined(call, bs, body) =>
        definitions ++= bs
        val inner = go(body)
        wrappers += ((x: Term) => Inlined(call, bs, x))
        inner
      case Block(stats, body) =>
        stats.foreach {
          case definition: Definition => definitions += definition
          case _                      => ()
        }
        val inner = go(body)
        wrappers += ((x: Term) => Block(stats, x))
        inner
      case Typed(body, _) => go(body)
      case other          => other
    }

    val base = go(term)
    Peeled(base, definitions.toList, out => wrappers.foldLeft(out)((acc, wrap) => wrap(acc)))
  }

  @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
  final def collectArgs(term: Term): (Term, List[TypeTree], List[List[Term]]) = {
    @tailrec def go(cur: Term, tas: List[TypeTree], ass: List[List[Term]]): (Term, List[TypeTree], List[List[Term]]) =
      cur match {
        case Apply(f, xs)     => go(f, tas, xs :: ass)
        case TypeApply(f, ts) => go(f, ts ::: tas, ass)
        case other            => (other, tas, ass)
      }
    go(term, Nil, Nil)
  }

  def unsupported(tree: Tree): Nothing =
    report.errorAndAbort(
      s"a .par chain must be a single expression ending in a terminal operation, found `${tree.show}`",
      tree.pos
    )

  def decode(chain: Term): Chain = {
    val module   = Symbol.requiredModule("polyregion.par.stages")
    val array    = module.declaredMethod("array").head
    val range    = module.declaredMethod("range").head
    val on       = module.declaredMethod("on").head
    val map      = module.declaredMethod("map").head
    val filter   = module.declaredMethod("filter").head
    val bindings = mutable.ListBuffer.empty[Definition]
    val contexts = mutable.ListBuffer.empty[Term]

    def go(term: Term): (Source, List[Stage], Term) = {
      val peeled = peel(term)
      bindings ++= peeled.definitions
      peeled.term match {
        case Call(sym, targs, List(xs, context)) if sym == array => (Source.Elements(xs, targs.head.tpe), Nil, context)
        case Call(sym, _, List(xs, context)) if sym == range     => (Source.Indices(xs), Nil, context)
        case Call(sym, _, List(prev, context)) if sym == on =>
          contexts += context
          if (contexts.size > 1)
            report.errorAndAbort("a .par chain selects its context once", context.pos)
          val (source, stages, _) = go(prev)
          (source, stages, context)
        case Call(sym, targs, List(prev, fn)) if sym == map =>
          val (source, stages, context) = go(prev)
          (source, stages :+ Stage(StageKind.Map, fn, targs(1).tpe), context)
        case Call(sym, targs, List(prev, fn)) if sym == filter =>
          val (source, stages, context) = go(prev)
          (source, stages :+ Stage(StageKind.Filter, fn, targs.head.tpe), context)
        case other => unsupported(other)
      }
    }

    val (source, stages, context) = go(chain)
    Chain(source, stages, context, bindings.toList)
  }
}
