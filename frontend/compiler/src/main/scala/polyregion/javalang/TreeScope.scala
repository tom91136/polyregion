package polyregion.javalang

import cats.Monoid
import cats.data.{Chain, WriterT}
import com.sun.source.tree.*
import com.sun.tools.javac.code.Symbol as JSymbol
import com.sun.tools.javac.util.Context
import polyregion.ast.pass.Devirtualise.DispatchTarget
import polyregion.ast.{PolyAST as p, *}
import polyregion.bytecode.{BytecodeResolver, Lowering, MethodRef}

import javax.lang.model.element.TypeElement
import javax.lang.model.util.{Elements, Types}
import scala.annotation.tailrec
import scala.collection.immutable.{ListSet, VectorMap}
import scala.collection.mutable

private object TreeScope {

  import TreeSymbols.*

  case class HiddenParams(
      statics: Map[JSymbol.MethodSymbol, List[JSymbol.VarSymbol]],
      lengths: Map[JSymbol.MethodSymbol, List[Int]]
  )

  // everything one lowering pass over an entry reads; `hidden` is empty in the exploring pass
  case class Inputs(
      localTrees: Map[JSymbol.MethodSymbol, MethodTree],
      methodTable: Map[String, MethodTree],
      classTable: Map[String, TypeElement],
      elements: Elements,
      types: Types,
      capturedClosures: Map[JSymbol, Closure],
      classBytes: BytecodeResolver.ClassBytes,
      context: Option[Context],
      hidden: Option[HiddenParams]
  ) {
    def treeOf(sym: JSymbol.MethodSymbol): Option[MethodTree] =
      localTrees.get(sym).orElse(methodTable.get(methodKey(sym, types))).filter(bodied(_))

    // javac adds synthetic constructor params, so a call site may name a different symbol than the declaration
    def ctorOf(owner: JSymbol.ClassSymbol, arity: Int): Option[MethodTree] =
      localTrees.collectFirst {
        case (s, t) if s.owner == owner && s.name.toString == "<init>" && bodied(t) && t.getParameters.size == arity =>
          t
      }
  }

  class Names {
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private var index  = 0
    private val issued = mutable.Set.empty[String]

    def fresh(tpe: p.Type): p.Named = {
      val named = p.Named(s"_v$index", tpe)
      index += 1
      named
    }

    // Java scopes nest and PolyAST bodies do not, so disjoint `for (int i ...)` loops would trip the verifier
    def uniqueName(base: String): String = {
      @tailrec def go(candidate: String, i: Int): String =
        if (issued.add(candidate)) candidate else go(s"$base$$$i", i + 1)
      go(base, 1)
    }
  }

  case class Closure(impl: JSymbol.MethodSymbol, captures: List[Either[p.Term, Closure]])

  @SuppressWarnings(Array("bonsai:identical-cases"))
  enum RowLength {
    case Uniform(len: p.Term)
    case PerRow(lens: p.Term)
  }

  case class LoopCtx(
      update: List[ExpressionStatementTree],
      reeval: List[p.Stmt],
      viaLabel: Option[LabelCtx] = None
  )

  case class LabelCtx(name: String, brk: p.Term.Select, cnt: p.Term.Select)

  object Findings {
    val empty: Findings = Findings()

    private def merge[K, V](x: VectorMap[K, V], y: VectorMap[K, V])(f: (V, V) => V): VectorMap[K, V] =
      y.foldLeft(x) { case (acc, (k, v)) => acc.updated(k, acc.get(k).fold(v)(f(_, v))) }

    given Monoid[Findings] with {
      def empty: Findings = Findings.empty
      def combine(x: Findings, y: Findings): Findings = Findings(
        fnSyms = x.fnSyms ++ y.fnSyms,
        bytecodeRoots = x.bytecodeRoots ++ y.bytecodeRoots,
        nativeFns = x.nativeFns ++ y.nativeFns,
        dispatchClasses = x.dispatchClasses ++ y.dispatchClasses,
        owners = merge(x.owners, y.owners)(_ ++ _),
        dispatch = merge(x.dispatch, y.dispatch)(_ ++ _),
        witnessed = x.witnessed ++ y.witnessed,
        outerRefs = x.outerRefs ++ y.outerRefs,
        directStatics = merge(x.directStatics, y.directStatics)(_ ++ _),
        callees = merge(x.callees, y.callees)(_ ++ _),
        measuredParams = merge(x.measuredParams, y.measuredParams)(_ ++ _),
        lengthFlows = merge(x.lengthFlows, y.lengthFlows)(_ ++ _),
        newArrayLengths = merge(x.newArrayLengths, y.newArrayLengths)((a, _) => a),
        newRowLengths = merge(x.newRowLengths, y.newRowLengths)((a, _) => a)
      )
    }
  }

  // Ptr drops a Java array's length, so a callee measuring an array parameter takes the count alongside it
  case class Findings(
      fnSyms: ListSet[JSymbol.MethodSymbol] = ListSet.empty,
      bytecodeRoots: ListSet[MethodRef] = ListSet.empty,
      nativeFns: ListSet[p.Function] = ListSet.empty,
      dispatchClasses: ListSet[TypeElement] = ListSet.empty,
      owners: VectorMap[p.Sym, ListSet[p.Sym]] = VectorMap.empty,
      dispatch: VectorMap[p.Sym, ListSet[List[DispatchTarget]]] = VectorMap.empty,
      witnessed: ListSet[TypeElement] = ListSet.empty,
      outerRefs: ListSet[(String, String)] = ListSet.empty,
      directStatics: VectorMap[JSymbol.MethodSymbol, ListSet[JSymbol.VarSymbol]] = VectorMap.empty,
      callees: VectorMap[JSymbol.MethodSymbol, ListSet[JSymbol.MethodSymbol]] = VectorMap.empty,
      measuredParams: VectorMap[JSymbol.MethodSymbol, ListSet[Int]] = VectorMap.empty,
      lengthFlows: VectorMap[JSymbol.MethodSymbol, ListSet[(JSymbol.MethodSymbol, Int, Int)]] = VectorMap.empty,
      newArrayLengths: VectorMap[Tree, p.Term] = VectorMap.empty,
      newRowLengths: VectorMap[Tree, RowLength] = VectorMap.empty
  )

  case class Scope(
      inputs: Inputs,
      names: Names,
      self: JSymbol.MethodSymbol,
      rtnType: p.Type,
      receiver: Option[p.Named] = None,
      loops: List[LoopCtx] = Nil,
      labels: List[LabelCtx] = Nil,
      yieldTarget: Option[(p.Term.Select, Int)] = None,
      inlining: Set[JSymbol.MethodSymbol] = Set.empty,
      locals: Map[JSymbol, p.Named] = Map.empty,
      paramOf: Map[JSymbol, Int] = Map.empty,
      arrayLengths: Map[JSymbol, p.Term] = Map.empty,
      rowLengths: Map[JSymbol, RowLength] = Map.empty,
      closures: Map[JSymbol, Closure] = Map.empty,
      staticFields: VectorMap[JSymbol.VarSymbol, p.Named] = VectorMap.empty,
      known: Findings = Findings.empty
  ) {
    def fresh(tpe: p.Type): p.Named      = names.fresh(tpe)
    def uniqueName(base: String): String = names.uniqueName(base)
    def exploring: Boolean               = inputs.hidden.isEmpty
    def staticParamsOf(sym: JSymbol.MethodSymbol): List[JSymbol.VarSymbol] =
      inputs.hidden.fold(Nil)(_.statics.getOrElse(sym, Nil))
    def lengthParamsOf(sym: JSymbol.MethodSymbol): List[Int] =
      inputs.hidden.fold(Nil)(_.lengths.getOrElse(sym, Nil))
    def isInlining(sym: JSymbol.MethodSymbol): Boolean = inlining.contains(sym)
    def thisOpt: Option[p.Named]                       = receiver
    def enclosingLoop: Option[LoopCtx]                 = loops.headOption
    def loopDepth: Int                                 = loops.size
    def activeLabels: List[LabelCtx]                   = labels
    def labelled(name: String): Option[LabelCtx]       = labels.find(_.name == name)
    def enclosingYield: Option[(p.Term.Select, Int)]   = yieldTarget
  }

  // statements lowered so far travel beside the findings, never in Scope.known
  type Output = (Chain[p.Stmt], Findings)

  object Lower {
    def pure[A](a: A): Lower[A] = Lowering.pure(a)
  }

  type Lower[A] = Lowering.Of[Output, A]

  export Lowering.{lowerAll, lowerEach}

  extension [A](r: Result[A]) def lower: Lower[A] = Lowering.lift(r)

  def emit(s: p.Stmt): Lower[Unit] = Lowering.record((Chain.one(s), Findings.empty))

  def emitAll(ss: List[p.Stmt]): Lower[Unit] = Lowering.record((Chain.fromSeq(ss), Findings.empty))

  def found(f: Findings): Lower[Unit] = Lowering.record((Chain.empty, f))

  def listen[A](a: Lower[A]): Lower[(Findings, A)] =
    WriterT(a.run.map { case (o @ (_, facts), v) => (o, (facts, v)) })

  def nested[A](l: Lower[A]): Lower[(List[p.Stmt], A)] =
    WriterT(l.run.map { case ((stmts, facts), a) => ((Chain.empty, facts), (stmts.toList, a)) })
}
