package polyregion.scalalang

import cats.kernel.Monoid
import polyregion.ast.{PolyAST as p, *}
import polyregion.scalalang.intrinsics

import scala.annotation.targetName
import scala.collection.immutable.Range
import scala.collection.mutable
import scala.quoted.Quotes

class Quoted(val underlying: Quotes) {

  import underlying.reflect.*
  export underlying.reflect.*
  given Quotes = underlying

  private val writableStructs: mutable.Set[p.Sym] = mutable.Set.empty
  def markWritable(sym: p.Sym): Unit              = writableStructs += sym
  def isWritable(sym: p.Sym): Boolean             = writableStructs(sym)

  def rangeRepr: TypeRepr     = TypeRepr.of[Range]
  def rangeInfoRepr: TypeRepr = TypeRepr.of[RangeOps.Info]

  def binaryName(sym: Symbol): String = {
    val owner      = sym.maybeOwner
    val ownerFlags = owner.flags
    val ownerName  = owner.fullName
    val base       = sym.name.stripSuffix("$")
    val self       = if (sym.flags.is(Flags.Module)) "$" else ""
    if (owner.isNoSymbol) base + self
    else if (ownerFlags.is(Flags.Package))
      (if (ownerName.startsWith("<")) base else s"$ownerName.$base") + self
    else if (sym.isClassDef && ownerFlags.is(Flags.Module)) {
      val o = binaryName(owner)
      (if (o.endsWith("$")) o + base else s"$o$$$base") + self
    } else binaryName(owner) + "$" + base + self
  }

  def isStaticallyNested(sym: Symbol): Boolean = {
    val owner      = sym.maybeOwner
    val ownerFlags = owner.flags
    !owner.isNoSymbol && (ownerFlags.is(Flags.Package) ||
      (owner.isClassDef && ownerFlags.is(Flags.Module) && isStaticallyNested(owner)))
  }

  // // TODO rename to FnScope
  // case class FnDependencies(
  //     clss: Map[p.Sym, p.StructDef] = Map.empty,  // external class defs
  //     defs: Map[p.Signature, DefDef] = Map.empty, // external def defs
  //     vars: Map[p.Named, Ref] = Map.empty         // external val defs
  // )

  enum ClassKind {
    case Object, Class
  }

  type ClsWitnesses = Map[Symbol, Set[p.Type.Struct]]
  type FnWitnesses  = Map[Symbol, Set[p.Expr.Invoke]]
  type Retyped      = (Option[p.Expr], p.Type)

  // TODO everything here can be a Set as we don't need the rhs
  case class Dependencies(
      modules: Map[Symbol, p.Type.Struct] = Map.empty,
      classes: ClsWitnesses = Map.empty,
      functions: FnWitnesses = Map.empty,
      resolvedFunctions: List[p.Function] = Nil
  ) {
    @targetName("witness_module")
    def witness(x: Symbol, tpe: p.Type.Struct): Dependencies = copy(modules = modules + (x -> tpe))
    def witness(x: ClassDef, application: p.Type.Struct): Dependencies = {
      val sym      = x.symbol
      val fullName = sym.fullName
      if (TypeRepr.of[intrinsics.type].typeSymbol.fullName == fullName) {
        this
      } else if (sym.flags.is(Flags.Module)) {
        report.errorAndAbort(s"Witness illegal module ClassDef $sym ($fullName)")
      } else {
        copy(classes = classes.updatedWith(sym) {
          case Some(ivks) => Some(ivks + application)
          case None       => Some(Set(application))
        })
      }
    }

    def witness(x: DefDef, application: p.Expr.Invoke): Dependencies =
      copy(functions = functions.updatedWith(x.symbol) {
        case Some(ivks) => Some(ivks + application)
        case None       => Some(Set(application))
      })

    def witness(f: p.Function): Dependencies = copy(resolvedFunctions = f :: resolvedFunctions)
  }

  given Monoid[Dependencies] = Monoid.instance(
    Dependencies(),
    (x, y) =>
      Dependencies(
        x.modules ++ y.modules,
        x.classes ++ y.classes,
        x.functions ++ y.functions,
        x.resolvedFunctions ++ y.resolvedFunctions
      )
  )

  def safeShow(t: Tree): String = scala.util.Try(t.show).getOrElse(t.toString)

  // TODO rename to RemapContext
  case class RemapContext(
      root: Symbol,
      depth: Int = 0,                  // ref depth
      traces: List[Tree] = List.empty, // debug

      refs: Map[Symbol, p.Expr] = Map.empty, // ident/select table
      names: Map[Symbol, Int] = Map.empty,
      closures: Map[Symbol, DefDef] = Map.empty,
      invokeCaptures: Map[Symbol, List[p.Term]] = Map.empty,
      fnNames: Map[Symbol, p.Sym] = Map.empty,
      deps: Dependencies = Dependencies(),
      stmts: List[p.Stmt] = List.empty, // fn statements
      deferred: List[p.Stmt] = Nil,
      thisCls: Option[(ClassDef, p.Type.Struct)] = None,
      tempCount: Int = 0
//      symbolDefMap: Map[Symbol, Definition] = Map.empty
  ) {
    @targetName("trace_tree")
    infix def !!(t: Tree): RemapContext = copy(traces = t :: traces)
    def down(t: Tree): RemapContext     = !!(t).copy(depth = depth + 1)
    def named(tpe: p.Type): p.Named     = p.Named(s"_v$depth", tpe)

    @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
    def freshNamed(tpe: p.Type): (p.Named, RemapContext) =
      (p.Named(s"_e$tempCount", tpe), copy(tempCount = tempCount + 1))

    @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
    def mkName(s: Symbol): (String, RemapContext) = {
      def indexedName(ord: Int) = ord match {
        case 0 => s.name
        case n => s"${s.name}_$n"
      }
      names.get(s) match {
        case Some(n) => (indexedName(n), this)
        case None    =>
          // New symbol, look for name collisions if any and generate new name with a higher ordinal
          val newOrdinal = names
            .collect { case (k, n) if k.name == s.name => n }
            .maxOption
            .fold(0)(_ + 1)
          (indexedName(newOrdinal), copy(names = names + (s -> newOrdinal)))
      }
    }

    @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
    def bindParams(params: List[(ValDef, p.Named)]): (List[(ValDef, p.Named)], RemapContext) = {
      val (bound, c) = params.foldLeft(Vector.empty[(ValDef, p.Named)] -> this) { case ((acc, c), (arg, named)) =>
        val (name, c0) = c.mkName(arg.symbol)
        (acc :+ (arg -> named.copy(symbol = name))) -> c0
      }
      bound.toList -> c
    }

    // FIXME symbolDefMap should not required any more, it's for solving the non-existent issue
    // where definitions appear in implementation of a macro which can't happen user code.
//    def findDefTree(s: Symbol): Option[Definition] = symbolDefMap.get(s)
//    def withDefs(x: Tree): RemapContext            = withDefs(x :: Nil)
//    def withDefs(xs: List[Tree]): RemapContext = copy(symbolDefMap =
//      symbolDefMap ++
//        xs.flatMap(collectTree(_) {
//          case d: Definition => (d.symbol -> d) :: Nil
//          case _             => Nil
//        }).toMap
//    )

    def withInvokeCapture(s: Symbol, xs: List[p.Term]): RemapContext =
      copy(invokeCaptures = invokeCaptures + (s -> xs))

    def withClosure(s: Symbol, dd: DefDef): RemapContext =
      copy(closures = closures + (s -> dd))

    def fnSym(s: Symbol): p.Sym = fnNames.getOrElse(s, p.Sym(s.fullName))

    def withFnName(s: Symbol): RemapContext =
      if (fnNames.contains(s)) this
      else {
        val base    = s.fullName
        val ordinal = fnNames.keys.count(_.fullName == base)
        copy(fnNames = fnNames + (s -> p.Sym(if (ordinal == 0) base else s"$base$$$ordinal")))
      }

    def noStmts: RemapContext = copy(stmts = Nil)
    // def mark(s: p.Signature, d: DefDef) = copy(defs = defs + (s -> d))
    @targetName("append_stmts")
    infix def ::=(xs: p.Stmt*): RemapContext = copy(stmts = stmts ++ xs)
//    infix def withFunction(xs: p.Function*): RemapContext                  = copy(functions = functions ++ xs)
    def replaceStmts(xs: Seq[p.Stmt]): RemapContext               = copy(stmts = xs.toList)
    def updateDeps(f: Dependencies => Dependencies): RemapContext = copy(deps = f(deps))

    def bindThis(x: ClassDef, tpe: p.Type.Struct): Result[RemapContext] = thisCls match {
      case None => updateDeps(_.witness(x, tpe)).copy(thisCls = Some(x -> tpe)).success
      case Some((oldSym, oldTpe)) if oldSym == x && oldTpe == tpe => this.success
      case Some((oldSym, oldTpe)) => s"Cannot witness different this type: $oldSym != $x ($oldTpe != $tpe)".fail
    }

    def fail[A](reason: String): Result[A] =
      s"""[depth=$depth] $reason
		 |[Refs]:
		 |  -> ${refs.mkString("\n  -> ")}
		 |[Trace]
		 |  ->${traces.map(x => s"${safeShow(x)} -> $x".indent_(1)).mkString("---\n  ->")}
		 |[Stmts]
		 |  ->${stmts.map(_.repr.indent_(1)).mkString("  ->")}""".stripMargin.fail[A]

    // def deps = FnDependencies( )

  }

  // given Monoid[RemapContext] = Monoid.instance(
  //   RemapContext(),
  //   (x, y) =>
  //     RemapContext(
  //       x.depth + y.depth,
  //       x.traces ::: y.traces,
  //       x.refs ++ y.refs,
  //       x.clss ++ y.clss,
  //       x.defs ++ y.defs,
  //       x.stmts ::: y.stmts
  //     )
  // )

  def collectTree[A](in: Tree)(f: Tree => List[A]): List[A] =
    f(in) ::: TreeCollector(f).foldOverTree(Nil, in)(Symbol.noSymbol)

  private class TreeCollector[A](f: Tree => List[A]) extends TreeAccumulator[List[A]] {
    def foldTree(xs: List[A], tree: Tree)(owner: Symbol): List[A] =
      foldOverTree(f(tree) ::: xs, tree)(owner)
  }

}
