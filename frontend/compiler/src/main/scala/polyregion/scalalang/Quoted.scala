package polyregion.scalalang

import cats.kernel.Monoid
import polyregion.ast.{PolyAST as p, *}
import polyregion.scalalang.intrinsics

import scala.annotation.targetName
import scala.collection.mutable
import scala.quoted.Quotes

class Quoted(val underlying: Quotes) {

  import underlying.reflect.*
  export underlying.reflect.*
  given Quotes = underlying

  private val writableStructs: mutable.Set[p.Sym] = mutable.Set.empty
  def markWritable(sym: p.Sym): Unit              = writableStructs += sym
  def isWritable(sym: p.Sym): Boolean             = writableStructs(sym)

  private val localFunctions: mutable.Set[p.Sym] = mutable.Set.empty
  def markLocal(sym: p.Sym): Unit                = localFunctions += sym
  def isLocal(sym: p.Sym): Boolean               = localFunctions(sym)

  // a class defined in the macro argument has only a signature stub behind `Symbol.tree`
  private val macroClasses: mutable.Map[Symbol, ClassDef] = mutable.Map.empty
  def markMacroClass(cd: ClassDef): Unit                  = macroClasses(cd.symbol) = cd
  def classTree(sym: Symbol): Option[Tree] =
    macroClasses.get(sym).orElse(scala.util.Try(sym.tree).toOption)

  // the source class that a macro argument class was inlined from is never instantiated by the kernel
  def isInlinedAway(sym: Symbol): Boolean = {
    def span(s: Symbol) = scala.util.Try(s.pos.map(x => (x.sourceFile.path, x.start, x.end))).toOption.flatten
    !macroClasses.contains(sym) && span(sym).exists(at => macroClasses.keys.exists(span(_).contains(at)))
  }

  def isHostSequence(tpe: TypeRepr): Boolean = tpe <:< TypeRepr.of[scala.collection.immutable.IndexedSeq[?]]

  // two methods can each have a local def of the same name, which `fullName` does not tell apart
  def fnName(sym: Symbol): p.Sym =
    List
      .unfold(sym.maybeOwner)(s => Option.when(!s.isNoSymbol && !s.isClassDef)((s, s.maybeOwner)))
      .filter(_.isDefDef)
      .reverse match {
      case Nil             => p.Sym(sym.fullName)
      case method :: inner => p.Sym((method.fullName :: inner.map(_.name) ::: sym.name :: Nil).mkString("."))
    }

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

  enum ClassKind {
    case Object, Class
  }

  type ClsWitnesses = Map[Symbol, Set[p.Type.Struct]]
  type FnWitnesses  = Map[Symbol, Set[p.Expr.Invoke]]
  type Retyped      = (Option[p.Expr], p.Type)

  case class FnSignature(
      signature: p.Signature,
      rtn: Retyped,
      witness: ClsWitnesses,
      args: List[(ValDef, p.Named)],
      receiver: Option[p.Named],
      owner: p.Type,
      context: RemapContext
  )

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

  case class RemapContext(
      root: Symbol,
      depth: Int = 0,
      traces: List[Tree] = List.empty,
      refs: Map[Symbol, p.Expr] = Map.empty,
      names: Map[Symbol, Int] = Map.empty,
      closures: Map[Symbol, DefDef] = Map.empty,
      invokeCaptures: Map[Symbol, List[p.Term]] = Map.empty,
      fnNames: Map[Symbol, p.Sym] = Map.empty,
      deps: Dependencies = Dependencies(),
      stmts: List[p.Stmt] = List.empty,
      deferred: List[p.Stmt] = Nil,
      thisCls: Option[(ClassDef, p.Type.Struct)] = None,
      tempCount: Int = 0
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
        case None =>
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

    def withInvokeCapture(s: Symbol, xs: List[p.Term]): RemapContext =
      copy(invokeCaptures = invokeCaptures + (s -> xs))

    def withClosure(s: Symbol, dd: DefDef): RemapContext =
      copy(closures = closures + (s -> dd))

    def fnSym(s: Symbol): p.Sym = fnNames.getOrElse(s, fnName(s))

    def withFnName(s: Symbol): RemapContext =
      if (fnNames.contains(s)) this
      else {
        val base    = fnName(s)
        val ordinal = fnNames.keys.count(fnName(_) == base)
        val name    = if (ordinal == 0) base else p.Sym(base.fqn.init :+ s"${base.last}$$$ordinal")
        copy(fnNames = fnNames + (s -> name))
      }

    def noStmts: RemapContext = copy(stmts = Nil)
    @targetName("append_stmts")
    infix def ::=(xs: p.Stmt*): RemapContext                      = copy(stmts = stmts ++ xs)
    def replaceStmts(xs: Seq[p.Stmt]): RemapContext               = copy(stmts = xs.toList)
    def updateDeps(f: Dependencies => Dependencies): RemapContext = copy(deps = f(deps))

    def bindThis(x: ClassDef, tpe: p.Type.Struct): Result[RemapContext] = thisCls match {
      case None => updateDeps(_.witness(x, tpe)).copy(thisCls = Some(x -> tpe)).success
      // duplicated trees carry a fresh class symbol for the same class, so the struct type decides identity
      case Some((_, oldTpe)) if oldTpe == tpe => this.success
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

  }

  def collectTree[A](in: Tree)(f: Tree => List[A]): List[A] =
    f(in) ::: TreeCollector(f).foldOverTree(Nil, in)(Symbol.noSymbol)

  private class TreeCollector[A](f: Tree => List[A]) extends TreeAccumulator[List[A]] {
    def foldTree(xs: List[A], tree: Tree)(owner: Symbol): List[A] =
      foldOverTree(f(tree) ::: xs, tree)(owner)
  }

}
