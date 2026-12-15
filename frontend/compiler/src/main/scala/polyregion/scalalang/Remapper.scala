package polyregion.scalalang

import cats.syntax.all.*
import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*
import polyregion.ast.pass.Devirtualise
import polyregion.intrinsic.IntrinsicTable

import scala.annotation.tailrec
import scala.util.Try

object Remapper {

  private val RefEquality = Set("java.lang.Object.eq", "java.lang.Object.ne")

  private def isClassLazyVal(using q: Quoted)(v: q.ValDef): Boolean = {
    val sym = v.symbol
    sym.flags.is(q.Flags.Lazy) && sym.owner.isClassDef
  }

  private def isJavaStatic(using q: Quoted)(sym: q.Symbol): Boolean = {
    val flags = sym.flags
    flags.is(q.Flags.JavaDefined) && flags.is(q.Flags.JavaStatic) && sym.isDefDef
  }

  private def fullyApplyGenExec(exec: p.Type.Exec, tpeArgs: List[p.Type]): p.Type.Exec = {
    val tpeTable = exec.tpeVars.map(_.name).zip(tpeArgs).toMap
    def resolve(t: p.Type): p.Type = t match {
      case v @ p.Type.Var(name, _) =>
        tpeTable.getOrElse(name, v)
      case p.Type.Struct(name, args) =>
        p.Type.Struct(name, args.map(resolve(_)))
      case p.Type.Ptr(comp, space)         => p.Type.Ptr(resolve(comp), space)
      case p.Type.Arr(comp, length, space) => p.Type.Arr(resolve(comp), length, space)
      case p.Type.Exec(innerVars, args, rtn) =>
        p.Type.Exec(innerVars, args.map(resolve(_)), resolve(rtn))
      case x => x
    }
    p.Type.Exec(Nil, exec.args.map(resolve(_)), resolve(exec.rtn))
  }

  @tailrec private def collectExecArgLists(exec: p.Type, out: List[List[p.Type]] = Nil): List[List[p.Type]] =
    exec match {
      case p.Type.Exec(_, args, rtn) => collectExecArgLists(rtn, out :+ args)
      case _                         => out
    }

  @tailrec private def resolveExecRtnTpe(tpe: p.Type): p.Type = tpe match {
    case p.Type.Exec(_, _, rtn) => resolveExecRtnTpe(rtn)
    case x                      => x
  }

  def typedTermParams(using
      q: Quoted
  )(
      f: q.DefDef
  ): Result[(List[(q.ValDef, p.Named)], q.ClsWitnesses)] =
    f.termParamss.flatMap(_.params).foldMapM { arg =>
      Retyper.typer0(arg.tpt.tpe).map { case (_ -> t, wit) =>
        ((arg, p.Named(arg.name, Retyper.callableVar(arg.symbol).getOrElse(t))) :: Nil, wit)
      }
    }

  def callableParams(using q: Quoted)(f: q.DefDef): List[p.Type.Var] =
    f.termParamss.flatMap(_.params.flatMap(arg => Retyper.callableVar(arg.symbol)))

  def signatureOf(using q: Quoted)(f: q.DefDef, ctx: q.RemapContext): Result[q.FnSignature] = {
    val symbol = f.symbol
    for {
      (fnRtnTerm -> fnRtnTpe, fnRtnWit) <- Retyper.typer0(f.returnTpt.tpe)
      (declaredArgs, fnArgsWit)         <- typedTermParams(f)
      (fnArgs, paramCtx) = ctx.bindParams(declaredArgs)
      owningSymbol <- Retyper
        .owningClassSymbol(symbol)
        .failIfEmpty(s"$symbol does not have an owning class symbol")
      owningClass                 <- Retyper.clsSymTyper0(owningSymbol)
      (receiver, receiverTpeVars) <- receiverOf(owningClass)
      fnTpeVars: List[p.Type.Var] =
        f.paramss.flatMap(_.params.collect { case q.TypeDef(name, _) => p.Type.Var(name) })
      tpeVars: List[p.Type.Var] = (receiverTpeVars ::: fnTpeVars ::: callableParams(f)).distinct
    } yield q.FnSignature(
      p.Signature(
        q.fnName(symbol),
        tpeVars,
        receiver.map(_.tpe),
        fnArgs.map(_._2.tpe),
        Nil,
        Nil,
        fnRtnTpe
      ),
      (fnRtnTerm, fnRtnTpe),
      fnRtnWit |+| fnArgsWit,
      fnArgs,
      receiver,
      owningClass,
      paramCtx
    )
  }

  private def closureDefOf(using q: Quoted)(term: q.Term, depth: Int = 0): Option[q.DefDef] =
    if (depth > 8) None
    else
      term match {
        case block: q.Block => closureDefOf(block.expr, depth + 1)
        case closure: q.Closure =>
          val method = closure.meth match {
            case i: q.Ident => i.symbol
            case other      => other.symbol
          }
          method.tree match {
            case dd: q.DefDef => Some(dd)
            case _            => None
          }
        case q.Typed(x, _)      => closureDefOf(x, depth + 1)
        case q.Inlined(_, _, x) => closureDefOf(x, depth + 1)
        case ref: q.Ref =>
          val sym = ref.symbol
          if (sym.isNoSymbol) None
          else
            sym.tree match {
              case dd: q.DefDef if sym.name.contains("$anonfun") => Some(dd)
              case vd: q.ValDef                                  => vd.rhs.flatMap(closureDefOf(_, depth + 1))
              case _                                             => None
            }
        case _ => None
      }

  private def sameUpToVars(t: p.Type, u: p.Type): Boolean = (t, u) match {
    case (p.Type.Nothing, _)                  => true
    case (p.Type.Var(_, _), p.Type.Var(_, _)) => true
    case (p.Type.Struct(n, xs), p.Type.Struct(m, ys)) =>
      n == m && xs.size == ys.size && xs.zip(ys).forall(sameUpToVars(_, _))
    case _ => t == u
  }

  // a by-name argument is evaluated at each use and never when unused, so it is passed as a thunk
  private def byNameThunks(using q: Quoted)(owner: q.Symbol, fun: q.Term, args: List[q.Term]): List[q.Term] =
    fun.tpe.widenTermRefByName match {
      case q.MethodType(_, params, _) if params.size == args.size =>
        args.zip(params).map {
          case (arg, q.ByNameType(rtn)) =>
            q.Lambda(owner, q.MethodType(Nil)(_ => Nil, _ => rtn), (meth, _) => arg.changeOwner(meth))
          case (arg, _) => arg
        }
      case _ => args
    }

  private def guardCall(using q: Quoted)(fn: q.Term): Option[(List[q.Statement], q.Term => q.Term)] = fn match {
    case q.Inlined(_, Nil, x) => guardCall(x)
    case q.Typed(x, _)        => guardCall(x)
    case q.Block((dd: q.DefDef) :: Nil, closure: q.Closure) if closure.meth.symbol == dd.symbol =>
      Some(dd :: Nil, x => q.Ref(dd.symbol).appliedTo(x))
    case r: q.Ref if r.symbol.isValDef => Some(Nil, x => q.Select.unique(r, "apply").appliedTo(x))
    case _                             => None
  }

  // the guards run inside the loop, which keeps WithFilter's per-element order of predicate and body without a copy
  private def fusedWithFilter(using q: Quoted)(owner: q.Symbol, term: q.Term): Option[q.Term] = {
    val withFilterCls           = q.Symbol.requiredClass("scala.collection.WithFilter")
    val unitTpe                 = q.defn.UnitClass.typeRef
    val unit                    = q.Literal(q.UnitConstant())
    def isWithFilter(t: q.Term) = t.tpe.widen.derivesFrom(withFilterCls)
    @tailrec def guards(t: q.Term, acc: List[q.Term]): Option[(q.Term, List[q.Term])] = t match {
      case q.Apply(q.Select(recv, "withFilter"), p :: Nil) if isWithFilter(t) =>
        if (isWithFilter(recv)) guards(recv, p :: acc) else Some(recv -> (p :: acc))
      case _ => None
    }
    term match {
      case q.Apply(q.TypeApply(q.Select(wf, "foreach"), _), f :: Nil) if isWithFilter(wf) =>
        for {
          (recv, ps) <- guards(wf, Nil)
          elem <- wf.tpe.widen.baseType(withFilterCls) match {
            case q.AppliedType(_, a :: _) => Some(a)
            case _                        => None
          }
          calls <- (ps :+ f).traverse(guardCall(_))
          (stats, fns) = calls.unzip
          lambda = q.Lambda(
            owner,
            q.MethodType(List("x"))(_ => List(elem), _ => unitTpe),
            (_, params) =>
              params.collect { case x: q.Term => x } match {
                case x :: Nil =>
                  fns.init.foldRight[q.Term](q.Block(fns.last(x) :: Nil, unit))((p, body) => q.If(p(x), body, unit))
                case _ => unit
              }
          )
        } yield q.Block(stats.flatten, q.Select.overloaded(recv, "foreach", List(unitTpe), List(lambda)))
      case _ => None
    }
  }

  def receiverOf(owningClass: p.Type): Result[(Option[p.Named], List[p.Type.Var])] =
    owningClass match {
      case t @ p.Type.Struct(_, args) =>
        (
          Some(p.Named("this", t)),
          args.collect { case p.Type.Var(name, size) => p.Type.Var(name, size) }: List[p.Type.Var]
        ).success
      case x => s"Illegal receiver: $x".fail
    }

  private def declaredIn(stmts: List[p.Stmt]): Set[p.Named] =
    stmts.flatMap(_.collectWhere[p.Stmt] { case p.Stmt.Var(named, _, _) => named }).toSet

  private def mayWrite(stmts: List[p.Stmt]): Boolean = {
    val local = declaredIn(stmts)
    stmts.exists { stmt =>
      stmt
        .collectFirst_[p.Stmt] {
          case p.Stmt.Mut(p.Term.Select(root, steps, _), _) if steps.nonEmpty || !local(root) => ()
          case p.Stmt.Update(_, _, _)                                                         => ()
        }
        .isDefined ||
      stmt
        .collectFirst_[p.Expr] {
          case p.Expr.SpecOp(_) => ()
          case p.Expr.Invoke(receiver = receiver, args = args)
              if (receiver.isEmpty && args.isEmpty) || !(receiver.toList ::: args).forall(_.tpe.isNumeric) =>
            ()
        }
        .isDefined
    }
  }

  private def replaces(stmts: List[p.Stmt], functions: List[p.Function], read: p.Term.Select): Boolean = {
    @tailrec def reached(pending: List[p.Stmt], seen: Set[p.Sym]): Boolean = {
      def replaced = pending.exists(_.collectFirst_[p.Stmt] {
        case p.Stmt.Mut(p.Term.Select(root, steps, _), _) if root == read.root && read.steps.startsWith(steps) => ()
      }.isDefined)
      val called = pending.flatMap(_.collectWhere[p.Type] { case p.Type.FnRef(name) if !seen(name) => name }).toSet
      if (replaced) true
      else if (called.isEmpty) false
      else reached(functions.filter(f => called(f.name)).flatMap(_.body), seen ++ called)
    }
    reached(stmts, Set.empty)
  }

  def deriveModuleStructCaptures(using q: Quoted)(d: q.Dependencies): List[p.Named] =
    d.modules.values.toList.map(t => p.Named(t.name.fqn.mkString("_"), t))

  private def isFnTpe(t: p.Type, u: p.Type) = (t, u) match {
    case (p.Type.Struct(structSym, _), p.Type.Exec(tpeVars, args, _)) =>
      // Type.Struct has no parents, so Function$n is matched by symbol only
      structSym match {
        case p.Sym("scala" :: s"Function$n" :: Nil) if args.size == n.toInt => true
        case _                                                              => false
      }
    case _ => false
  }

  private def isOwnMember(using q: Quoted)(root: q.Symbol, ref: q.Ref): Boolean = {
    val viaThisOrAbsent = ref match {
      case _: q.Ident             => true
      case q.Select(_: q.This, _) => true
      case _                      => false
    }
    viaThisOrAbsent && Retyper.owningClassSymbol(root).contains(ref.symbol.maybeOwner)
  }

  private def isIntrinsic(using q: Quoted)(sym: q.Symbol): Boolean =
    sym.maybeOwner.fullName.stripSuffix("$") == "polyregion.scalalang.intrinsics"

  private def isIntrinsicRaise(using q: Quoted)(sym: q.Symbol): Boolean = sym.name == "raise" && isIntrinsic(sym)

  private def isMethod(using q: Quoted)(sym: q.Symbol, owner: String, name: String): Boolean =
    sym.name == name && sym.owner.fullName.stripSuffix("$") == owner

  private def isThrow(using q: Quoted)(fn: q.Term): Boolean = fn.symbol.name == "throw"

  private def isScalaOrJava(using q: Quoted)(fn: q.Term): Boolean = {
    val fullName = fn.symbol.fullName
    fullName.startsWith("scala.") || fullName.startsWith("java.")
  }

  @tailrec private def isStringLiteral(using q: Quoted)(term: q.Term): Boolean = term match {
    case q.Literal(q.StringConstant(_)) => true
    case q.Inlined(_, _, x)             => isStringLiteral(x)
    case q.Typed(x, _)                  => isStringLiteral(x)
    case q.Block(Nil, x)                => isStringLiteral(x)
    case _                              => false
  }

  @tailrec private def constantMessage(using q: Quoted)(term: q.Term): Option[String] = term match {
    case q.Literal(constant) => Some(String.valueOf(constant.value))
    case q.Inlined(_, _, x)  => constantMessage(x)
    case q.Typed(x, _)       => constantMessage(x)
    case q.Block(Nil, x)     => constantMessage(x)
    case _                   => None
  }

  private def failureText(using
      q: Quoted
  )(what: String, prefix: String, message: List[q.Term]): Either[String, String] =
    message match {
      case Nil => Right(prefix)
      case m :: Nil =>
        constantMessage(m).map(text => s"$prefix: $text").toRight(s"The message of $what must be a literal")
      case _ => Left(s"Unexpected arguments to $what")
    }

  private def exceptionClassName(using q: Quoted)(tpe: q.TypeRepr): Either[String, String] = {
    def takesString(ctor: q.Symbol) = tpe.dealias.memberType(ctor) match {
      case q.MethodType(_, arg :: Nil, _) => arg.dealias.typeSymbol.fullName == "java.lang.String"
      case _                              => false
    }
    def instantiable(sym: q.Symbol) = {
      val flags = sym.flags
      !flags.is(q.Flags.Abstract) && !flags.is(q.Flags.Trait)
    }
    tpe.dealias.simplified.classSymbol match {
      case None => Left(s"`${tpe.show}` is not a class, intrinsics.raise needs a concrete exception class")
      case Some(sym) if !instantiable(sym) =>
        Left(s"`${sym.fullName}` is abstract, intrinsics.raise needs a class that can be instantiated")
      case Some(sym)
          if !sym.declarations.filter(_.name == "<init>").exists(c => !c.flags.is(q.Flags.Private) && takesString(c)) =>
        Left(s"`${sym.fullName}` has no public constructor taking a single String, intrinsics.raise needs one")
      case Some(sym) =>
        Option
          .when(q.isStaticallyNested(sym))(q.binaryName(sym))
          .toRight(
            s"`${sym.fullName}` is a local or inner class, intrinsics.raise needs a top-level class or one nested in an object"
          )
    }
  }

  private def isString(using q: Quoted)(tpe: q.TypeRepr): Boolean =
    tpe.widen.dealias.typeSymbol == q.defn.StringClass

  @tailrec private def interpolationParts(using q: Quoted)(sc: q.Term): Option[List[q.Term]] = sc match {
    case q.Inlined(_, Nil, x)                        => interpolationParts(x)
    case q.Typed(x, _)                               => interpolationParts(x)
    case q.Apply(q.Select(_, "apply"), parts :: Nil) => repeated(parts)
    case _                                           => None
  }

  // the kernel formats integers only, through the mirror of `Text.ofLong`
  private def textOf(using q: Quoted)(arg: q.Term): Result[q.Term] = {
    val sym  = arg.tpe.widen.dealias.typeSymbol
    val text = q.Ref(q.Symbol.requiredModule("polyregion.scalalang.Text"))
    if (sym == q.defn.StringClass) arg.success
    else if (sym == q.defn.LongClass) q.Select.overloaded(text, "ofLong", Nil, List(arg)).success
    else if (Set(q.defn.IntClass, q.defn.ShortClass, q.defn.ByteClass)(sym))
      q.Select.overloaded(text, "ofLong", Nil, List(q.Select.unique(arg, "toLong"))).success
    else s"Cannot format `${q.safeShow(arg)}` into a kernel string, only strings and integers can be".fail
  }

  @tailrec private def repeated(using q: Quoted)(term: q.Term): Option[List[q.Term]] = term match {
    case q.Typed(x, _)        => repeated(x)
    case q.Inlined(_, Nil, x) => repeated(x)
    case q.Repeated(elems, _) => Some(elems)
    case _                    => None
  }

  extension (select: p.Term.Select) {
    private def field(name: String, tpe: p.Type): p.Term.Select =
      p.Term.Select(select.root, select.steps :+ p.PathStep.Field(name), tpe)
  }

  private def isList(using q: Quoted)(tpe: q.TypeRepr): Boolean =
    tpe.baseClasses.contains(q.Symbol.requiredClass("scala.collection.immutable.List"))

  private def isCons(using q: Quoted)(scrut: q.TypeRepr, tested: q.TypeRepr): Boolean =
    isList(scrut) && tested.typeSymbol == q.Symbol.requiredClass("scala.collection.immutable.::")

  private def isNil(using q: Quoted)(tpe: q.TypeRepr): Boolean =
    tpe.widenTermRefByName.typeSymbol == q.Symbol.requiredModule("scala.collection.immutable.Nil").moduleClass

  private def isOrdering(using q: Quoted)(tpe: q.TypeRepr): Boolean = {
    val widened = tpe.widenTermRefByName
    widened.derivesFrom(q.Symbol.requiredClass("scala.math.Ordering")) &&
    !widened.derivesFrom(q.Symbol.requiredClass("scala.math.Numeric"))
  }

  // the mirrors take the natural order whatever ordering they receive, so any other ordering argument is refused
  @tailrec private def foreignOrdering(using q: Quoted)(arg: q.Term): Option[q.Term] = arg match {
    case q.Typed(x, _)                                 => foreignOrdering(x)
    case q.Inlined(_, _, x)                            => foreignOrdering(x)
    case q.NamedArg(_, x)                              => foreignOrdering(x)
    case _ if !isOrdering(arg.tpe)                     => None
    case r: q.Ref if r.symbol.flags.is(q.Flags.Module) => Option.unless(isNaturalOrder(r))(r)
    case r: q.Ref if isStored(r.symbol)                => None
    case other                                         => Some(other)
  }

  private def isStored(using q: Quoted)(sym: q.Symbol): Boolean =
    !sym.isDefDef || sym.flags.is(q.Flags.FieldAccessor)

  private def isNaturalOrder(using q: Quoted)(module: q.Ref): Boolean =
    Retyper.ownersList(module.symbol).contains(q.Symbol.requiredModule("scala.math.Ordering").moduleClass)

  private def isSeq(using q: Quoted)(tpe: q.TypeRepr): Boolean =
    tpe.baseClasses.contains(q.Symbol.requiredClass("scala.collection.Seq"))

  // Option and its cases share the mirror struct, where `defined` tells them apart
  private def isOption(using q: Quoted)(tpe: q.TypeRepr): Boolean =
    tpe.baseClasses.contains(q.Symbol.requiredClass("scala.Option"))

  private def isNone(using q: Quoted)(sym: q.Symbol): Boolean =
    sym == q.Symbol.requiredModule("scala.None") || sym == q.Symbol.requiredModule("scala.None").moduleClass

  private def enumCasesOf(using q: Quoted)(tpe: q.TypeRepr): List[q.Symbol] = {
    val cls = tpe.widenTermRefByName.typeSymbol
    if (cls.isClassDef && cls.flags.is(q.Flags.Enum) && cls.flags.is(q.Flags.Abstract))
      Try(cls.children).getOrElse(Nil).flatMap(Dispatch.candidateOf(_))
    else Nil
  }

  // a parameter of an abstract user class holds any subclass in the class's padded struct
  private def isDispatchRoot(using q: Quoted)(cls: q.Symbol): Boolean =
    cls.isClassDef && (cls.flags.is(q.Flags.Trait) || cls.flags.is(q.Flags.Abstract)) && !Dispatch.isLibrary(cls)

  // an object or a parameterless enum case: a value that is the only one of its class
  private def singletonOf(using q: Quoted)(term: q.Term): Option[q.Symbol] = term match {
    case r: q.Ref if Retyper.isEnumCase(r.symbol) || (r.symbol.isTerm && r.symbol.flags.is(q.Flags.Module)) =>
      Dispatch.candidateOf(r.symbol)
    case q.Typed(x, _)        => singletonOf(x)
    case q.Inlined(_, Nil, x) => singletonOf(x)
    case _                    => None
  }

  private def isRecursiveMember(using q: Quoted)(owner: q.Symbol, field: q.Symbol): Boolean =
    Try(owner.typeRef.memberType(field)).toOption.exists(tpe => Retyper.isRecursiveField(owner, tpe))

  private def isRecursiveFieldName(using q: Quoted)(owner: q.Symbol, name: String): Boolean =
    Try(owner.fieldMembers.find(_.name == name)).toOption.flatten.exists(f => isRecursiveMember(owner, f))

  private def holdsBoxedField(using q: Quoted)(struct: p.Sym): Boolean =
    Dispatch.compilationUnit
      .find(Retyper.structName0(_) == struct)
      .exists(cls => Try(cls.fieldMembers).getOrElse(Nil).exists(isRecursiveMember(cls, _)))

  private def holdsHeapPointer(using q: Quoted)(ctx: q.RemapContext, struct: p.Sym): Boolean =
    ctx.deps.classes
      .collectFirst { case (sym, structs) if structs.exists(_.name == struct) => sym }
      .flatMap(Retyper.structDef0(_).toOption)
      .exists(sdef => Devirtualise.holdsHeapPointer(sdef.members))

  private def arrayElems(using q: Quoted)(term: q.Term): Option[List[q.Term]] = {
    def isArrayApply(sel: q.Select) = sel.name == "apply" && sel.symbol.owner == q.defn.ArrayModule.moduleClass
    term match {
      case q.Apply(q.Apply(q.TypeApply(sel: q.Select, _), elems :: Nil), _ :: Nil) if isArrayApply(sel) =>
        repeated(elems)
      case q.Apply(sel: q.Select, x :: elems :: Nil) if isArrayApply(sel) => repeated(elems).map(x :: _)
      case _                                                              => None
    }
  }

  // a `return` in a lambda leaves the enclosing method, which Scala does by throwing and the method catching
  private def nonLocalReturn(using q: Quoted)(from: q.Symbol, rtn: p.Type): p.ExceptionKind =
    p.ExceptionKind(rtn, s"return from ${from.fullName}")

  def catchNonLocalReturns(using
      q: Quoted
  )(fn: q.Symbol, rhs: q.Term, rtn: p.Type, body: List[p.Stmt]): List[p.Stmt] = {
    val nested = q.collectTree(rhs) {
      case d: q.DefDef if d.symbol != fn =>
        q.collectTree(d) {
          case q.Return(_, from) if from == fn => () :: Nil
          case _                               => Nil
        }
      case _ => Nil
    }
    if (nested.isEmpty) body
    else {
      val returned = p.Named("_returned", rtn)
      val handler =
        p.Handler(Some(nonLocalReturn(fn, rtn)), Some(returned), p.Stmt.Return(selectExpr(Nil, returned)) :: Nil)
      List(p.Stmt.Try(body, handler :: Nil, Nil), p.Stmt.Return(p.Expr.Alias(p.Term.Poison(rtn))))
    }
  }

  private def structConforms(using q: Quoted)(ctx: q.RemapContext, sub: p.Sym, sup: p.Sym): Boolean =
    (ctx.deps.classes.collect { case (sym, structs) if structs.exists(_.name == sub) => sym } ++
      ctx.deps.modules.collect {
        case (sym, struct) if struct.name == sub =>
          if (sym.isTerm) sym.moduleClass else sym
      })
      .exists(Dispatch.namesOf(_).contains(sup))

  private def invokeDefDef(using
      q: Quoted
  )(
      ctx: q.RemapContext,
      fn: q.DefDef,
      receiver: Option[p.Expr],
      tpe: p.Type,
      tpeArgs: List[p.Type],
      termArgss: List[List[p.Expr]]
  ): Result[(p.Expr, q.RemapContext)] = {
    // Exec holds `Nil` for both `()` and no argument list, while no list is collected for the latter
    val termTpess   = termArgss.map(_.map(_.tpe))
    val execTpess   = collectExecArgLists(tpe)
    val calleeName  = fn.symbol.fullName
    val rootName    = ctx.root.fullName
    val termParamss = fn.termParamss
    for {
      _ <- (termParamss.isEmpty, termTpess, execTpess) match {
        case (true, Nil, (Nil :: Nil) | Nil) =>
          ().success
        case (false, tss, ess) if tss == ess => ().success
        case (_, tss, ess) =>
          (tss.flatten, ess.flatten) match {
            case (ts, es) if ts.size == es.size =>
              ts.zip(es).traverse {
                case (p.Type.Nothing, p.Type.Unit0) => p.Type.Unit0.success
                case (t, e) if t == e               => t.success
                case (t, p.Type.Var(_, _))          => t.success
                case (p.Type.Struct(termSym, termArgs), p.Type.Struct(execSym, execArgs)) =>
                  if (termSym == execSym) {
                    if (termArgs.size != execArgs.size)
                      s"Class generic type arity mismatch calling $calleeName: ${termArgs.size} != ${execArgs.size} ".fail
                    else ().success
                  } else if (structConforms(ctx, termSym, execSym)) ().success
                  else s"Class type mismatch calling $calleeName from $rootName: $termSym != $execSym ".fail
                case (t, u) if isFnTpe(t, u) || isFnTpe(u, t)                         => t.success
                case (t @ (p.Type.FnRef(_) | p.Type.Var(_, _)), p.Type.Exec(_, _, _)) => t.success
                case (t: p.Type.Ptr, p.Type.Struct(Symbols.Object, _))                => t.success
                case (t: p.Type.Var, p.Type.Struct(Symbols.Any | Symbols.Object, _))  => t.success
                case (t @ p.Type.Ptr(p.Type.IntS8, p.Type.Space.Constant), p.Type.Struct(Symbols.String, _)) =>
                  t.success
                case (t, u) => s"Cannot match $t with $u calling $calleeName from $rootName".fail
              }
            case (ts, es) =>
              s"Argument size mismatch calling $calleeName: ${ts.map(_.repr)}(size=${ts.size}) != ${es.map(_.repr)}(size=${es.size})".fail
          }
      }
      rtnTpe = resolveExecRtnTpe(tpe)
      callableTpeArgs = termParamss
        .flatMap(_.params)
        .zip(termArgss.flatten)
        .collect { case (param, arg) if Retyper.callableVar(param.symbol).isDefined => arg.tpe }
      params   = termParamss.flatMap(_.params)
      execTpes = execTpess.flatten
      (args, ctx0) <- termArgss.flatten.zipWithIndex.foldLeftM((List.empty[p.Expr], ctx)) {
        case ((acc, cx), (arg, i)) =>
          (params.lift(i), execTpes.lift(i), arg.tpe) match {
            case (Some(param), Some(to @ p.Type.Struct(_, _)), p.Type.Struct(_, _))
                if arg.tpe != to && isDispatchRoot(param.tpt.tpe.typeSymbol) =>
              cx.upcast(arg, to).map((value, cy) => (acc :+ value, cy))
            case _ => (acc :+ arg, cx).success
          }
      }
      ivk <- ctx0.mkInvoke(fn, tpeArgs ::: callableTpeArgs, receiver, args, rtnTpe)
    } yield ivk
  }

  private def invokeClosureDef(using
      q: Quoted
  )(
      ctx: q.RemapContext,
      dd: q.DefDef,
      tpe: p.Type,
      tpeArgs: List[p.Type],
      termArgss: List[List[p.Expr]]
  ): Result[(p.Expr, q.RemapContext)] = {
    val ddSymbol = dd.symbol
    Retyper
      .owningClassSymbol(ddSymbol)
      .failIfEmpty(s"$ddSymbol does not have an owning class symbol")
      .flatMap { classSym =>
        Retyper.clsSymTyper0(classSym).flatMap { tpe0 =>
          (classSym.tree, tpe0) match {
            case (clsDef: q.ClassDef, s @ p.Type.Struct(_, _)) =>
              ctx.bindOwner(classSym, clsDef, s).flatMap { (owner, c) =>
                invokeDefDef(c, dd, Some(selectExpr(Nil, owner)), tpe, tpeArgs, termArgss)
              }
            case (illegal, t) => s"Unexpected closure owner $illegal with type $t".fail
          }
        }
      }
  }

  extension (using q: Quoted)(c: q.RemapContext) {

    // an object is reachable by name from anywhere, and only a class instance is bound to `this`
    def bindOwner(symbol: q.Symbol, clsDef: q.ClassDef, tpe: p.Type.Struct): Result[(p.Named, q.RemapContext)] =
      if (Retyper.isModuleClass(symbol))
        (p.Named(tpe.name.fqn.mkString("_"), tpe), c.updateDeps(_.witness(symbol, tpe))).success
      else c.bindThis(clsDef, tpe).map(p.Named("this", tpe) -> _)

    private def retype(repr: q.TypeRepr): Result[(q.Retyped, q.RemapContext)] =
      Retyper.typer0(repr).map((x, wit) => (x, c.updateDeps(d => d.copy(classes = d.classes |+| wit))))

    private def retypeAll(reprs: List[q.TypeRepr]): Result[(List[q.Retyped], q.RemapContext)] =
      Retyper.typer0N(reprs).map((xs, wit) => (xs, c.updateDeps(d => d.copy(classes = d.classes |+| wit))))

    private def preserve(value: p.Expr, own: List[p.Stmt], later: List[p.Stmt]): (p.Expr, q.RemapContext) = {
      val stale = value match {
        case p.Expr.Alias(read @ p.Term.Select(root, steps, tpe))
            if later.nonEmpty && (steps.nonEmpty || !declaredIn(own)(root)) =>
          tpe match {
            case p.Type.Struct(_, _) | p.Type.Arr(_, _, _) | p.Type.Var(_, _) =>
              replaces(later, c.deps.resolvedFunctions, read)
            case t => t.kind != p.Type.Kind.None && mayWrite(later)
          }
        case _ => false
      }
      if (!stale) (value, c)
      else {
        val (named, c0) = c.freshNamed(value.tpe)
        (selectExpr(Nil, named), c0 ::= p.Stmt.Var(named, Some(value)))
      }
    }

    private def settle(since: Int): q.RemapContext =
      if (c.deferred.isEmpty || !(mayWrite(c.deferred) || mayWrite(c.stmts.drop(since)))) c
      else c.copy(stmts = c.stmts ++ c.deferred, deferred = Nil)

    def mapTrees(args: List[q.Tree]): Result[(p.Expr, q.RemapContext)] = args match {
      case Nil => (p.Expr.Alias(p.Term.Unit0Const), c).pure
      case x :: xs =>
        c.copy(deferred = Nil)
          .mapTree(x)
          .flatMap(xs.foldLeftM(_) { case ((_, c0), term) =>
            c0.mapTree(term)
          })
          .map((ref, c0) => (ref, c0.copy(deferred = c.deferred)))
    }

    def mapTree(tree: q.Tree): Result[(p.Expr, q.RemapContext)] = tree match {
      case q.ValDef(name, tpeTree, Some(rhs)) =>
        val symbol = tree.symbol
        for {
          (name, c)        <- c.down(tree).mkName(symbol).success
          (term -> tpe, c) <- c.retype(tpeTree.tpe)
          (ref, c)         <- term.fold((c !! tree).mapTerm(rhs, Some(tpe)))(x => (x, c).success)
          varTpe = ref.tpe match {
            case p.Type.FnRef(_) => ref.tpe
            case _               => tpe
          }
          closure = closureDefOf(rhs).orElse(rhs match {
            case r: q.Ref => c.closures.get(r.symbol)
            case _        => None
          })
          local = p.Named(name, varTpe)
          (init, cv) <- c.upcast(ref, varTpe)
        } yield (
          p.Expr.Alias(p.Term.Unit0Const),
          closure.fold(cv)(dd => cv.withClosure(symbol, dd)) ::= p.Stmt.Var(local, Some(init))
        )
      case q.ValDef(name, tpe, None) => c.fail(s"Unexpected variable $name:$tpe")

      case defDef @ q.DefDef(_, _, _, _) =>
        val defSymbol = defDef.symbol
        // the outliner takes the function's own arguments for foreign references
        val argSymbols = defDef.termParamss.flatMap(_.params.map(_.symbol)).toSet

        for {
          (captures, c) <- RefOutliner
            .outline(RenderedLog(""), defDef.rhs.get)
            .map((captures, _) =>
              captures.filterNot(cap => argSymbols.contains(cap._2.symbol) || isOwnMember(defSymbol, cap._2))
            )
            .map(xs =>
              xs.foldLeft(List.empty[(q.Symbol, p.Named)] -> c) { case ((acc, c0), (_, ref, (_, tpe))) =>
                val sym = ref.symbol
                c0.refs.get(sym) match {
                  case Some(p.Expr.Alias(p.Term.Select(named, Nil, _))) => ((sym, named) :: acc) -> c0
                  case _ =>
                    val (name, c) = c0.mkName(sym)
                    ((sym, p.Named(name, tpe)) :: acc) -> c
                }
              }
            )
          (fn, c0) <- c.withFnName(defSymbol).mapFn(defDef, RenderedLog(""))
          _ = q.markLocal(fn.name)
          // a val holding a lambda is called directly, so its own captures are needed instead of the val
          (closureVals, valCaptures) = captures.partition((sym, _) => c.closures.contains(sym))
          forwarded = closureVals.flatMap((sym, _) => c.invokeCaptures.getOrElse(c.closures(sym).symbol, Nil)).collect {
            case p.Term.Select(named, Nil, _) => named
          }
          allCaptureNames = (fn.termCaptures ++ (valCaptures.map(_._2) ++ forwarded).map(p.Arg(_))).distinct
          c <- c
            .copy(fnNames = c0.fnNames)
            .withInvokeCapture(
              defSymbol,
              allCaptureNames.map(arg => p.Term.Select(arg.named, Nil, arg.named.tpe))
            )
            .updateDeps(_ |+| c0.deps)
            .updateDeps(
              _.witness(
                fn.copy(decl =
                  fn.decl.copy(
                    tpeVars = (fn.tpeVars ::: allCaptureNames.view
                      .map(_.named.tpe)
                      .collect {
                        case v: p.Type.Var if Retyper.isCallableVar(v) => v
                      }
                      .toList).distinct,
                    termCaptures = allCaptureNames
                  )
                )
              )
            )
            .success

        } yield (
          p.Expr.Alias(p.Term.Unit0Const),
          c // FIXME restore statements
        )

      case q.Import(_, _)            => (p.Expr.Alias(p.Term.Unit0Const), c).success
      case q.TypeDef(_, _)           => (p.Expr.Alias(p.Term.Unit0Const), c).success
      case q.ClassDef(_, _, _, _, _) => (p.Expr.Alias(p.Term.Unit0Const), c).success
      case t: q.Term                 => (c !! tree).mapTerm(t)

      case tree => c.fail(s"Unhandled: $tree\nSymbol:\n${tree.symbol}")
    }

    def mapFn(f: q.DefDef, log: Log): Result[(p.Function, q.RemapContext)] =
      for {

        sym <- f.symbol.success
        rhs <- f.rhs.failIfEmpty(s"Function does not contain an implementation: (in ${sym.maybeOwner}) ${f.show}")

        signed <- signatureOf(f, c)
        (fnRtnTerm -> fnRtnTpe) = signed.rtn
        (fnArgs, paramCtx)      = (signed.args, signed.context)
        allTpeArgs              = signed.signature.tpeVars

        (fnStmts, c) <- fnRtnTerm match {
          case Some(t) =>
            (p.Stmt.Return(t) :: Nil, paramCtx).success
          case None =>
            for {
              c <- paramCtx
                .copy(root = sym, depth = 0, stmts = Nil, thisCls = None)
                .success
              (mapped, c)       <- c.mapTerm(rhs, Some(fnRtnTpe))
              ((_, termTpe), _) <- Retyper.typer0(rhs.tpe)
              (term, c)         <- c.conform(mapped, termTpe)
              _ <-
                if (termTpe == term.tpe) ().success
                else
                  s"Dotty term type ($termTpe) is not the same as PolyAst term value type (${term.tpe}), term was $term".fail
            } yield (catchNonLocalReturns(sym, rhs, fnRtnTpe, c.stmts :+ p.Stmt.Return(term)), c)

        }

        fn = p.Function(
          decl = p.FunctionDecl(
            name = c.fnSym(sym),
            tpeVars = allTpeArgs,
            receiver = signed.receiver.map(p.Arg(_)),
            args = fnArgs.map { case (_, named) => p.Arg(named) },
            moduleCaptures = deriveModuleStructCaptures(c.deps).map(p.Arg(_)),
            termCaptures = Nil, // filled by Compiler.patchFn
            rtn = fnRtnTpe,
            affinity = p.Function.Affinity.Offload
          ),
          body = fnStmts,
          visibility = p.Function.Visibility.Exported,
          fpMode = p.Function.FpMode.Relaxed,
          convention = p.CallConvention.RegularCall
        )

      } yield fn -> c

    def mapRaiseNamed(
        site: q.Term,
        raise: q.Term,
        message: q.Term,
        name: String
    ): Result[(p.Expr, q.RemapContext)] = for {
      (args, cArgs) <- c.down(site).mapTerms(message :: Nil, messages = true)
      (expr, cExpr) <- (cArgs !! site).mapTerm(
        raise,
        termArgss = (p.Expr.Alias(p.Term.StringConst(name)) :: args) :: Nil
      )
    } yield (expr, cExpr)

    // an intrinsic takes its message as a constant, which StructuredExit carries to the host
    def mapTerms(args: List[q.Term], messages: Boolean = false): Result[(List[p.Expr], q.RemapContext)] =
      args
        .foldLeftM((Vector.empty[(p.Expr, List[p.Stmt])], c)) { case ((operands, c0), term) =>
          val cx = c0.copy(stmts = Nil, deferred = Nil)
          constantMessage(term).filter(_ => messages && isStringLiteral(term)) match {
            case Some(text) => (operands :+ (p.Expr.Alias(p.Term.StringConst(text)) -> Nil), cx).success
            case None       => cx.mapTerm(term).map((ref, c1) => (operands :+ (ref -> c1.stmts), c1))
          }
        }
        .map { (operands, mapped) =>
          val later = operands.scanRight(c.deferred)((operand, rest) => operand._2 ::: rest).tail
          val start = mapped.copy(stmts = c.stmts, deferred = c.deferred)
          val (refs, done) =
            operands.zip(later).foldLeft(Vector.empty[p.Expr] -> start) { case ((refs, c0), ((ref, own), rest)) =>
              val (kept, c1) = c0.::=(own*).preserve(ref, own, rest)
              (refs :+ kept) -> c1
            }
          (refs.toList, done)
        }

    @SuppressWarnings(Array("bonsai:linear-in-loop"))
    private def mkInvoke(
        fn: q.DefDef,
        tpeArgs: List[p.Type],
        receiver: Option[p.Expr],
        args: List[p.Expr],
        rtnTpe: p.Type
    ): Result[(p.Expr, q.RemapContext)] = (fn.symbol, fn.rhs, receiver) match {
      case (sym, _, Some(lhs)) if RefEquality.contains(sym.fullName) && args.size == 1 =>
        (lhs.tpe, args.head.tpe) match {
          case (lhsTpe: p.Type.Ptr, rhsTpe: p.Type.Ptr) =>
            val named = c.named(p.Type.Bool1)
            def conform(term: p.Term, target: p.Type.Ptr): p.Term = term match {
              case p.Term.NullPtrConst(_, _, region) => p.Term.NullPtrConst(target.comp, target.space, region)
              case other                             => other
            }
            val (x, y) = (conform(asTerm(lhs), rhsTpe), conform(asTerm(args.head), lhsTpe))
            if (x.tpe != y.tpe)
              s"Reference equality between unrelated pointer types ${lhsTpe.repr} and ${rhsTpe.repr}".fail
            else {
              val op = if (sym.name == "eq") p.Intr.LogicEq(x, y) else p.Intr.LogicNeq(x, y)
              (selectExpr(Nil, named), c.down(fn) ::= p.Stmt.Var(named, Some(p.Expr.IntrOp(op)))).success
            }
          case (l, r) => s"Reference equality is only supported between pointers, got ${l.repr} and ${r.repr}".fail
        }
      // a primary constructor has no rhs, so assigning its arguments to the fields is synthesised
      case (sym, None, Some(instance)) if sym.maybeOwner.primaryConstructor == sym && sym.name == "<init>" =>
        val ctorArgs = fn.termParamss.flatMap(_.params)
        for {
          (ctorArgTpes, c) <- c.retypeAll(ctorArgs.map(_.tpt.tpe))
          fieldNames = ctorArgs.map(_.name)

          // the class may be generic, so field types resolve through its type arguments
          tpeVarTable <- rtnTpe match {
            case p.Type.Struct(_, ts) =>
              val varNames = ts.collect { case p.Type.Var(n, _) => n }
              val table    = varNames.zip(tpeArgs).toMap
              table.success
            case bad => s"Requested a ctor with a non-struct type: ${bad.repr}".fail
          }

          instanceSelect <- instance match {
            case p.Expr.Alias(s: p.Term.Select) => s.success
            case _                              => "Ctor invocation on instance must be a Select term".fail
          }

          (stmts, c0) <- fieldNames.zip(ctorArgTpes.map(_._2)).zip(args).foldLeftM((List.empty[p.Stmt], c)) {
            case ((acc, cx), ((name, declared), rhs)) =>
              def applied(t: p.Type) = t.mapLeaf {
                case variable @ p.Type.Var(varName, _) => tpeVarTable.getOrElse(varName, variable)
                case x                                 => x
              }
              val fieldTpe =
                if (isRecursiveFieldName(sym.maybeOwner, name)) p.Type.Ptr(applied(declared), p.Type.Space.Global)
                else applied(rhs.tpe)
              val fieldSelect: p.Term.Select =
                p.Term.Select(instanceSelect.root, instanceSelect.steps :+ p.PathStep.Field(name), fieldTpe)
              cx.boxRecursive(rhs, fieldTpe).map((value, cy) => (acc :+ p.Stmt.Mut(fieldSelect, value), cy))
          }
          (captured, c1) <- Retyper.capturedLocals(sym.maybeOwner).foldLeftM((List.empty[p.Stmt], c0)) {
            case ((acc, cx), local) =>
              for {
                fieldTpe    <- Retyper.capturedFieldType(sym.maybeOwner, local)
                (value, cy) <- cx.mapTerm(q.Ref(local))
                (held, cz) <- (fieldTpe, value) match {
                  // the class shares the captured object, as it does on the JVM
                  case (p.Type.Ptr(t, space), p.Expr.Alias(s: p.Term.Select)) =>
                    val region = if (s.steps.contains(p.PathStep.Deref)) p.Region.Opaque else p.Region.Rooted(s.root)
                    (p.Expr.RefTo(s, None, t, space, region), cy).success
                  case (p.Type.Ptr(_, _), _) => cy.boxRecursive(value, fieldTpe)
                  case _                     => cy.conform(value, fieldTpe)
                }
              } yield {
                val field = instanceSelect.steps :+ p.PathStep.Field(Retyper.capturedField(local))
                (acc :+ p.Stmt.Mut(p.Term.Select(instanceSelect.root, field, fieldTpe), held), cz)
              }
          }
          defined = Option.when(sym.maybeOwner == q.Symbol.requiredClass("scala.Some"))(
            p.Stmt.Mut(instanceSelect.field(Symbols.OptionDefined, p.Type.Bool1), p.Expr.Alias(p.Term.Bool1Const(true)))
          )
        } yield (instance, c1.::=((stmts ++ captured ++ defined)*))
      case (sym, _, _) =>
        if (receiver.isEmpty && !isJavaStatic(sym))
          throw RuntimeException("Why is recv empty???")

        val receiverTpeArgs = receiver.map(_.tpe).fold(Nil) {
          case p.Type.Struct(_, structTpeArgs) => structTpeArgs
          case _                               => Nil
        }

        val ivk: p.Expr.Invoke = p.Expr.Invoke(
          p.Type.FnRef(c.fnSym(sym)),
          receiverTpeArgs ::: tpeArgs,
          receiver.map(asTerm(_)),
          args.map(asTerm(_)),
          rtnTpe
        )
        val (named, cFresh) = c.freshNamed(rtnTpe)
        val c0 = cFresh
          .down(fn)
          .updateDeps(_.witness(fn, ivk)) ::= p.Stmt.Var(named, Some(ivk))
        (selectExpr(Nil, named), c0).success
    }

    private def intrinsicCall(
        ref: q.Ref,
        termArgss: List[List[p.Expr]]
    ): Option[Result[(p.Expr, q.RemapContext)]] = {
      val args = termArgss.flatten.collect { case p.Expr.Alias(t) => t }
      JvmDescriptor.keyOf(ref.symbol).flatMap { key =>
        IntrinsicTable.resolve(key, args).filter(_ => args.size == termArgss.flatten.size) match {
          case Some(IntrinsicTable.Resolved.Inline(expr)) =>
            val named = c.named(expr.tpe)
            Some((selectExpr(Nil, named), c.down(ref) ::= p.Stmt.Var(named, Some(expr))).success)
          case Some(IntrinsicTable.Resolved.Call(fn, invoke)) =>
            val named = c.named(invoke.tpe)
            Some(
              (
                selectExpr(Nil, named),
                c.down(ref).updateDeps(_.witness(fn)) ::= p.Stmt.Var(named, Some(invoke))
              ).success
            )
          case None => None
        }
      }
    }

    private def invokeCallable(
        root: q.Term,
        callable: p.Type.Var,
        tpe: p.Type,
        termArgss: List[List[p.Expr]]
    ): Result[(p.Expr, q.RemapContext)] =
      c.mapTerm(root).map { (receiver, c) =>
        c.invokeCallableOn(root, receiver, callable, resolveExecRtnTpe(tpe), termArgss)
      }

    private def invokeCallableOn(
        site: q.Tree,
        receiver: p.Expr,
        callable: p.Type.Var,
        rtnTpe: p.Type,
        termArgss: List[List[p.Expr]]
    ): (p.Expr, q.RemapContext) = {
      val ptr = c.named(p.Type.Ptr(callable, p.Type.Space.Global))
      val c0 = c.down(site) ::= p.Stmt.Var(
        ptr,
        Some(p.Expr.RefTo(asTerm(receiver), None, callable, p.Type.Space.Global, p.Region.Opaque))
      )
      val result = c0.named(rtnTpe)
      val ivk    = p.Expr.Invoke(callable, Nil, Some(selectTerm(Nil, ptr)), termArgss.flatten.map(asTerm(_)), rtnTpe)
      (selectExpr(Nil, result), c0.down(site) ::= p.Stmt.Var(result, Some(ivk)))
    }

    private def mapRef0(
        ref: q.Ref,
        tpeArgs: List[p.Type],
        termArgss: List[List[p.Expr]]
    ): Result[(p.Expr, q.RemapContext)] = {
      val symbol = ref.symbol
      if (symbol.maybeOwner.fullName == "scala.runtime.IntegralProxy" && Set("to", "until")(symbol.name))
        "ranges are lowered only for Int bounds".fail
      else c.intrinsicCall(ref, termArgss).getOrElse(c.mapRef1(ref, tpeArgs, termArgss))
    }

    private def mapRef1(
        ref: q.Ref,
        tpeArgs: List[p.Type],
        termArgss: List[List[p.Expr]]
    ): Result[(p.Expr, q.RemapContext)] = {
      val refTpe = ref.tpe
      c.retype(refTpe).flatMap {
        case (Some(term) -> _, c) => (term, c).success
        case (None -> tpe0, c) =>
          val callable = ref match {
            case _: q.Ident => Retyper.callableVar(ref.symbol)
            case _          => None
          }
          val tpe = callable.getOrElse(tpe0 match {
            case exec: p.Type.Exec => fullyApplyGenExec(exec, tpeArgs)
            case x                 => x
          })

          def invokeOrSelect(
              c: q.RemapContext
          )(sym: q.Symbol, receiver: Option[p.Expr])(select: => Result[p.Expr]) =
            sym.tree match {
              case fn: q.DefDef => invokeDefDef(c, fn, receiver, tpe, tpeArgs, termArgss)
              case lzy: q.ValDef if isClassLazyVal(lzy) =>
                s"lazy val `${lzy.name}` (${lzy.symbol.fullName}) cannot be read through a captured object, bind it to a local val before the launch".fail
              case local: q.ValDef =>
                c.closures
                  .get(local.symbol)
                  .orElse(local.rhs.flatMap(closureDefOf(_)))
                  .filter(_ => termArgss.nonEmpty) match {
                  case Some(dd) => invokeClosureDef(c, dd, tpe, tpeArgs, termArgss)
                  case None     => for (s <- select) yield s -> c
                }
              case illegal => s"unexpected invoke/select receiver $illegal".fail
            }

          // an object is a singleton reachable from anywhere, so its owners are walked outwards to find the nesting
          def handleObjectSelect(ref: q.Ref, named: p.Named) = {

            def mkSelect(owner: q.Symbol) = for {
              tpe <- Retyper.clsSymTyper0(owner)
              (term, c) <- tpe match {
                case s @ p.Type.Struct(rootName, Nil) =>
                  for {
                    c <- ref match {
                      case q.Select(qualifier, _) => c.updateDeps(_.witness(qualifier.tpe.typeSymbol, s)).success
                      case q.Ident(_)             => c.updateDeps(_.witness(owner, s)).success
                    }
                    directRoot = p.Named(rootName.fqn.mkString("_"), s)
                    result <- invokeOrSelect(c)(ref.symbol, Some(selectExpr(Nil, directRoot)))(
                      selectExpr(directRoot :: Nil, named).success
                    )
                  } yield result

                case bad =>
                  s"Illegal type ($bad) derived for owner of ${named.repr}, expecting an object class with no generics and type vars".fail
              }
            } yield (term, c)

            Retyper
              .ownersList(ref.symbol)
              .takeWhile(Retyper.isModuleClass(_))
              .toList match {
              case Nil =>
                // `foo` in `Y.foo` can belong to a class that `object Y` extends, which only the receiver type shows

                ref.tpe match {
                  case q.TermRef(root, _) =>
                    root.classSymbol.filter(_.flags.is(q.Flags.Module)).map(mkSelect(_))
                  case _ =>
                    None
                }

              case owner :: _ => Some(mkSelect(owner))
            }
          }

          def mkThisVar(clsSymbol: q.Symbol) = for {
            tpe <- Retyper.clsSymTyper0(clsSymbol) // TODO generics
            c <- (clsSymbol.tree, tpe) match {
              case (clsDef: q.ClassDef, s @ p.Type.Struct(_, _)) if !clsSymbol.flags.is(q.Flags.Module) =>
                c.bindThis(clsDef, s)
              case _ => c.success
            }
          } yield (p.Named("this", tpe), c)

          // implicit `this` only for bare idents and `this.x`; `param.x` qualifies on the parameter
          def handleThisRef(ref: q.Ref, named: p.Named) =
            if (isOwnMember(c.root, ref) && !Retyper.isModuleClass(ref.symbol.maybeOwner)) {
              val refSymbol = ref.symbol
              val ownerSym  = refSymbol.owner
              Some(for {
                (thisCls, c) <- mkThisVar(ownerSym)
                (invoke, c) <- invokeOrSelect(c)(refSymbol, Some(selectExpr(Nil, thisCls)))(
                  selectExpr(thisCls :: Nil, named).success
                )
              } yield (invoke, c))
            } else None

          // a Java static method belongs to no instance, so it never takes its class's module as a receiver
          def handleJavaStatic(ref: q.Ref) = {
            val sym = ref.symbol
            Option.when(isJavaStatic(sym))(invokeOrSelect(c)(sym, None)("not a value".fail))
          }

          val refSym = refTpe.typeSymbol

          // `ObjA.ObjB` and `($x: ObjA).ObjB` both resolve to `ObjB`
          if (Retyper.isModuleClass(refSym)) {
            tpe match {
              case s @ p.Type.Struct(name, _) =>
                (
                  selectExpr(Nil, p.Named(name.fqn.mkString("_"), tpe)),
                  c.updateDeps(_.witness(refSym, s))
                ).success
              case bad =>
                s"Type assertion failed; ref `${ref.show}` is a module but typer disagrees (tpe = ${bad.repr})".fail
            }
          } else
            ref match {
              case ident @ q.Ident(s) =>
                // inlining can give the ident a synthetic name, so the TermRef's name wins
                val sym = ident.symbol
                val name = ident.tpe match {
                  case q.TermRef(_, name) if name != s => name
                  case _                               => s
                }
                val localTpe = c.closures.get(sym).fold(tpe)(dd => p.Type.FnRef(c.fnSym(dd.symbol)))
                val local    = p.Named(name, localTpe)

                handleThisRef(ident, local)
                  .orElse(handleJavaStatic(ident))
                  .orElse(handleObjectSelect(ident, local))
                  .getOrElse {
                    def synthesiseSelectOnMethodWithReceiver(classSym: q.Symbol) =
                      Retyper.clsSymTyper0(classSym).map(classSym.tree -> _).flatMap {
                        case (clsDef: q.ClassDef, structTpe @ p.Type.Struct(_, _)) =>
                          c.bindOwner(classSym, clsDef, structTpe).flatMap { (self, c) =>
                            invokeOrSelect(c)(sym, Some(selectExpr(Nil, self)))(
                              selectExpr(self :: Nil, local).success
                            )
                          }
                        case (illegal, badTpe) =>
                          s"Unexpected tree $illegal with type $badTpe when resolving local dummy".fail
                      }

                    val capturedBy =
                      Retyper.owningClassSymbol(c.root).filter(Retyper.capturedLocals(_).contains(sym))
                    if (sym.isValDef && capturedBy.isDefined) {
                      val boxed = Retyper.isRecursiveField(capturedBy.get, sym.termRef.widen)
                      val steps = p.PathStep.Field(Retyper.capturedField(sym)) ::
                        Option.when(boxed)(p.PathStep.Deref).toList
                      mkThisVar(capturedBy.get).flatMap { (self, c) =>
                        invokeOrSelect(c)(sym, None)(p.Expr.Alias(p.Term.Select(self, steps, local.tpe)).success)
                      }
                    } else if (sym.isValDef) {

                      val (name_, c_) = c.mkName(sym)
                      val value       = selectExpr(Nil, p.Named(name_, local.tpe))
                      callable.filter(_ => Retyper.isByNameParam(sym) && termArgss.isEmpty) match {
                        case Some(thunk) => c_.invokeCallableOn(ident, value, thunk, tpe0, Nil).success
                        case None        => invokeOrSelect(c_)(sym, None)(value.success)
                      }
                    } else if (sym.isDefDef) {
                      Retyper
                        .owningClassSymbol(sym)
                        .failIfEmpty(s"$sym does not contain an implementation")
                        .flatMap(synthesiseSelectOnMethodWithReceiver(_))
                    } else {
                      throw RuntimeException(s"Unexpected $sym, not a valdef or defdef!")
                    }
                  }
              case select @ q.Select(q.Super(term, _), name) =>
                val selectSym = select.symbol
                val superSym  = selectSym.owner
                val superTpe  = term.tpe
                for {
                  // the context is dropped, as it binds `this` to the wrong class
                  (thisCls, _) <- mkThisVar(superSym)
                  c <- (superSym.tree, thisCls.tpe) match {
                    case (clsDef: q.ClassDef, structTpe: p.Type.Struct) =>
                      c.updateDeps(_.witness(clsDef, structTpe)).success
                    case (bad, badSuperTpe) => s"super class $badSuperTpe is not backed by a class tree: $bad".fail
                  }

                  superSubclassSymbol <- superTpe.classSymbol
                    .failIfEmpty(s"subclass of superclass ${superTpe.show} does not have a class symbol")
                  superSubclassTpe <- Retyper.clsSymTyper0(superSubclassSymbol)

                  c <- c.down(select).success
                  castResult = c.down(select).named(thisCls.tpe)
                  c <- (c ::= p.Stmt.Var(
                    castResult,
                    Some(p.Expr.Cast(selectTerm(Nil, thisCls.copy(tpe = superSubclassTpe)), thisCls.tpe))
                  )).success
                  (term, c) <- invokeOrSelect(c)(selectSym, Some(selectExpr(Nil, castResult)))(
                    "illegal selection of a non DefDef symbol from super".fail
                  )
                } yield (term, c)
              case select @ q.Select(root, name) =>
                val named = p.Named(name, tpe)
                handleThisRef(select, named)
                  .orElse(handleJavaStatic(select))
                  .orElse(handleObjectSelect(select, named))
                  .orElse(
                    Option(root)
                      .collect { case r: q.Ref => Retyper.callableVar(r.symbol) }
                      .flatten
                      .filter(_ => name == "apply" && termArgss.nonEmpty)
                      .map(callable => c.invokeCallable(root, callable, tpe, termArgss))
                  )
                  .orElse(
                    c.closures
                      .get(root.symbol)
                      .orElse(closureDefOf(root))
                      .filter(_ => termArgss.nonEmpty)
                      .map(dd => invokeClosureDef(c, dd, tpe, tpeArgs, termArgss))
                  )
                  .getOrElse {
                    c.copy(deferred = Nil).mapTerm(root).flatMap { (receiver, receiverCtx) =>
                      val (resRoot, keptCtx) =
                        receiverCtx.preserve(receiver, receiverCtx.stmts.drop(c.stmts.size), c.deferred)
                      val resCtx = keptCtx.copy(deferred = c.deferred).settle(c.stmts.size)
                      resRoot match {
                        case p.Expr.Alias(prev: p.Term.Select) =>
                          val boxed = select.symbol.isValDef &&
                            isRecursiveMember(select.symbol.maybeOwner, select.symbol)
                          val steps = p.PathStep.Field(named.symbol) :: Option.when(boxed)(p.PathStep.Deref).toList
                          val fused: p.Term.Select = p.Term.Select(prev.root, prev.steps ++ steps, named.tpe)
                          invokeOrSelect(resCtx)(select.symbol, Some(resRoot))(p.Expr.Alias(fused).success)
                        case _ =>
                          invokeOrSelect(resCtx)(select.symbol, Some(resRoot))(
                            "illegal selection of a non DefDef symbol from a primitive term (i.e `{ 1.$name }` )".fail
                          )
                      }
                    }
                  }
            }
      }
    }

    private def bindTerm(e: p.Expr): (p.Term, q.RemapContext) = e match {
      case p.Expr.Alias(term) => (term, c)
      case other =>
        val (n, c0) = c.freshNamed(other.tpe)
        (selectTerm(Nil, n), c0 ::= p.Stmt.Var(n, Some(other)))
    }

    // a recursive field holds a pointer, so a constructed value is copied into a kernel allocation
    private def boxRecursive(value: p.Expr, to: p.Type): Result[(p.Expr, q.RemapContext)] = (value.tpe, to) match {
      case (from: p.Type.Struct, p.Type.Ptr(root, space)) =>
        val (v, c0)    = c.bindTerm(value)
        val (slot, c1) = c0.freshNamed(p.Type.Ptr(root, space))
        val alloc      = p.Stmt.Var(slot, Some(p.Expr.Alloc(root, p.Term.IntS32Const(1), space, p.Region.Opaque)))
        if (from == root)
          (
            selectExpr(Nil, slot),
            c1 ::= (alloc, p.Stmt.Update(selectTerm(Nil, slot), p.Term.IntS32Const(0), v))
          ).success
        else {
          val (view, c2) = c1.freshNamed(p.Type.Ptr(from, space))
          (
            selectExpr(Nil, slot),
            c2 ::= (
              alloc,
              p.Stmt.Var(view, Some(p.Expr.Cast(selectTerm(Nil, slot), view.tpe))),
              p.Stmt.Update(selectTerm(Nil, view), p.Term.IntS32Const(0), v)
            )
          ).success
        }
      case _ => (value, c).success
    }

    private def combine(xs: List[p.Term], op: (p.Term, p.Term) => p.Intr): (Option[p.Term], q.RemapContext) =
      xs.foldLeft((Option.empty[p.Term], c)) {
        case ((None, c0), x)      => (Some(x), c0)
        case ((Some(acc), c0), x) => c0.bindTerm(p.Expr.IntrOp(op(acc, x))).leftMap(Option(_))
      }

    private def bindAll(elems: List[q.Term]): Result[(List[p.Term], q.RemapContext)] =
      c.mapTerms(elems)
        .map((values, c0) =>
          values.foldLeft((List.empty[p.Term], c0)) { case ((acc, cx), e) => cx.bindTerm(e).leftMap(acc :+ _) }
        )

    private def fill(comp: p.Type, values: List[p.Term]): (p.Term.Select, q.RemapContext) = {
      val (buf, c0) = c.freshNamed(p.Type.Ptr(comp, p.Type.Space.Global))
      val alloc     = p.Expr.Alloc(comp, p.Term.IntS32Const(values.size), p.Type.Space.Global, p.Region.Opaque)
      (
        selectTerm(Nil, buf),
        c0.::=(
          p.Stmt.Var(buf, Some(alloc)) ::
            values.zipWithIndex.map((v, i) => p.Stmt.Update(selectTerm(Nil, buf), p.Term.IntS32Const(i), v))*
        )
      )
    }

    private def arrayLiteral(array: q.Term, elems: List[q.Term]): Result[(p.Expr, q.RemapContext)] =
      for {
        (_ -> tpe, c0) <- c.retype(array.tpe)
        comp <- tpe match {
          case p.Type.Ptr(comp, _) => comp.success
          case bad                 => c0.fail(s"`${q.safeShow(array)}` is not an array, it typed as ${bad.repr}")
        }
        (values, c1) <- c0.bindAll(elems)
      } yield c1.fill(comp, values).leftMap(p.Expr.Alias(_))

    private def stringLiteral(v: String): Result[(p.Expr, q.RemapContext)] =
      c.retype(q.defn.StringClass.typeRef).map { case (_ -> tpe, c0) =>
        c0.seqOf(p.Type.IntU16, v.toList.map(p.Term.IntU16Const(_)), tpe)
      }

    private def seqOf(comp: p.Type, values: List[p.Term], as: p.Type): (p.Expr, q.RemapContext) = {
      val (buf, c0) = c.fill(comp, values)
      val (seq, c1) = c0.freshNamed(as)
      val fields    = List("length_" -> p.Term.IntS32Const(values.size), "data" -> buf)
      (
        selectExpr(Nil, seq),
        c1.::=(p.Stmt.Var(seq, None) :: fields.map { (name, value) =>
          p.Stmt.Mut(selectTerm(Nil, seq).field(name, value.tpe), p.Expr.Alias(value))
        }*)
      )
    }

    // every mirrored sequence is laid out as a length and a buffer, so a literal is built as a `Seq` and reinterpreted
    private def seqLiteral(elems: List[q.Term], elem: q.TypeRepr, as: q.TypeRepr): Result[(p.Expr, q.RemapContext)] =
      for {
        (_ -> seqTpe, c0) <- c.retype(q.Symbol.requiredClass("scala.collection.immutable.Seq").typeRef.appliedTo(elem))
        (_ -> asTpe, c1)  <- c0.retype(as)
        (_ -> comp, c2)   <- c1.retype(elem)
        (values, c3)      <- c2.bindAll(elems)
        (seq, c4) = c3.seqOf(comp, values, seqTpe)
      } yield
        if (seqTpe == asTpe) (seq, c4)
        else c4.bindTerm(p.Expr.Cast(asTerm(seq), asTpe)).leftMap(p.Expr.Alias(_))

    // sub-patterns read through the tested value, so they run only once the test holds
    private def nested(test: p.Term)(
        inner: q.RemapContext => Result[(Option[p.Term], q.RemapContext)]
    ): Result[(Option[p.Term], q.RemapContext)] =
      inner(c.noStmts).map { (cond, c0) =>
        (c0.stmts, cond) match {
          case (Nil, None) => (Some(test), c0.replaceStmts(c.stmts))
          case (stmts, cond) =>
            val (ok, c1) = c0.freshNamed(p.Type.Bool1)
            val set      = p.Stmt.Mut(selectTerm(Nil, ok), p.Expr.Alias(cond.getOrElse(p.Term.Bool1Const(true))))
            (
              Some(selectTerm(Nil, ok)),
              c1.replaceStmts(
                c.stmts ++ List(
                  p.Stmt.Var(ok, Some(p.Expr.Alias(p.Term.Bool1Const(false))), isMutable = true),
                  p.Stmt.Cond(test, stmts :+ set, Nil)
                )
              )
            )
        }
      }

    private def dataOf(list: p.Term.Select): p.Type = list.tpe match {
      case p.Type.Struct(_, comp :: Nil) => p.Type.Ptr(comp, p.Type.Space.Global)
      case _                             => p.Type.Ptr(p.Type.Nothing, p.Type.Space.Global)
    }

    private def castTo(scrut: p.Term, tested: q.TypeRepr): Result[(p.Term, q.RemapContext)] =
      if (isOption(tested)) (scrut, c).success
      else c.retype(tested).map { case (_ -> tpe, c0) => c0.bindTerm(p.Expr.Cast(scrut, tpe)) }

    private def testType(scrutRepr: q.TypeRepr, scrut: p.Term, tested: q.TypeRepr): Result[(p.Term, q.RemapContext)] =
      tested.classSymbol match {
        case Some(cls) => c.testClass(scrutRepr, scrut, cls)
        case None      => c.fail(s"Runtime type test of `${scrutRepr.show}` against `${tested.show}` is unsupported")
      }

    // a parameterless enum case has no class of its own, so it is witnessed as a struct named after it
    private def witnessCandidate(k: q.Symbol): Result[q.RemapContext] =
      if (Retyper.isEnumCase(k)) {
        val struct: p.Type.Struct = p.Type.Struct(Retyper.structName0(k), Nil)
        c.updateDeps(d => d.copy(classes = d.classes |+| Map(k -> Set(struct)))).success
      } else c.retype(k.typeRef).map(_._2)

    private def testClass(scrutRepr: q.TypeRepr, scrut: p.Term, cls: q.Symbol): Result[(p.Term, q.RemapContext)] =
      (scrutRepr.classSymbol, scrut) match {
        case (_, defined: p.Term.Select) if isOption(scrutRepr) =>
          val flag = defined.field(Symbols.OptionDefined, p.Type.Bool1)
          if (isNone(cls)) c.bindTerm(p.Expr.IntrOp(p.Intr.LogicNot(flag))).success
          else (flag, c).success
        case (Some(root), _: p.Term.Select) =>
          Dispatch
            .concreteBelow(root, Dispatch.compilationUnit)
            .foldLeftM(c)((cx, k) => cx.witnessCandidate(k))
            .map(
              _.bindTerm(
                p.Expr.Invoke(
                  p.Type.FnRef(Devirtualise.typeTest(Retyper.structName0(cls))),
                  Nil,
                  Some(scrut),
                  Nil,
                  p.Type.Bool1
                )
              )
            )
        case _ => c.fail(s"Runtime type test of `${scrutRepr.show}` against `${cls.fullName}` is unsupported")
      }

    private def mapPattern(
        scrutRepr: q.TypeRepr,
        scrut: p.Term,
        pattern: q.Tree
    ): Result[(Option[p.Term], q.RemapContext)] =
      pattern match {
        case q.Wildcard() | q.Ident("_") => (None, c).success
        case q.Bind(_, inner) =>
          val bound = inner match {
            case q.TypedOrTest(_, tpt) if !(scrutRepr <:< tpt.tpe) => c.castTo(scrut, tpt.tpe)
            case _                                                 => (scrut, c).success
          }
          bound.flatMap((term, c0) =>
            c0.copy(refs = c0.refs + (pattern.symbol -> p.Expr.Alias(term))).mapPattern(scrutRepr, scrut, inner)
          )
        case q.TypedOrTest(inner, tpt) if scrutRepr <:< tpt.tpe => c.mapPattern(scrutRepr, scrut, inner)
        case q.TypedOrTest(q.Unapply(_, _, head :: tail :: Nil), tpt) if isCons(scrutRepr, tpt.tpe) =>
          scrut match {
            case list: p.Term.Select =>
              val (len, data) = (list.field("length_", p.Type.IntS32), list.field("data", c.dataOf(list)))
              val comp        = data.tpe match { case p.Type.Ptr(comp, _) => comp; case other => other }
              val (rest, c0)  = c.freshNamed(list.tpe)
              val (next, c1)  = c0.freshNamed(data.tpe)
              val (size, c2)  = c1.bindTerm(p.Expr.IntrOp(p.Intr.Sub(len, p.Term.IntS32Const(1), p.Type.IntS32)))
              val (test, c3)  = c2.bindTerm(p.Expr.IntrOp(p.Intr.LogicGt(len, p.Term.IntS32Const(0))))
              val (head0, c4) = c3.freshNamed(comp)
              val restTerm    = selectTerm(Nil, rest)
              val first       = selectTerm(Nil, head0)
              val bound = c4 ::= (
                p.Stmt.Var(rest, None),
                p.Stmt.Var(
                  next,
                  Some(p.Expr.RefTo(data, Some(p.Term.IntS32Const(1)), comp, p.Type.Space.Global, p.Region.Opaque))
                ),
                p.Stmt.Mut(restTerm.field("length_", p.Type.IntS32), p.Expr.Alias(size)),
                p.Stmt.Mut(restTerm.field("data", data.tpe), p.Expr.Alias(selectTerm(Nil, next))),
                p.Stmt.Var(head0, None, isMutable = true)
              )
              bound.nested(test) { cx =>
                for {
                  (h, c5) <- (cx ::= p.Stmt.Mut(first, p.Expr.Index(data, p.Term.IntS32Const(0), comp)))
                    .mapPattern(scrutRepr.typeArgs.headOption.getOrElse(q.defn.AnyClass.typeRef), first, head)
                  (t, c6) <- c5.mapPattern(scrutRepr, restTerm, tail)
                } yield c6.combine(h.toList ++ t.toList, p.Intr.LogicAnd(_, _))
              }
            case bad => c.fail(s"Cannot destructure `${bad.repr}`, the scrutinee must be a selectable value")
          }
        case nil: q.Ref
            if isList(scrutRepr) && nil.symbol == q.Symbol.requiredModule("scala.collection.immutable.Nil") =>
          scrut match {
            case list: p.Term.Select =>
              c.bindTerm(p.Expr.IntrOp(p.Intr.LogicEq(list.field("length_", p.Type.IntS32), p.Term.IntS32Const(0))))
                .leftMap(Option(_))
                .success
            case bad => c.fail(s"Cannot match `Nil` against `${bad.repr}`")
          }
        case r: q.Ref if singletonOf(r).isDefined =>
          c.testClass(scrutRepr, scrut, singletonOf(r).get).map((test, c0) => (Some(test), c0))
        case q.TypedOrTest(inner, tpt) =>
          for {
            (test, c0) <- c.testType(scrutRepr, scrut, tpt.tpe)
            (cast, c1) <- c0.castTo(scrut, tpt.tpe)
            r          <- c1.nested(test)(_.mapPattern(tpt.tpe, cast, inner))
          } yield r
        case q.Unapply(_, _, pats) =>
          val fields = scrutRepr.typeSymbol.caseFields
          scrut match {
            case _ if fields.size != pats.size =>
              c.fail(s"Pattern `${q.safeShow(pattern)}` is not a case class extractor of `${scrutRepr.show}`")
            case select: p.Term.Select =>
              fields
                .zip(pats)
                .foldLeftM((List.empty[p.Term], c)) { case ((acc, c0), (field, pat)) =>
                  val fieldRepr = scrutRepr.memberType(field)
                  for {
                    (_ -> fieldTpe, c1) <- c0.retype(fieldRepr)
                    steps = p.PathStep.Field(field.name) ::
                      Option.when(isRecursiveMember(scrutRepr.typeSymbol, field))(p.PathStep.Deref).toList
                    fieldTerm = p.Term.Select(select.root, select.steps ++ steps, fieldTpe)
                    (cond, c2) <- c1.mapPattern(fieldRepr, fieldTerm, pat)
                  } yield (acc ++ cond.toList, c2)
                }
                .map((conds, c0) => c0.combine(conds, p.Intr.LogicAnd(_, _)))
            case bad => c.fail(s"Cannot destructure `${bad.repr}`, the scrutinee must be a selectable value")
          }
        case lit @ q.Literal(_) =>
          c.mapTerm(lit)
            .map((value, c0) => c0.bindTerm(p.Expr.IntrOp(p.Intr.LogicEq(scrut, asTerm(value)))).leftMap(Option(_)))
        case q.Alternatives(alts) =>
          alts
            .foldLeftM((List.empty[Option[p.Term]], c)) { case ((acc, c0), alt) =>
              c0.mapPattern(scrutRepr, scrut, alt).map((cond, c1) => (acc :+ cond, c1))
            }
            .map((conds, c0) =>
              if (conds.contains(None)) (None, c0) else c0.combine(conds.flatten, p.Intr.LogicOr(_, _))
            )
        case bad => c.fail(s"Unsupported pattern `${q.safeShow(bad)}`")
      }

    private def mapMatch(m: q.Match, eventualTpe: Option[p.Type]): Result[(p.Expr, q.RemapContext)] = {
      val scrutRepr = m.scrutinee.tpe.widenTermRefByName.dealias.simplified
      for {
        (_ -> matchTpe0, c0) <- c.retype(m.tpe)
        matchTpe = matchTpe0 match {
          case p.Type.Nothing => eventualTpe.getOrElse(p.Type.Unit0)
          case t              => t
        }
        (scrutExpr, cs) <- c0.down(m).mapTerm(m.scrutinee)
        (scrut, cb)   = cs.bindTerm(scrutExpr)
        (result, c1)  = cb.freshNamed(matchTpe)
        (matched, c2) = c1.freshNamed(p.Type.Bool1)
        matchedTerm   = selectTerm(Nil, matched)
        start = c2 ::= (
          p.Stmt.Var(result, None, isMutable = true),
          p.Stmt.Var(matched, Some(p.Expr.Alias(p.Term.Bool1Const(false))), isMutable = true)
        )
        (cN, _) <- m.cases.zipWithIndex.foldLeftM((start, false)) {
          case (done @ (_, true), _) => done.success
          case ((cAcc, false), (kase, idx)) =>
            for {
              (cond, cPat) <- cAcc.noStmts.down(kase.pattern).mapPattern(scrutRepr, scrut, kase.pattern)
              (guard, cGuard) <- kase.guard.fold((Option.empty[p.Term], cPat.noStmts).success) { g =>
                cPat.noStmts.down(g).mapTerm(g).map((e, cx) => cx.bindTerm(e).leftMap(Option(_)))
              }
              (body, cBody)     <- cGuard.noStmts.down(kase.rhs).mapTerm(kase.rhs, Some(matchTpe))
              (writeBack, cMut) <- cBody.mkMut(kase.rhs, selectExpr(Nil, result), body)
            } yield {
              val onMatch = cBody.stmts ++ writeBack :+ p.Stmt.Mut(matchedTerm, p.Expr.Alias(p.Term.Bool1Const(true)))
              val guarded = guard.fold(cGuard.stmts ++ onMatch)(g => cGuard.stmts :+ p.Stmt.Cond(g, onMatch, Nil))
              val tested  = cond.fold(cPat.stmts ++ guarded)(t => cPat.stmts :+ p.Stmt.Cond(t, guarded, Nil))
              val cNext =
                if (idx == 0) cMut.replaceStmts(cAcc.stmts ++ tested)
                else {
                  val (unmatched, cu) = cMut.freshNamed(p.Type.Bool1)
                  cu.replaceStmts(
                    cAcc.stmts ++ List(
                      p.Stmt.Var(unmatched, Some(p.Expr.IntrOp(p.Intr.LogicNot(matchedTerm)))),
                      p.Stmt.Cond(selectTerm(Nil, unmatched), tested, Nil)
                    )
                  )
                }
              (cNext, cond.isEmpty && guard.isEmpty)
            }
        }
      } yield (selectExpr(Nil, result), cN)
    }

    def conform(value: p.Expr, to: p.Type): Result[(p.Expr, q.RemapContext)] = (value.tpe, to) match {
      case (p.Type.Struct(from, _), p.Type.Struct(target, _)) if from != target && structConforms(c, from, target) =>
        c.upcast(value, to)
      case _ => (value, c).success
    }

    // a padded parent holds any subclass, so the value is stored through a view of the parent's slot
    private def upcast(value: p.Expr, to: p.Type): Result[(p.Expr, q.RemapContext)] = (value.tpe, to) match {
      // escape analysis loses a pointer stored through a stack view, but follows one stored into a heap slot
      case (from @ p.Type.Struct(name, _), p.Type.Struct(_, _))
          if from != to && (holdsBoxedField(name) || holdsHeapPointer(c, name)) =>
        c.boxRecursive(value, p.Type.Ptr(to, p.Type.Space.Global)).map { (boxed, c0) =>
          val (slot, c1) = c0.bindTerm(boxed)
          val (out, c2)  = c1.freshNamed(to)
          (selectExpr(Nil, out), c2 ::= p.Stmt.Var(out, Some(p.Expr.Index(slot, p.Term.IntS32Const(0), to))))
        }
      case (from @ p.Type.Struct(_, _), p.Type.Struct(_, _)) if from != to =>
        val (v, c0)    = c.bindTerm(value)
        val (slot, c1) = c0.freshNamed(to)
        val (ref, c2)  = c1.freshNamed(p.Type.Ptr(to, p.Type.Space.Private))
        val (view, c3) = c2.freshNamed(p.Type.Ptr(from, p.Type.Space.Private))
        (
          selectExpr(Nil, slot),
          c3 ::= (
            p.Stmt.Var(slot, None, isMutable = true),
            p.Stmt.Var(
              ref,
              Some(p.Expr.RefTo(selectTerm(Nil, slot), None, to, p.Type.Space.Private, p.Region.Rooted(slot)))
            ),
            p.Stmt.Var(view, Some(p.Expr.Cast(selectTerm(Nil, ref), view.tpe))),
            p.Stmt.Update(selectTerm(Nil, view), p.Term.IntS32Const(0), v)
          )
        ).success
      case _ => (value, c).success
    }

    private def mkMut(t: q.Tree, lhs: p.Expr, rhs: p.Expr): Result[(List[p.Stmt], q.RemapContext)] = {
      val lhsSelect: p.Term.Select = lhs match {
        case p.Expr.Alias(s: p.Term.Select) => s
        case other => throw IllegalStateException(s"mkMut lhs must be an Alias(Term.Select); got ${other.repr}")
      }
      if (rhs.tpe == p.Type.Nothing) {
        (Nil, c).success
      } else if (lhs.tpe == rhs.tpe) {
        (p.Stmt.Mut(lhsSelect, rhs) :: Nil, c).success
      } else if (lhs.tpe.isInstanceOf[p.Type.Struct] && rhs.tpe.isInstanceOf[p.Type.Struct]) {
        c.noStmts
          .upcast(rhs, lhs.tpe)
          .map((value, c0) => (c0.stmts :+ p.Stmt.Mut(lhsSelect, value), c0.replaceStmts(c.stmts)))
      } else {
        val c0       = c.down(t)
        val tempName = c0.named(rhs.tpe)
        (
          p.Stmt.Var(tempName, Some(rhs)) ::
            p.Stmt.Mut(lhsSelect, p.Expr.Cast(selectTerm(Nil, tempName), lhs.tpe)) :: Nil,
          c0
        ).success
      }
    }

    def mapTerm(
        term: q.Term,
        eventualTpe: Option[p.Type] = None,
        tpeArgs: List[p.Type] = Nil,
        termArgss: List[List[p.Expr]] = Nil
    ): Result[(p.Expr, q.RemapContext)] = {

      val c1      = c
      val termTpe = term.tpe

      def typedVar(source: q.TypeRepr) = c1.retype(source).map { case (_ -> tpe, c) =>
        val name = c.named(tpe)
        (selectExpr(Nil, name), c.down(term) ::= p.Stmt.Var(name, None))
      }

      // Scala 3.7 inlines ClassTag.apply into a Block the term mapper cannot traverse; use an empty ClassTag struct
      val isClassTagTpe = termTpe.widenTermRefByName.dealias match {
        case q.AppliedType(ctor, _) => ctor.typeSymbol.fullName == "scala.reflect.ClassTag"
        case _                      => false
      }
      // Stdlib Numeric and Ordering instances (`Numeric.IntIsIntegral`, `Ordering.Int`) are opaque dictionaries the
      // mirrors ignore, and reflecting on their module struct fails on the library's pickles, so they are replaced with
      // an empty `Numeric[T]` or `Ordering[T]` struct.
      val numericInstance = term match {
        case r: q.Ref if tpeArgs.isEmpty && termArgss.isEmpty && r.symbol.flags.is(q.Flags.Module) =>
          List("scala.math.Numeric", "scala.math.Ordering").view
            .map(cls => termTpe.baseType(q.Symbol.requiredClass(cls)))
            .collectFirst { case instance @ q.AppliedType(_, _) => instance }
        case _ => None
      }
      val shortCircuit = if (isClassTagTpe && tpeArgs.isEmpty && termArgss.isEmpty) Some(termTpe) else numericInstance
      val fused        = Option.when(tpeArgs.isEmpty && termArgss.isEmpty)(fusedWithFilter(c1.root, term)).flatten
      if (shortCircuit.isDefined) typedVar(shortCircuit.get)
      else if (fused.isDefined) (c1 !! term).mapTerm(fused.get, eventualTpe)
      else {
        (tpeArgs, termArgss, term) match {
          case (Nil, Nil, q.Return(expr, from)) if from == c1.root =>
            c1.down(term).mapTerm(expr).map { case (value, c) =>
              (p.Expr.Alias(p.Term.Poison(p.Type.Nothing)), c ::= p.Stmt.Return(value))
            }
          case (Nil, Nil, q.Return(expr, from)) =>
            from.tree match {
              case dd: q.DefDef if Retyper.ownersList(c1.root).contains(from) =>
                for {
                  (value, c)    <- c1.down(term).mapTerm(expr)
                  (_ -> rtn, c) <- c.retype(dd.returnTpt.tpe)
                  (raised, c0)  <- c.conform(value, rtn)
                  (v, c1) = c0.bindTerm(raised)
                } yield (p.Expr.Alias(p.Term.Poison(p.Type.Nothing)), c1 ::= p.Stmt.Raise(v, nonLocalReturn(from, rtn)))
              case _ => c1.fail(s"Non-local return from ${from.fullName} is unsupported")
            }
          case (Nil, Nil, q.Apply(fn, raised :: Nil)) if isThrow(fn) =>
            raised match {
              case q.Apply(q.Select(q.New(tpt), _), message :: Nil) =>
                exceptionClassName(tpt.tpe) match {
                  case Left(error) => error.fail
                  case Right(name) =>
                    (constantMessage(message), isStringLiteral(message)) match {
                      case (Some(_), true) =>
                        val raise = q.Select.unique(
                          q.Ref(q.Symbol.requiredModule("polyregion.scalalang.intrinsics")),
                          "raiseNamed"
                        )
                        for {
                          (expr, cExpr) <- c1.mapRaiseNamed(term, raise, message, name)
                          (varName, cFinal) = cExpr.mkName(fn.symbol)
                        } yield (
                          p.Expr.Alias(p.Term.Unit0Const),
                          cFinal ::= p.Stmt.Var(p.Named(varName, p.Type.Unit0), Some(expr))
                        )
                      case _ => "Unsupported `throw`; PolyRegion kernels cannot throw".fail
                    }
                }
              case q.Apply(q.Select(q.New(_), _), _) => "Unsupported `throw`; PolyRegion kernels cannot throw".fail
              case _: q.Ref                          => "Unsupported `throw`; PolyRegion kernels cannot throw".fail
              case q.Apply(raisedFn, _) if isScalaOrJava(raisedFn) =>
                (p.Expr.Alias(p.Term.Poison(p.Type.Nothing)), c1).success
              case _ => "Unsupported `throw`; PolyRegion kernels cannot throw".fail
            }
          case (Nil, Nil, q.NamedArg(name, rhs)) => (c1 !! term).mapTerm(rhs)
          case (ta, ts, q.Typed(x, _)) =>
            (c1 !! term).mapTerm(x, tpeArgs = ta, termArgss = ts)
          case (ta, ts, q.Inlined(Some(call: q.Term), _, _))
              if InterfaceResolver.interfaceIdentity(call.symbol).isDefined => // a launch stub reached inside a region
            (c1 !! term).mapTerm(call, tpeArgs = ta, termArgss = ts)
          case (ta, ts, q.Inlined(call, bindings, expansion)) =>
            for {
              (_, c) <- (c1 !! term).mapTrees(bindings)
              (v, c) <- (c !! term).mapTerm(expansion, tpeArgs = ta, termArgss = ts)
            } yield (v, c)
          case (Nil, Nil, q.Literal(q.BooleanConstant(v))) => (p.Expr.Alias(p.Term.Bool1Const(v)), c1 !! term).pure
          case (Nil, Nil, q.Literal(q.IntConstant(v)))     => (p.Expr.Alias(p.Term.IntS32Const(v)), c1 !! term).pure
          case (Nil, Nil, q.Literal(q.FloatConstant(v)))   => (p.Expr.Alias(p.Term.Float32Const(v)), c1 !! term).pure
          case (Nil, Nil, q.Literal(q.DoubleConstant(v)))  => (p.Expr.Alias(p.Term.Float64Const(v)), c1 !! term).pure
          case (Nil, Nil, q.Literal(q.LongConstant(v)))    => (p.Expr.Alias(p.Term.IntS64Const(v)), c1 !! term).pure
          case (Nil, Nil, q.Literal(q.ShortConstant(v)))   => (p.Expr.Alias(p.Term.IntS16Const(v)), c1 !! term).pure
          case (Nil, Nil, q.Literal(q.ByteConstant(v)))    => (p.Expr.Alias(p.Term.IntS8Const(v)), c1 !! term).pure
          case (Nil, Nil, q.Literal(q.CharConstant(v)))    => (p.Expr.Alias(p.Term.IntU16Const(v)), c1 !! term).pure
          case (Nil, Nil, q.Literal(q.UnitConstant()))     => (p.Expr.Alias(p.Term.Unit0Const), c1 !! term).pure
          case (Nil, Nil, q.Literal(q.StringConstant(v)))  => (c1 !! term).stringLiteral(v)
          case (Nil, Nil, q.Literal(q.ClassOfConstant(_))) => typedVar(termTpe)
          case (Nil, Nil, q.Literal(q.NullConstant())) =>
            val (comp, space) = eventualTpe
              .collect { case p.Type.Ptr(comp, space) => (comp, space) }
              .getOrElse((p.Type.Nothing, p.Type.Space.Global))
            (p.Expr.Alias(p.Term.NullPtrConst(comp, space, p.Region.Opaque)), c1 !! term).pure
          case (Nil, Nil, q.This(_)) =>
            // XXX bindThis records the witness of `this`, which retype does not
            (c1 !! term).retype(termTpe).flatMap {
              case (None -> (s @ p.Type.Struct(_, _)), c) =>
                termTpe.classSymbol.map(_.tree) match {
                  case Some(clsDef: q.ClassDef) =>
                    c.bindThis(clsDef, s).map(c => (selectExpr(Nil, p.Named("this", s)), c !! term))
                  case Some(bad) => s"`this` type symbol points to a non-ClassDef tree: $bad".fail
                  case None      => "`this` does not contain a class symbol".fail
                }
              case (Some(value) -> _, _) => "`this` isn't supposed to have a value".fail /*(value, c).success*/
              case (None -> _, _)        => "`this` isn't typed as a struct type".fail
            }
          case (Nil, Nil, q.Repeated(elems, tpt)) =>
            (c1 !! term).seqLiteral(
              elems,
              tpt.tpe,
              q.Symbol.requiredClass("scala.collection.immutable.Seq").typeRef.appliedTo(tpt.tpe)
            )
          case (Nil, Nil, array) if arrayElems(array).isDefined =>
            (c1 !! term).arrayLiteral(array, arrayElems(array).get)
          case (Nil, Nil, ap @ q.Apply(q.TypeApply(q.Select(_, "apply"), tpt :: Nil), arg :: Nil))
              if isSeq(termTpe) && repeated(arg).isDefined =>
            (c1 !! term).seqLiteral(repeated(arg).get, tpt.tpe, termTpe)
          case (Nil, Nil, q.TypeApply(sel @ q.Select(_, "empty"), tpt :: Nil))
              if isSeq(termTpe) && sel.symbol.owner.flags.is(q.Flags.Module) =>
            (c1 !! term).seqLiteral(Nil, tpt.tpe, termTpe)
          case (Nil, Nil, _: q.Ref) if isNil(termTpe) && eventualTpe.exists(_.isInstanceOf[p.Type.Struct]) =>
            eventualTpe match {
              case Some(as @ p.Type.Struct(_, comp :: Nil)) => (c1 !! term).seqOf(comp, Nil, as).success
              case other => c1.fail(s"`Nil` cannot stand for a `${other.fold("?")(_.repr)}`, which is not a list")
            }
          case (Nil, Nil, q.TypeApply(sel @ q.Select(recv, "isInstanceOf" | "asInstanceOf"), tpt :: Nil))
              if sel.symbol.owner == q.defn.AnyClass &&
                (recv.tpe <:< q.defn.AnyValClass.typeRef) == (tpt.tpe <:< q.defn.AnyValClass.typeRef) =>
            val recvRepr = recv.tpe.widenTermRefByName.dealias.simplified
            for {
              (value, c0) <- (c1 !! term).mapTerm(recv)
              (scrut, c2) = c0.bindTerm(value)
              r <- (sel.name, recvRepr <:< tpt.tpe) match {
                case ("isInstanceOf", true)  => (p.Expr.Alias(p.Term.Bool1Const(true)), c2).success
                case ("isInstanceOf", false) => c2.testType(recvRepr, scrut, tpt.tpe).map(_.leftMap(p.Expr.Alias(_)))
                case (_, true)               => (p.Expr.Alias(scrut), c2).success
                case (_, false)              => c2.castTo(scrut, tpt.tpe).map(_.leftMap(p.Expr.Alias(_)))
              }
            } yield r
          case (Nil, Nil, r: q.Ref) if isNone(r.symbol) =>
            val option = q.Symbol.requiredClass("scala.Option")
            c1.retype(option.typeRef.appliedTo(q.defn.NothingClass.typeRef)).map { case (_ -> fallback, c0) =>
              val tpe = eventualTpe.collect {
                case s @ p.Type.Struct(name, _) if name == Retyper.structName0(option) => s
              }
              val (none, c2) = (c0 !! r).freshNamed(tpe.getOrElse(fallback))
              val flag       = selectTerm(Nil, none).field(Symbols.OptionDefined, p.Type.Bool1)
              (
                selectExpr(Nil, none),
                c2 ::= (p.Stmt.Var(none, None), p.Stmt.Mut(flag, p.Expr.Alias(p.Term.Bool1Const(false))))
              )
            }
          // `Some.apply` is a synthetic companion method with no body, and the same as `new Some`
          case (Nil, Nil, q.Apply(q.TypeApply(sel @ q.Select(_, "apply"), tpt :: Nil), arg :: Nil))
              if sel.symbol.owner == q.Symbol.requiredModule("scala.Some").moduleClass =>
            val some = q.Symbol.requiredClass("scala.Some")
            val ctor = q.Select(q.New(q.Inferred(some.typeRef.appliedTo(tpt.tpe))), some.primaryConstructor)
            (c1 !! term).mapTerm(q.Apply(q.TypeApply(ctor, tpt :: Nil), arg :: Nil), eventualTpe)
          // the enum case is made in place and its tag identifies it, see Devirtualise
          case (Nil, Nil, r: q.Ref) if Retyper.isEnumCase(r.symbol) && !c1.refs.contains(r.symbol) =>
            for {
              (_ -> enumTpe, c0) <- c1.retype(r.symbol.termRef.widen)
              c2                 <- (c0 !! r).witnessCandidate(r.symbol)
              (value, c3) = c2.freshNamed(p.Type.Struct(Retyper.structName0(r.symbol), Nil))
              result <- (c3 ::= p.Stmt.Var(value, None)).upcast(selectExpr(Nil, value), enumTpe)
            } yield result
          // an enum's cases are numbered in declaration order
          case (Nil, Nil, q.Select(recv, "ordinal")) if enumCasesOf(recv.tpe).nonEmpty =>
            val cases = enumCasesOf(recv.tpe)
            for {
              (value, c0) <- (c1 !! term).mapTerm(recv)
              (scrut, c2)   = c0.bindTerm(value)
              (ordinal, c3) = c2.freshNamed(p.Type.IntS32)
              first         = p.Stmt.Var(ordinal, Some(p.Expr.Alias(p.Term.IntS32Const(0))), isMutable = true)
              c4 <- cases.zipWithIndex.drop(1).foldLeftM(c3 ::= first) { case (cx, (k, i)) =>
                cx.testClass(recv.tpe.widenTermRefByName, scrut, k).map { (hit, cy) =>
                  val set = p.Stmt.Mut(selectTerm(Nil, ordinal), p.Expr.Alias(p.Term.IntS32Const(i)))
                  cy ::= p.Stmt.Cond(hit, set :: Nil, Nil)
                }
              }
            } yield (selectExpr(Nil, ordinal), c4)
          // a singleton equals only itself, so comparing with one tests the other side's class
          case (Nil, Nil, q.Apply(q.Select(lhs, op @ ("==" | "!=" | "equals" | "eq" | "ne")), rhs :: Nil))
              if singletonOf(rhs).orElse(singletonOf(lhs)).isDefined &&
                !isList(lhs.tpe.widenTermRefByName) && !isList(rhs.tpe.widenTermRefByName) =>
            val (other, singleton) = singletonOf(rhs).fold((rhs, singletonOf(lhs).get))(s => (lhs, s))
            for {
              (value, c0) <- (c1 !! term).mapTerm(other)
              (scrut, c2) = c0.bindTerm(value)
              (hit, c3) <- c2.testClass(other.tpe.widenTermRefByName, scrut, singleton)
            } yield
              if (op == "!=" || op == "ne") c3.bindTerm(p.Expr.IntrOp(p.Intr.LogicNot(hit))).leftMap(p.Expr.Alias(_))
              else (p.Expr.Alias(hit), c3)
          // a creator application such as `Repeat(3)` leaves `new` at the bare class, so its type arguments go there
          case (_, innerTermArgss, q.TypeApply(sel @ q.Select(q.New(tpt), _), args))
              if args.nonEmpty && tpt.tpe.typeArgs.isEmpty =>
            val applied = q.Select(q.New(q.Inferred(tpt.tpe.appliedTo(args.map(_.tpe)))), sel.symbol)
            (c1 !! term).mapTerm(q.TypeApply(applied, args), tpeArgs = tpeArgs, termArgss = innerTermArgss)
          case (
                _,
                innerTermArgss,
                q.TypeApply(appliedTerm, args)
              ) =>
            for {
              (args, c)    <- c1.retypeAll(args.map(_.tpe))
              (applied, c) <- c.mapTerm(appliedTerm, tpeArgs = args.map(_._2), termArgss = innerTermArgss)
            } yield (applied, c)
          case (refTpeArgs, refTermArgs, r: q.Ref) =>
            c1.refs.get(r.symbol) match {
              case Some(refTerm) =>
                c1.retype(r.tpe).flatMap { case (_ -> tpe, c) =>
                  if (refTerm.tpe != tpe) s"Ref type mismatch (${refTerm.tpe} != $tpe)".fail
                  else (refTerm, c !! r).success
                }
              case None => (c !! r).mapRef0(r, refTpeArgs, refTermArgs)
            }
          case (Nil, Nil, q.New(tpt)) =>
            typedVar(tpt.tpe)
          case (Nil, Nil, ap @ q.Apply(q.TypeApply(r: q.Ref, tpt :: Nil), message :: Nil))
              if isIntrinsicRaise(r.symbol) =>
            exceptionClassName(tpt.tpe) match {
              case Left(error) => error.fail
              case Right(name) =>
                val named = r match {
                  case q.Select(qualifier, _) => q.Select.unique(qualifier, "raiseNamed")
                  case _ =>
                    q.Select.unique(q.Ref(q.Symbol.requiredModule("polyregion.scalalang.intrinsics")), "raiseNamed")
                }
                c1.mapRaiseNamed(ap, named, message, name)
            }
          case (Nil, Nil, ap @ q.Apply(r: q.Ref, args))
              if isMethod(r.symbol, "scala.runtime.Scala3RunTime", "assertFailed") =>
            failureText("assert", "assertion failed", args) match {
              case Left(error) => error.fail
              case Right(text) =>
                (c1 !! ap).mapTerm(
                  q.Select.unique(q.Ref(q.Symbol.requiredModule("polyregion.scalalang.intrinsics")), "assertFailed"),
                  termArgss = (p.Expr.Alias(p.Term.StringConst(text)) :: Nil) :: Nil
                )
            }
          case (Nil, Nil, ap @ q.Apply(r: q.Ref, requirement :: message))
              if isMethod(r.symbol, "scala.Predef", "require") =>
            failureText("require", "requirement failed", message) match {
              case Left(error) => error.fail
              case Right(text) =>
                val intrinsicsRef = q.Ref(q.Symbol.requiredModule("polyregion.scalalang.intrinsics"))
                val raise = q.Apply(
                  q.Select.unique(intrinsicsRef, "raiseNamed"),
                  List(
                    q.Literal(q.StringConstant("java.lang.IllegalArgumentException")),
                    q.Literal(q.StringConstant(text))
                  )
                )
                (c1 !! ap).mapTerm(q.If(requirement, q.Literal(q.UnitConstant()), raise))
            }
          case (Nil, Nil, q.Apply(q.Select(lhs, "+"), rhs :: Nil)) if isString(lhs.tpe) =>
            textOf(rhs).flatMap(r => (c1 !! term).mapTerm(q.Select.overloaded(lhs, "concat", Nil, List(r))))
          case (Nil, Nil, q.Apply(q.Select(lhs, op @ ("contains" | "==" | "!=" | "equals")), rhs :: Nil))
              if isString(lhs.tpe) && isString(rhs.tpe) =>
            val (method, test) = op match {
              case "contains" => ("indexOf", (i: p.Term) => p.Intr.LogicGte(i, p.Term.IntS32Const(0)))
              case "!="       => ("compareTo", (i: p.Term) => p.Intr.LogicNeq(i, p.Term.IntS32Const(0)))
              case _          => ("compareTo", (i: p.Term) => p.Intr.LogicEq(i, p.Term.IntS32Const(0)))
            }
            (c1 !! term).mapTerm(q.Select.overloaded(lhs, method, Nil, List(rhs))).map { (found, c) =>
              val (i, c0) = c.bindTerm(found)
              c0.bindTerm(p.Expr.IntrOp(test(i))).leftMap(p.Expr.Alias(_))
            }
          case (Nil, Nil, q.Apply(q.Select(sc, kind @ ("s" | "raw")), argsTree :: Nil))
              if sc.tpe.widen.typeSymbol == q.Symbol.requiredClass("scala.StringContext") =>
            def literal(s: String) =
              q.Literal(q.StringConstant(if (kind == "s") StringContext.processEscapes(s) else s))
            for {
              parts <- interpolationParts(sc)
                .flatMap(_.traverse(constantMessage(_)))
                .failIfEmpty(s"Cannot read the parts of `${q.safeShow(sc)}`")
              args  <- repeated(argsTree).failIfEmpty(s"Cannot read the arguments of `${q.safeShow(term)}`")
              texts <- args.traverse(textOf(_))
              pieces = parts
                .map(literal)
                .zipAll(texts.map(Some(_)), literal(""), None)
                .flatMap((part, text) => part :: text.toList)
              r <- (c1 !! term).mapTerm(pieces.filter {
                case q.Literal(q.StringConstant("")) => false
                case _                               => true
              } match {
                case Nil => literal("")
                case xs  => xs.reduceLeft((l, r) => q.Select.overloaded(l, "concat", Nil, List(r)))
              })
            } yield r
          case (
                appliedTpeArgs,
                termArgs0,
                ap @ q.Apply(fun, args)
              ) if args.forall(foreignOrdering(_).isEmpty) =>
            val closure = fun match {
              case r: q.Ref if r.symbol.isDefDef => None
              case r: q.Ref                      => c1.closures.get(r.symbol).orElse(closureDefOf(fun))
              case _                             => closureDefOf(fun)
            }
            closure match {
              case Some(dd) =>
                for {
                  (_, c)        <- (c1 !! ap).copy(deferred = Nil).mapTerm(fun)
                  (args, c)     <- c.copy(deferred = c1.deferred).down(ap).mapTerms(args)
                  (_ -> tpe, c) <- c.retype(fun.tpe)
                  (res, c)      <- invokeClosureDef(c.settle(c1.stmts.size), dd, tpe, appliedTpeArgs, args :: termArgs0)
                } yield (res, c)
              case None =>
                for {
                  (args, c) <- c1.noStmts
                    .down(ap)
                    .mapTerms(byNameThunks(c1.root, fun, args), messages = isIntrinsic(fun.symbol))
                  (fun, c) <- (c !! ap)
                    .copy(stmts = Nil, deferred = c.stmts ::: c.deferred)
                    .mapTerm(fun, tpeArgs = appliedTpeArgs, termArgss = args :: termArgs0)
                } yield (fun, c.copy(stmts = c1.stmts ++ c.deferred ++ c.stmts, deferred = Nil))
            }
          case (_, _, q.Apply(_, args)) =>
            val ordering = args.flatMap(foreignOrdering(_)).head
            c1.fail(
              s"Unsupported ordering `${q.safeShow(ordering)}`: " +
                "only the natural ordering, such as `Ordering.Int`, is supported"
            )
          case (_, _, q.Block(stat, expr)) =>
            for {
              (_, c)   <- (c1 !! term).mapTrees(stat)
              (ref, c) <- c.mapTerm(expr, tpeArgs = tpeArgs, termArgss = termArgss)
            } yield (ref, c)
          case (Nil, Nil, q.Assign(lhs, rhs)) =>
            for {
              (rhsRef, rhsCtx) <- c1.noStmts.down(term).mapTerm(rhs)
              (lhsRef, lhsCtx) <- (rhsCtx !! term).copy(stmts = Nil, deferred = rhsCtx.stmts).mapTerm(lhs)
              c = lhsCtx.copy(stmts = c1.stmts ++ lhsCtx.deferred ++ lhsCtx.stmts, deferred = Nil)
              r <- (lhsRef, rhsRef) match {
                case (s @ p.Expr.Alias(p.Term.Select(_, _, _)), assignedRhs) =>
                  c.mkMut(term, s, assignedRhs).map((xs, c0) => (p.Expr.Alias(p.Term.Unit0Const), c0.::=(xs*)))
                case (lhsTerm, rhsTerm) => c.fail(s"Illegal assign LHS,RHS: lhs=${lhsTerm.repr} rhs=$rhsTerm")
              }
            } yield r
          case (Nil, Nil, q.If(cond, thenTerm, elseTerm)) =>
            for {
              (_ -> tpe, c)       <- c1.retype(termTpe) // TODO fold a condition known at type level
              (condTerm, ifCtx)   <- c.down(term).mapTerm(cond)
              (thenTerm, thenCtx) <- ifCtx.noStmts.down(thenTerm).mapTerm(thenTerm)
              (elseTerm, elseCtx) <- thenCtx.noStmts.down(elseTerm).mapTerm(elseTerm)

              _ <-
                if (condTerm.tpe != p.Type.Bool1) s"Cond must be a Bool ref, got $condTerm".fail
                else ().success

              mkCondStmts = (tpe: p.Type) => {
                val (name, c0) = elseCtx.down(term).freshNamed(tpe)
                val result     = p.Stmt.Var(name, None)
                for {
                  (thenStmts, c1) <- c0.mkMut(term, selectExpr(Nil, name), thenTerm)
                  (elseStmts, c2) <- c1.mkMut(term, selectExpr(Nil, name), elseTerm)
                } yield {
                  val cond = p.Stmt.Cond(asTerm(condTerm), thenCtx.stmts ++ thenStmts, elseCtx.stmts ++ elseStmts)
                  (selectExpr(Nil, name), c2.down(term).replaceStmts(ifCtx.stmts :+ result :+ cond))
                }
              }

              // TODO unions take the struct type of the lhs, they need a coproduct
              cond <- (thenTerm.tpe, elseTerm.tpe, eventualTpe) match {
                case (`tpe`, `tpe`, _) =>
                  mkCondStmts(tpe)
                case (p.Type.Nothing, `tpe`, _) =>
                  mkCondStmts(tpe)
                case (`tpe`, p.Type.Nothing, _) =>
                  mkCondStmts(tpe)
                case (p.Type.Nothing, other, _) =>
                  mkCondStmts(other)
                case (other, p.Type.Nothing, _) =>
                  mkCondStmts(other)

                case (
                      p.Type.Struct(_, _),
                      p.Type.Struct(_, _),
                      Some(widened @ p.Type.Struct(_, _))
                    ) =>
                  mkCondStmts(widened)
                // a branch typed by a lower-bounded type parameter (`B >: A`) is the same type once specialised
                case (thenTpe, elseTpe, _) if List(thenTpe, elseTpe).forall(sameUpToVars(_, tpe)) =>
                  mkCondStmts(tpe)
                case _ =>
                  s"condition unification failure, then=${thenTerm.repr} else=${elseTerm.repr}, expr tpe=${tpe.repr} actual=${termTpe.widen.simplified.show}".fail
              }
            } yield cond
          case (Nil, Nil, q.While(cond, body)) =>
            for {
              (condTerm, condCtx) <- c1.noStmts.down(term).mapTerm(cond)
              (_, bodyCtx)        <- condCtx.noStmts.mapTerm(body)
            } yield {
              def hoistDecls(stmts: List[p.Stmt]): List[p.Stmt] = stmts.flatMap {
                case p.Stmt.Var(n, _, _)  => List(p.Stmt.Var(n, None, isMutable = true))
                case p.Stmt.Cond(_, t, f) => hoistDecls(t) ++ hoistDecls(f)
                case _                    => Nil
              }
              def varsToMuts(stmts: List[p.Stmt]): List[p.Stmt] = stmts.flatMap {
                case p.Stmt.Var(n, Some(e), _) => List(p.Stmt.Mut(p.Term.Select(n, Nil, n.tpe), e))
                case p.Stmt.Var(_, None, _)    => Nil // declared in hoistedDecls
                case p.Stmt.Cond(c, t, f)      => List(p.Stmt.Cond(c, varsToMuts(t), varsToMuts(f)))
                case other                     => List(other)
              }
              val hoistedDecls = hoistDecls(condCtx.stmts).distinctBy {
                case p.Stmt.Var(n, _, _) => n.symbol
                case other               => other.toString
              }
              val condBody = varsToMuts(condCtx.stmts)
              (
                p.Expr.Alias(p.Term.Unit0Const),
                bodyCtx.replaceStmts(
                  c.stmts ++ hoistedDecls ++ condBody :+ p.Stmt.While(asTerm(condTerm), bodyCtx.stmts ++ condBody)
                )
              )
            }
          case (ta, ts, closure: q.Closure) if ts.nonEmpty =>
            closureDefOf(closure) match {
              case Some(dd) =>
                for {
                  (_, c)        <- (c1 !! term).mapTerm(closure)
                  (_ -> tpe, c) <- c.retype(closure.tpe)
                  (res, c)      <- invokeClosureDef(c, dd, tpe, ta, ts)
                } yield (res, c)
              case None => c1.fail(s"Unapplied closure ${q.safeShow(closure)}")
            }
          case (Nil, Nil, closure: q.Closure) =>
            (p.Expr.Alias(p.Term.Poison(p.Type.FnRef(c1.fnSym(closure.meth.symbol)))), c1 !! term).pure
          case (Nil, Nil, m: q.Match) => (c1 !! term).mapMatch(m, eventualTpe)
          case _ =>
            c1.fail(
              s"Unhandled: <${tpeArgs.map(_.repr)}>`$term`($termArgss), show=`${q.safeShow(term)}`\nSymbol:\n${term.symbol}"
            )
        }
      }
    }
  }

}
