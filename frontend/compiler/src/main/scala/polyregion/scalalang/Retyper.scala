package polyregion.scalalang

import cats.syntax.all.*
import polyregion.ast.{PolyAST as p, *}

import scala.annotation.tailrec
import scala.util.Try

object Retyper {

  def isModuleClass(using q: Quoted)(s: q.Symbol): Boolean = !s.isPackageDef && s.flags.is(q.Flags.Module)

  def ownersList(using q: Quoted)(sym: q.Symbol): LazyList[q.Symbol] =
    LazyList.unfold(sym.maybeOwner)(s => if (s.isNoSymbol) None else Some(s, s.maybeOwner))

  def owningClassSymbol(using q: Quoted)(sym: q.Symbol): Option[q.Symbol] = ownersList(sym).find(_.isClassDef)

  // sibling anonymous classes share one fullName, so a source offset keeps their structs apart
  def structName0(using q: Quoted)(clsSym: q.Symbol): p.Sym =
    if (clsSym.isAnonymousClass) {
      val at = Try(clsSym.pos.map(_.start).filter(_ > 0)).toOption.flatten.getOrElse(System.identityHashCode(clsSym))
      p.Sym(s"${clsSym.fullName}_${at.toHexString}")
    } else p.Sym(clsSym.fullName)

  // a struct holding its own root by value would be infinitely large, so such a field holds a pointer
  def isRecursiveField(using q: Quoted)(clsSym: q.Symbol, fieldTpe: q.TypeRepr): Boolean =
    Try(fieldTpe.dealias.typeSymbol).toOption.exists { fieldSym =>
      fieldSym != q.defn.ObjectClass && fieldSym != q.defn.AnyClass &&
      (fieldSym == clsSym || Try(clsSym.typeRef.baseClasses.contains(fieldSym)).getOrElse(false)) &&
      Dispatch.compilationUnit.contains(fieldSym)
    }

  // a local class keeps the locals it reads as fields, as Scala compiles it
  def capturedLocals(using q: Quoted)(clsSym: q.Symbol): List[q.Symbol] =
    if (clsSym.maybeOwner.isClassDef || clsSym.maybeOwner.isPackageDef) Nil
    else q.classTree(clsSym).toList.flatMap(RefOutliner.freeVals(_)).sortBy(_.name)

  def capturedField(using q: Quoted)(local: q.Symbol): String = s"#${local.name}"

  def capturedFieldType(using q: Quoted)(clsSym: q.Symbol, local: q.Symbol): Result[p.Type] =
    typer0(local.termRef).map { case (_ -> t, _) =>
      if (isRecursiveField(clsSym, local.termRef.widen)) p.Type.Ptr(t, p.Type.Space.Private) else t
    }

  // a parameterless enum case is a value of an anonymous class shared with its siblings, so the case stands for a class
  def isEnumCase(using q: Quoted)(sym: q.Symbol): Boolean =
    sym.isTerm && !sym.isDefDef && sym.flags.is(q.Flags.Enum) && sym.flags.is(q.Flags.Case) &&
      !sym.flags.is(q.Flags.Module)

  def referent(tpe: p.Type): Option[p.Sym] = tpe match {
    case p.Type.Struct(name, _)                => Some(name)
    case p.Type.Ptr(p.Type.Struct(name, _), _) => Some(name)
    case _                                     => None
  }

  private val CallableSuffix = "#fn"

  def isCallableVar(tpe: p.Type): Boolean = tpe match {
    case p.Type.Var(name, _) => name.endsWith(CallableSuffix)
    case _                   => false
  }

  private def lambdaBody(using q: Quoted)(ctor: q.TypeRepr): Option[q.TypeRepr] = ctor.dealias.simplified match {
    case q.TypeLambda(_, _, body) => Some(body)
    case _                        => None
  }

  @tailrec private def isFunctionRepr(using q: Quoted)(repr: q.TypeRepr): Boolean =
    repr.dealias.widenTermRefByName.simplified match {
      case q.AnnotatedType(underlying, _)                       => isFunctionRepr(underlying)
      case q.AppliedType(ctor, _) if lambdaBody(ctor).isDefined => isFunctionRepr(lambdaBody(ctor).get)
      case tpe                                                  => tpe.isFunctionType
    }

  def isByNameParam(using q: Quoted)(sym: q.Symbol): Boolean =
    sym.isValDef && sym.flags.is(q.Flags.Param) && Try(sym.tree).toOption.exists {
      case vd: q.ValDef =>
        vd.tpt.tpe match {
          case q.ByNameType(_) => true
          case _               => false
        }
      case _ => false
    }

  def callableVar(using q: Quoted)(sym: q.Symbol): Option[p.Type.Var] =
    Option.when(
      sym.isValDef && sym.flags.is(q.Flags.Param) &&
        (isByNameParam(sym) || Try(isFunctionRepr(sym.termRef)).getOrElse(false))
    )(p.Type.Var(s"${sym.name}$CallableSuffix"))

  private def deriveParents(using q: Quoted)(clsSym: q.Symbol): List[p.Type.Struct] = {
    val declared = clsTypeCtorNames(clsSym).toSet
    val roots = Set(
      q.defn.AnyClass,
      q.defn.MatchableClass,
      q.defn.AnyValClass,
      q.defn.AnyRefClass,
      q.defn.ObjectClass,
      q.Symbol.requiredClass("java.io.Serializable"),
      q.Symbol.requiredClass("scala.reflect.ClassManifestDeprecatedApis"),
      q.Symbol.requiredClass("scala.reflect.OptManifest"),
      q.Symbol.requiredClass("scala.Equals")
    )
    clsSym.typeRef.baseClasses
      .drop(1)
      .filterNot(roots.contains(_))
      .map { parentSym =>
        // the arguments as seen from the class, since typeMembers finds no parameters on some stdlib classes
        val args = q.This(clsSym).tpe.baseType(parentSym).typeArgs.map { arg =>
          val sym = arg.typeSymbol
          if (sym.isTypeParam && declared(sym.name)) p.Type.Var(sym.name) else p.Type.Nothing
        }
        p.Type.Struct(structName0(parentSym), args)
      }
  }

  def structDef0(using q: Quoted)(clsSym: q.Symbol): Result[p.StructDef] =
    // abstract and package symbols have no usable tree, so they become opaque empty structs
    if (clsSym.isPackageDef) p.StructDef(structName0(clsSym), Nil, Nil, Nil).success
    else if (clsSym.flags.is(q.Flags.Abstract)) {
      // a user root keeps its type parameters, since a dispatch holds it at its type arguments
      val tpeVars: List[p.Type.Var] =
        if (Dispatch.isLibrary(clsSym)) Nil else clsTypeCtorNames(clsSym).map(p.Type.Var(_))
      p.StructDef(structName0(clsSym), tpeVars, Nil, Nil).success
    } else if (isEnumCase(clsSym)) {
      val enumCls                      = clsSym.termRef.widen.typeSymbol
      val parents: List[p.Type.Struct] = p.Type.Struct(structName0(enumCls), Nil) :: deriveParents(enumCls)
      p.StructDef(structName0(clsSym), Nil, Nil, parents).success
    } else {
      // XXX `tree` on a field symbol can throw a match error on a DefDef, so the class tree supplies the definitions
      val definitions = q
        .collectTree(clsSym.tree) {
          case f: q.Definition => (f.symbol, f) :: Nil
          case _               => Nil
        }
        .toMap

      if (clsSym.declaredFields.exists(_.flags.is(q.Flags.Mutable))) q.markWritable(structName0(clsSym))

      // XXX the start and end of some trees from fieldMembers throw an assertion error
      clsSym.fieldMembers.view
        .filterNot(_.flags.is(q.Flags.Module)) // TODO objects
        .filter(_.maybeOwner == clsSym)        // TODO inherited members
        .filterNot(_.flags.is(q.Flags.Lazy))
        .toList
        .sortBy(
          _.pos.map(p => Try((p.startLine, p.startColumn)).getOrElse((0, 0)))
        )
        .traverseFilter { field =>
          for {
            fieldTree <- definitions.get(field).failIfEmpty(s"Unexpected field $field from `Symbol.fieldMembers`")
            sm <- fieldTree match { // TODO nested structs
              case _: q.DefDef => ???
              case d: q.ValDef =>
                val tpe = d.tpt.tpe
                // objects are singletons, which the Remapper lifts
                if (isModuleClass(tpe.typeSymbol)) None.success
                else
                  typer0(tpe).map { case (_ -> t, _) =>
                    val held = if (isRecursiveField(clsSym, tpe)) p.Type.Ptr(t, p.Type.Space.Global) else t
                    Some(p.Named(field.name, held))
                  }
              case _ => ???
            }
          } yield sm

        }
        .flatMap(fields =>
          capturedLocals(clsSym)
            .traverse(local => capturedFieldType(clsSym, local).map(p.Named(capturedField(local), _)))
            .map(fields ++ _)
        )
        .map(p.StructDef(structName0(clsSym), clsTypeCtorNames(clsSym).map(p.Type.Var(_)), _, deriveParents(clsSym)))
    }

  // Ctor rules
  //  isTypeParam  &&  isAbstractType => class C[A]
  // !isTypeParam  &&  isAbstractType => class C{ type A }
  // !isTypeParam  && !isAbstractType => class C{ type A = Concrete }
  def clsTypeCtorNames(using q: Quoted)(clsSym: q.Symbol): List[String] = {
    // typeMembers throws "Unknown type member found" on some stdlib classes; treat as no members
    val own = Try(clsSym.typeMembers).toEither.toOption.toList.flatten
      .filter(t => t.isAbstractType && t.isTypeParam)
      .map(_.tree)
      .map {
        case q.TypeDef(name, _) => name
        case _                  => ???
      }
    val enclosing = enclosingTypeParams(clsSym)
    (own.intersect(enclosing) ++ enclosing.diff(enclosing.distinct)) match {
      case Nil => own ++ enclosing
      case shadowed =>
        throw IllegalArgumentException(
          s"${clsSym.fullName} sees type parameter(s) ${shadowed.distinct.mkString(", ")} declared more than once " +
            "by the class and the methods around it, rename them so each one is distinct"
        )
    }
  }

  // a local class sees the type parameters of the methods around it, so its struct takes them as well
  def enclosingTypeParams(using q: Quoted)(clsSym: q.Symbol): List[String] =
    if (clsSym.isPackageDef) Nil
    else
      ownersList(clsSym)
        .takeWhile(o => !o.isClassDef && !o.isPackageDef)
        .filter(_.isDefDef)
        .flatMap(m => Try(m.paramSymss).getOrElse(Nil).flatten.filter(_.isType).map(_.name))
        .toList

  @tailrec
  private def resolveClsFromSymbol(using
      q: Quoted
  )(clsSym: q.Symbol): Result[(p.Sym, List[String], q.Symbol, q.ClassKind)] =
    if (clsSym.isClassDef) {
      (
        structName0(clsSym),
        clsTypeCtorNames(clsSym),
        clsSym,
        if (clsSym.flags.is(q.Flags.Module)) q.ClassKind.Object else q.ClassKind.Class
      ).success
    } else if (clsSym.isLocalDummy) {
      // the owner of `a` in `class X { { def a = ??? } }` is a local dummy owned by X
      resolveClsFromSymbol(clsSym.owner)
    } else {
      s"`$clsSym` is not a class def, the symbol is owned by `${clsSym.maybeOwner}`".fail
    }

  @tailrec private final def resolveClsFromTpeRepr(using
      q: Quoted
  )(r: q.TypeRepr): Result[(p.Sym, List[String], q.Symbol, q.ClassKind)] =
    r.dealias.simplified match {
      case q.ThisType(tpe)          => resolveClsFromTpeRepr(tpe)
      case q.SuperType(_, superTpe) => resolveClsFromTpeRepr(superTpe)
      case tpe: q.NamedType =>
        tpe.classSymbol match {
          case None                              => s"Named type is not a class: $tpe".fail
          case Some(sym) if sym.name == "<root>" => resolveClsFromTpeRepr(tpe.qualifier)
          case Some(sym)                         => resolveClsFromSymbol(sym)
        }
      case q.AppliedType(x, _) => resolveClsFromTpeRepr(x)
      case invalid             => s"Not a class TypeRepr: $invalid (repr=${Try(invalid.show)})".fail
    }

  private def liftClsToTpe(using
      q: Quoted
  )(sym: p.Sym, tpeVars: List[String], clsSym: q.Symbol, kind: q.ClassKind): p.Type =
    (sym, kind) match {
      case (p.Sym(Symbols.Scala :+ "Unit"), q.ClassKind.Class)    => p.Type.Unit0
      case (p.Sym(Symbols.Scala :+ "Boolean"), q.ClassKind.Class) => p.Type.Bool1
      case (p.Sym(Symbols.Scala :+ "Byte"), q.ClassKind.Class)    => p.Type.IntS8
      case (p.Sym(Symbols.Scala :+ "Short"), q.ClassKind.Class)   => p.Type.IntS16
      case (p.Sym(Symbols.Scala :+ "Int"), q.ClassKind.Class)     => p.Type.IntS32
      case (p.Sym(Symbols.Scala :+ "Long"), q.ClassKind.Class)    => p.Type.IntS64
      case (p.Sym(Symbols.Scala :+ "Float"), q.ClassKind.Class)   => p.Type.Float32
      case (p.Sym(Symbols.Scala :+ "Double"), q.ClassKind.Class)  => p.Type.Float64
      case (p.Sym(Symbols.Scala :+ "Char"), q.ClassKind.Class)    => p.Type.IntU16
      // TODO type ctor args for now, need to work out type member refinements
      case (cls, q.ClassKind.Class | q.ClassKind.Object) =>
        p.Type.Struct(cls, tpeVars.map(p.Type.Var(_)))
    }

  def clsSymTyper0(using q: Quoted)(clsSym: q.Symbol): Result[p.Type] =
    resolveClsFromSymbol(clsSym).map(liftClsToTpe(_, _, _, _))

  def typer0N(using q: Quoted)(repr: List[q.TypeRepr]): Result[(List[q.Retyped], q.ClsWitnesses)] =
    repr.foldMapM(typer0(_).map((t, c) => (t :: Nil, c)))

  def typer0(using q: Quoted)(repr: q.TypeRepr): Result[(q.Retyped, q.ClsWitnesses)] =
    (repr.dealias.widenTermRefByName.dealias.simplified match {
      case tpe if tpe.typeSymbol == q.defn.NullClass =>
        (None -> p.Type.Ptr(p.Type.Nothing, p.Type.Space.Global), Map.empty).success
      case tpe if tpe.typeSymbol == q.defn.NothingClass =>
        (None -> p.Type.Nothing, Map.empty).success
      case ref @ q.TypeRef(_, name) if ref.typeSymbol.isAbstractType => (None -> p.Type.Var(name), Map.empty).success
      case q.ParamRef(q.PolyType(args, _, _), argIdx)   => (None -> p.Type.Var(args(argIdx)), Map.empty).success
      case q.ParamRef(q.TypeLambda(args, _, _), argIdx) => (None -> p.Type.Var(args(argIdx)), Map.empty).success
      case q.TypeLambda(_, _, body)                     => typer0(body)
      case q.TypeBounds(_, _)                           => (None -> p.Type.Nothing, Map.empty).success
      case q.ByNameType(underlying) =>
        typer0(underlying).map { case ((_, t), wit) => (None -> p.Type.Exec(Nil, Nil, t), wit) }
      case q.PolyType(vars, _, method @ q.MethodType(_, _, _)) =>
        typer0(method).flatMap {
          case (term -> (p.Type.Exec(Nil, args, rtn)), wit) =>
            (term -> p.Type.Exec(vars.map(p.Type.Var(_)), args, rtn), wit).success
          case (_ -> _, _) => ???
        }
      case q.PolyType(vars, _, tpe) =>
        typer0(tpe).flatMap { case (term -> rtn, wit) =>
          (term -> p.Type.Exec(vars.map(p.Type.Var(_)), Nil, rtn), wit).success
        }

      case q.MethodType(_, argTpes, rtn) =>
        for {
          // XXX the owner is reachable only from `repr`: a widened method type has no denotation
          (_ -> rtnTpe, wit0) <- typer0(rtn)
          (argTpes, wit1)     <- typer0N(argTpes)
          (receiverCtorTpes, wit2) <- repr match {
            case tr @ q.TermRef(_: q.NoPrefix, _) =>
              for {
                classSymbol <- owningClassSymbol(tr.termSymbol).failIfEmpty(s"No class for type ref $tr")
                tpe         <- clsSymTyper0(classSymbol)
              } yield (tpe :: Nil) -> Map.empty
            case q.TermRef(receiverTpe, _) =>
              typer0(receiverTpe).map {
                case (_ -> p.Type.Struct(_, args), wit) => args         -> wit
                case (_ -> p.Type.Ptr(arg, _), wit)     => (arg :: Nil) -> wit
                case (_ -> _, wit)                      => Nil          -> wit
              }
            case _ => (Nil, Map.empty).success
          }

          receiverCtorTpeVars = receiverCtorTpes.collect { case variable: p.Type.Var => variable }

        } yield (None -> p.Type.Exec(receiverCtorTpeVars, argTpes.map(_._2), rtnTpe), wit0 |+| wit1 |+| wit2)
      case andOr: q.AndOrType =>
        for {
          (leftTerm -> leftTpe, leftWit)    <- typer0(andOr.left)
          (rightTerm -> rightTpe, rightWit) <- typer0(andOr.right)
          term = leftTerm.orElse(rightTerm)
          r <-
            if (leftTpe == rightTpe) (term -> leftTpe, leftWit |+| rightWit).success
            else {
              val sym = andOr match {
                case _: q.OrType  => p.Sym("#Union")
                case _: q.AndType => p.Sym("#Intersection")
              }
              (term -> p.Type.Struct(sym, leftTpe :: rightTpe :: Nil), leftWit |+| rightWit).success
            }
        } yield r
      case q.AnnotatedType(underlying, _) => typer0(underlying)
      case q.AppliedType(ctor, args) if lambdaBody(ctor).isDefined =>
        val body = lambdaBody(ctor).get
        @tailrec def unannotated(t: q.TypeRepr): q.TypeRepr = t match {
          case q.AnnotatedType(underlying, _) => unannotated(underlying)
          case other                          => other
        }
        unannotated(body) match {
          case q.AppliedType(tpeCtor, xs) =>
            val actuals = args.toVector
            typer0(tpeCtor.appliedTo(xs.map {
              case q.ParamRef(_, i) => actuals(i)
              case x                => x
            }))
          case other => s"Unsupported type lambda application ${Try(other.show).getOrElse(other.toString)}".fail
        }
      case q.AppliedType(tpeCtor, elem :: Nil) if tpeCtor.typeSymbol == q.defn.RepeatedParamClass =>
        typer0(q.Symbol.requiredClass("scala.collection.immutable.Seq").typeRef.appliedTo(elem))
      case tpe @ q.AppliedType(tpeCtor, args) =>
        for {

          (name, tpeVars, symbol, kind) <- resolveClsFromTpeRepr(tpeCtor)
          (tpeCtorArgs, wit)            <- typer0N(args)

          retyped <- (name, kind, tpeCtorArgs) match {
            case (Symbols.ArrayMirror, q.ClassKind.Class, (_, comp: p.Type) :: Nil) =>
              (None -> p.Type.Ptr(comp, p.Type.Space.Global), wit).success
            case (Symbols.Array, q.ClassKind.Class, (_, comp: p.Type) :: Nil) =>
              (None -> p.Type.Ptr(comp, p.Type.Space.Global), wit).success
            case (_, _, ys) if tpe.isFunctionType =>
              ys.map(_._2) match {
                case Nil => ???
                case xs :+ rtn =>
                  (None -> p.Type.Exec(Nil, xs, rtn), wit).success
                case _ => ???
              }
            case (clsName, _, clsCtorArgs) =>
              symbol.tree match {
                case _: q.ClassDef =>
                  val appliedTpe: p.Type.Struct =
                    p.Type.Struct(clsName, clsCtorArgs.map(_._2) ::: tpeVars.drop(clsCtorArgs.size).map(p.Type.Var(_)))
                  (None -> appliedTpe, wit |+| Map(symbol -> Set(appliedTpe))).success
                case _ => s"$symbol is not a ClassDef".fail
              }
          }
        } yield retyped
      case q.ConstantType(x) =>
        x match {
          case q.BooleanConstant(v) => (Some(p.Expr.Alias(p.Term.Bool1Const(v))) -> p.Type.Bool1, Map.empty).success
          case q.ByteConstant(v)    => (Some(p.Expr.Alias(p.Term.IntS8Const(v))) -> p.Type.IntS8, Map.empty).success
          case q.ShortConstant(v)   => (Some(p.Expr.Alias(p.Term.IntS16Const(v))) -> p.Type.IntS16, Map.empty).success
          case q.IntConstant(v)     => (Some(p.Expr.Alias(p.Term.IntS32Const(v))) -> p.Type.IntS32, Map.empty).success
          case q.LongConstant(v)    => (Some(p.Expr.Alias(p.Term.IntS64Const(v))) -> p.Type.IntS64, Map.empty).success
          case q.FloatConstant(v)   => (Some(p.Expr.Alias(p.Term.Float32Const(v))) -> p.Type.Float32, Map.empty).success
          case q.DoubleConstant(v)  => (Some(p.Expr.Alias(p.Term.Float64Const(v))) -> p.Type.Float64, Map.empty).success
          case q.CharConstant(v)    => (Some(p.Expr.Alias(p.Term.IntU16Const(v))) -> p.Type.IntU16, Map.empty).success
          case q.StringConstant(_)  => typer0(q.defn.StringClass.typeRef)
          case q.UnitConstant       => (Some(p.Expr.Alias(p.Term.Unit0Const)) -> p.Type.Unit0, Map.empty).success
          case q.NullConstant =>
            (
              Some(p.Expr.Alias(p.Term.NullPtrConst(p.Type.Nothing, p.Type.Space.Global, p.Region.Opaque))) ->
                p.Type.Ptr(p.Type.Nothing, p.Type.Space.Global),
              Map.empty
            ).success
          case q.ClassOfConstant(cls) =>
            val reifiedTpe = q.TypeRepr.typeConstructorOf(classOf[Class[?]]).appliedTo(cls)
            typer0(reifiedTpe).map { case (_ -> tpe, wit) =>
              (Some(p.Expr.Alias(p.Term.Poison(tpe))) -> tpe, wit)
            }
        }
      case q.ParamRef(m: q.MethodType, i) => m match { case q.MethodType(_, argTpes, _) => typer0(argTpes(i)) }
      case q.ParamRef(r, i) =>
        s"Unsupported type parameter reference $i in ${Try(r.show).getOrElse(r.toString)}".fail
      case expr =>
        resolveClsFromTpeRepr(expr).flatMap { (sym, tpeVars, symbol, kind) =>
          liftClsToTpe(sym, tpeVars, symbol, kind) match {
            case s @ p.Type.Struct(_, _) if !symbol.isPackageDef =>
              symbol.tree match {
                case _: q.ClassDef => (None -> s, Map(symbol -> Set(s))).success
                case _             => s"$symbol is not a ClassDef".fail
              }
            case s @ p.Type.Struct(_, _) =>
              (None -> s, Map(symbol -> Set(s))).success
            case tpe => (None -> tpe, Map.empty).success
          }

        }

    }).recoverWith { case e =>
      CompilerException(s"Retyper failed while typing `${Try(repr.show)}`", e).asLeft
    }

}
