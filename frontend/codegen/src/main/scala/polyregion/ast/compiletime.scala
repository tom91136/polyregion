package polyregion.ast

@SuppressWarnings(Array("bonsai:fixed-type-parameter"))
private object compiletime {

  import scala.annotation.tailrec
  import scala.quoted.*

  enum MirrorKind { case CaseClass, CaseSum, CaseProduct }
  private given ToExpr[MirrorKind] with {
    def apply(x: MirrorKind)(using Quotes): Expr[MirrorKind] =
      x match {
        case MirrorKind.CaseClass   => '{ MirrorKind.CaseClass }
        case MirrorKind.CaseSum     => '{ MirrorKind.CaseSum }
        case MirrorKind.CaseProduct => '{ MirrorKind.CaseProduct }
      }
  }

  inline def symbolNames[T] = ${ symbolNamesImpl[T] }
  private def symbolNamesImpl[T: Type](using quotes: Quotes): Expr[List[String]] = {
    import quotes.reflect.*
    val sym  = TypeRepr.of[T].dealias.simplified.typeSymbol
    val name = List.unfold(sym)(s => if (!s.isPackageDef) Some((s.name, s.owner)) else None)
    Expr(name.map(_.replace("$", "")).reverse)
  }

  inline def mirrorMeta[T] = ${ mirrorMetaImpl[T] }
  private def mirrorMetaImpl[T: Type](using quotes: Quotes): Expr[(List[String], MirrorKind)] = {
    import quotes.reflect.*
    val tpe   = TypeRepr.of[T].dealias.simplified
    val sym   = tpe.typeSymbol
    val flags = Set(Flags.Case, Flags.Enum, Flags.Sealed)

    // case class E             # !singleton  case !enum !sealed
    // enum A /* extends X */ { # !singleton !case  enum  sealed
    //   case B                 #  singleton !case  enum  sealed
    //   case C(s : D)          # !singleton  case  enum !sealed
    // }

    val symFlags = sym.flags
    val (parents, kind) =
      (tpe.isSingleton, symFlags.is(Flags.Case), symFlags.is(Flags.Enum), symFlags.is(Flags.Sealed)) match {
        case (false, true, false, false) => (tpe.baseClasses.tail, MirrorKind.CaseClass)
        case (false, false, true, true)  => (tpe.baseClasses, MirrorKind.CaseSum)
        case (false, false, false, true) => (tpe.baseClasses, MirrorKind.CaseSum)
        case (true, false, true, true)   => (tpe.baseClasses, MirrorKind.CaseProduct)
        case (false, true, true, false)  => (tpe.baseClasses.tail, MirrorKind.CaseProduct)
        case (s, c, e, se) =>
          report.errorAndAbort(
            s"Type ${tpe.show} not an enum, enum case, or case class (singleton=$s, case=$c, enum=$e, sealed=$se)"
          )
      }

    val names = parents.filter(s => flags.exists(s.flags.is(_))).reverse

    val nameList = names.map(_.name)
    val owners = names.headOption.fold(nameList) { s =>

      val prefix = List
        .unfold(s.owner)(s =>
          if (!s.isPackageDef && !s.owner.isPackageDef) Some((s.name.replace("$", ""), s.owner)) else None
        )
        .reverse
        .mkString

      nameList match {
        case x :: xs => s"$prefix$x" :: xs
        case xs      => xs
      }
    }

    Expr((owners, kind))
  }

  private type TermResolver[A, R] = Option[A] => R
  private type TypeResolver[R]    = () => R

  enum Value[+A] {
    case Const(value: String)
    case TermSelect(arg: (String, A), rest: List[(String, A)])
    case CtorAp(tpe: A, args: List[Value[A]])
    case Prepend(head: Value[A], tail: Value[A])
  }

  private inline def findPrimaryCtorParams[T: Type](using
      q: Quotes
  ): Option[(List[q.reflect.Term], List[q.reflect.Term])] = {
    import q.reflect.*
    val tpe = TypeRepr.of[T].dealias.simplified

    def matchCtor(t: Tree, parent: Option[TypeRepr]) = t match {
      case Apply(Select(New(tpeTree), "<init>"), args) //
          if parent.forall(tpeTree.tpe =:= _.widenTermRefByName) =>
        val primaryCtorParamListSize = tpeTree.tpe.typeSymbol.primaryConstructor.paramSymss.headOption.map(_.size)
        Some(primaryCtorParamListSize.fold(args -> Nil)(args.splitAt(_)))
      case Apply(Apply(Select(New(tpeTree), "<init>"), args0), args1)
          if parent.forall(tpeTree.tpe =:= _.widenTermRefByName) =>
        Some(args0 -> args1)
      case _ =>
        None
    }
    if (tpe.isSingleton) {
      val symbol = tpe.typeSymbol
      class CtorTraverser extends TreeAccumulator[Option[(List[Term], List[Term])]] {
        def foldTree(x: Option[(List[Term], List[Term])], tree: Tree)(owner: Symbol) =
          x.orElse(matchCtor(tree, Some(tpe)).orElse(foldOverTree(None, tree)(symbol)))
      }
      CtorTraverser().foldOverTree(None, tpe.termSymbol.tree)(Symbol.noSymbol)
    } else {
      tpe.typeSymbol.tree match {
        case ClassDef(_, _, ctors, _, _) => ctors.collectFirst(Function.unlift(matchCtor(_, None)))
        case _                           => report.errorAndAbort("Not a classdef")
      }
    }
  }

  inline def generateReprSource[T] = ${ generateReprSourceImpl[T] }
  private def generateReprSourceImpl[T: Type](using quotes: Quotes) = {
    import quotes.reflect.*
    val tpe = TypeRepr.of[T].dealias.simplified

    def normalise(s: String) = s.replaceAll("\\$", "_")
    def productName(r: TypeRepr): String =
      List
        .unfold(r.typeSymbol)(s =>
          if (s.isNoSymbol || s == tpe.typeSymbol) None
          else Some((s.name.replace("$", ""), s.owner))
        )
        .reverse
        .mkString

    def retype(t: TypeRepr, const: Boolean = false): String = {
      val r = t.dealias.simplified

      val mapped = r.asType match {
        case '[String] => "std::string"
        case '[Int]    => "int32_t"
        case '[Long]   => "int64_t"
        case _ =>
          val sumParent = r.baseClasses.tail.find { s =>
            val symFlags = s.flags
            symFlags.is(Flags.Enum) || symFlags.is(Flags.Sealed)
          }
          sumParent match {
            case Some(parent) =>
              s"${retype(r.baseType(parent)).stripSuffix("::Any")}::${r.typeSymbol.name}"
            case None if r.typeSymbol.flags.is(Flags.Case) => productName(r)
            case None =>
              val fqcnTail = List
                .unfold(r.typeSymbol)(s => if (s.isNoSymbol) None else Some((s, s.maybeOwner)))
                .takeWhile(x => x != tpe.typeSymbol)
                .reverse

              val (_, cppName) = fqcnTail
                .map(s => s.flags.is(Flags.Module) -> s.name.replace("$", ""))
                .foldLeft((true, "")) {
                  case ((true, acc), (m, x))  => m -> s"$acc$x"
                  case ((false, acc), (m, x)) => m -> s"$acc.$x"
                }

              val isBase    = r.widen == r
              val singleton = r.typeSymbol.caseFields.isEmpty

              if (isBase && singleton) s"$cppName::Any"
              else if (singleton) s"$cppName::${r.termSymbol.name}"
              else s"${fqcnTail.map(_.name.replace("$", "")).mkString("::")}"
          }

      }
      if (const) s"const $mapped&" else mapped
    }

    def isSum(t: TypeRepr): Boolean = t.dealias.typeSymbol.flags.is(Flags.Enum)

    object SumName {
      def unapply(tree: Tree): Option[(Term, TypeRepr, String => String)] = go(tree, identity)

      @tailrec
      private def go(tree: Tree, transform: String => String): Option[(Term, TypeRepr, String => String)] = tree match {
        case Inlined(_, Nil, x)                   => go(x, transform)
        case Typed(x, _)                          => go(x, transform)
        case Apply(Select(x, "toLowerCase"), Nil) => go(x, s => transform(s.toLowerCase))
        case Apply(fn, x :: Nil) if fn.symbol.name == "lowerFirst" =>
          go(x, s => transform(s"${s.head.toLower}${s.tail}"))
        case Apply(Select(x, "toString"), Nil) => Option(x.tpe).filter(isSum(_)).map((x, _, transform))
        case _                                 => None
      }
    }

    val names = List("_x", "_y", "_z")

    def remap(tree: Tree, scope: Map[String, String], depth: Int, fnDef: Boolean = false): String = tree match {

      case Block(Nil, term)            => remap(term, scope, depth + 1)
      case Block(stmts, Closure(_, _)) => s"${stmts.map(remap(_, scope, depth + 1)).mkString("\n")}"
      case Block(stmts, term) =>
        s"${stmts.map(remap(_, scope, depth + 1)).mkString("\n")}\n${remap(term, scope, depth + 1)}"
      case ValDef(name, declared, rhs) =>
        s"${retype(declared.tpe, const = fnDef)} ${normalise(
            name
          )}${rhs.fold("")(x => s" = ${remap(x, scope, depth + 1)}")}"
      case Literal(StringConstant(s)) => s"\"${s.replaceAll("\n", "\\\\n")}\"s"
      case Literal(IntConstant(i))    => s"$i"
      case TypedOrTest(x, _)          => remap(x, scope, depth + 1)
      case Typed(x, _)                => remap(x, scope, depth + 1)
      case If(cond, trueBr, falseBr) =>
        s"(${remap(cond, scope, depth + 1)} ? ${remap(trueBr, scope, depth + 1)} : ${remap(falseBr, scope, depth + 1)})"
      case f @ DefDef("$anonfun", _, _, Some(rhs)) =>
        val params = f.termParamss.flatMap(_.params).collect { case v: ValDef => v }
        val (args, lambdaScope) = params.zipWithIndex.foldLeft((List.empty[String], scope)) {
          case ((acc, sc), (ValDef(name, declared, _), i)) =>
            val newName = if (name.startsWith("_$")) s"_v${depth}_$i" else name
            (s"${retype(declared.tpe, const = true)} $newName" :: acc, sc + (name -> newName))
        }
        s"[&](${args.reverse.mkString(", ")}){ return ${remap(rhs, lambdaScope, depth + 1)}; }"
      case Match(term, cases) =>
        val nameAtDepth = names((names.size - 1) % depth)
        val expr        = remap(term, scope, depth + 1)

        def unhandled(x: CaseDef) = s"/* unhandled case ${x.show} */"
        val mapped = cases.map {
          case x @ CaseDef(TypedOrTest(Unapply(_, _, pats), tpeTree), None, rhs) =>
            val caseClass = tpeTree.symbol
            if (caseClass.flags.is(Flags.Case)) {
              val bindScopes = caseClass.caseFields
                .zip(pats)
                .collect { case (caseVal, Bind(name, _)) => name -> s"$nameAtDepth->${caseVal.name}" }
                .toMap
              s"if (auto $nameAtDepth = $expr.get<${retype(tpeTree.tpe)}>()) {\n  return ${remap(rhs, scope = bindScopes, depth + 1)};\n}"
            } else unhandled(x)
          case CaseDef(s: Select, None, rhs) =>
            s"if ($expr.is<${retype(s.tpe)}>()) { return ${remap(rhs, scope, depth + 1)}; }"
          case x => unhandled(x)
        }

        s"""|[&]{
            |${mapped.map(_.indent(2)).mkString}
            |  throw std::logic_error(fmt::format("Unhandled match case for $expr (of type ${retype(
             term.tpe.widenTermRefByName
           )}) at {}:{})", __FILE__, __LINE__));
            |}()""".stripMargin
      case Apply(Ident("repr"), x :: Nil)              => s"repr(${remap(x, scope, depth + 1)})"
      case Apply(Select(_, "canonicalName"), x :: Nil) => s"canonicalName(${remap(x, scope, depth + 1)})"
      case Apply(Ident("canonicalName"), x :: Nil)     => s"canonicalName(${remap(x, scope, depth + 1)})"
      case Apply(Select(x, "fqcn"), Nil)               => s"fqcn(${remap(x, scope, depth + 1)})"
      case Select(x, "fqcn")                           => s"fqcn(${remap(x, scope, depth + 1)})"
      case Apply(Select(x, "canonicalName"), Nil)      => s"canonicalName(${remap(x, scope, depth + 1)})"
      case Select(x, "canonicalName")                  => s"canonicalName(${remap(x, scope, depth + 1)})"
      case Apply(Select(xs, "mkString"), sep :: Nil) =>
        s"(${remap(xs, scope, depth + 1)} | mk_string(${remap(sep, scope, depth + 1)}))"
      case Select(xs, "mkString") => s"(${remap(xs, scope, depth + 1)} | mk_string(\"\"s))"
      case SumName(value, sum, transform) =>
        val expr    = remap(value, scope, depth + 1)
        val sumType = sum.widenTermRefByName
        val parent  = retype(sumType).stripSuffix("::Any")
        val cases = sum.typeSymbol.children.map { child =>
          val childName = child.name
          s"if ($expr.is<$parent::$childName>()) { return \"${transform(childName)}\"s; }"
        }
        s"""|[&]{
            |${cases.map(_.indent(2)).mkString}
            |  throw std::logic_error(fmt::format("Unhandled match case for $expr (of type ${retype(
             sumType
           )}) at {}:{})", __FILE__, __LINE__));
            |}()""".stripMargin
      case x =>
        def piped(xs: Expr[?], op: String, arg: Expr[?]) =
          s"${remap(xs.asTerm, scope, depth + 1)} | $op(${remap(arg.asTerm, scope, depth + 1)})"
        Expr.betaReduce(x.asExpr) match {
          case '{ ($x: Any).toString() } => s"std::to_string(${remap(x.asTerm, scope, depth + 1)})"
          case '{ ($x: Option[t]).fold[r]($v)($f) } =>
            val mapped = s"${remap(x.asTerm, scope, depth + 2)} ^ map(${remap(f.asTerm, scope, depth + 2)})"
            s"$mapped ^ get_or_else(${remap(v.asTerm, scope, depth + 1)})"
          case '{ ($x: Option[t]).getOrElse($v) } =>
            s"${remap(x.asTerm, scope, depth + 1)} ^ get_or_else(${remap(v.asTerm, scope, depth + 1)})"
          case '{ ($x: Option[t]).map($f) } =>
            s"${remap(x.asTerm, scope, depth + 1)} ^ map(${remap(f.asTerm, scope, depth + 1)})"
          case '{ ($x: List[t]).isEmpty } =>
            s"${remap(x.asTerm, scope, depth + 1)}.empty()"
          case '{ ($init: List[t]) :+ ($last) }        => piped(init, "append", last)
          case '{ ($x: Iterator[t]).map($f) }          => piped(x, "map", f)
          case '{ ($x: Set[t]).map($f) }               => piped(x, "map", f)
          case '{ ($x: List[t]).map($f) }              => piped(x, "map", f)
          case '{ ($x: List[t]).reduceLeftOption($f) } => s"(${piped(x, "reduce", f)})"
          case '{ ($x: List[t]).mkString($sep) }       => s"(${piped(x, "mk_string", sep)})"
          case '{ ($x: Set[t]).mkString($sep) }        => s"(${piped(x, "mk_string", sep)})"
          case '{ ($x: String).indent($n) } =>
            s"${remap(x.asTerm, scope, depth + 1)} ^ indent(${remap(n.asTerm, scope, depth + 1)})"
          case '{ wrapString($x: String) } =>
            s"${remap(x.asTerm, scope, depth + 1)}"
          case '{ StringContext.apply(${ Varargs(Exprs(elems)) }*).s(${ Varargs(args) }*) } =>
            if (elems.size == 1) s"\"${elems.head}\"s"
            else
              s"fmt::format(\"${elems.mkString("{}")}\", ${args.map(_.asTerm).map(remap(_, scope, depth + 1)).mkString(", ")})"
          case _ =>
            tree match { // ident/select happens last as it could point to methods
              case Ident(name)        => scope.getOrElse(name, normalise(name))
              case Select(term, name) => s"${remap(term, scope, depth + 1)}.${normalise(name)}"
              case _                  => s"/*failed $x*/"
            }
        }
    }

    val methods = tpe.classSymbol.toList.flatMap(_.declaredMethods.filterNot(_.flags.is(Flags.Private)))

    val (protos, impls) = methods
      .filterNot(_.isNoSymbol)
      .map(_.tree)
      .collect { case f @ DefDef(name, _, _, Some(rhs)) =>
        val args  = f.termParamss.flatMap(_.params.map(p => remap(p, Map.empty, 1, fnDef = true))).mkString(", ")
        val proto = s"${retype(f.returnTpt.tpe)} $name($args)"
        val impl =
          s"""
               |$proto {  
               |${("return " + remap(rhs, Map.empty, 1) + ";").indent(2)}} 
               |""".stripMargin
        s"[[nodiscard]] $proto;" -> impl
      }
      .unzip

    Expr((protos.mkString("\n"), impls.mkString("\n")))
  }

  inline def primaryCtorApplyTerms[
      T,
      Val,
      TermRes[x] <: TermResolver[x, Val],
      Tpe,
      TypeRes[_] <: TypeResolver[Tpe]
  ] = ${ primaryCtorApplyTermsImpl[T, Val, TermRes, Tpe, TypeRes] }
  private def primaryCtorApplyTermsImpl[
      T: Type,
      Val: Type,
      TermRes[x] <: TermResolver[x, Val]: Type,
      Tpe: Type,
      TypeRes[_] <: TypeResolver[Tpe]: Type
  ](using quotes: Quotes): Expr[List[Val]] = {
    import quotes.reflect.*

    def summonTermRes[A: Type](f: Expr[TermRes[A]] => Expr[Val]): Expr[Val] = Expr.summon[TermRes[A]] match {
      case Some(imp) => f(imp)
      case _         => report.errorAndAbort(s"No implicit found for ${TypeRepr.of[TermRes[A]].show}")
    }
    @SuppressWarnings(Array("bonsai:as-instance-of"))
    def summonTypeRes(r: TypeRepr): Expr[TypeRes[Any]] = {
      val shape = TypeRepr.of[TypeRes].appliedTo(r)
      Implicits.search(shape) match {
        case s: ImplicitSearchSuccess => '{ ${ s.tree.asExpr }.asInstanceOf[TypeRes[Any]] }
        case _                        => report.errorAndAbort(s"No implicit found for ${shape.show}")
      }
    }

    def selectValue(name: String, tpe: TypeRepr, rest: List[(String, TypeRepr)]): Expr[Value[Tpe]] = {
      def resolveOne(name: String, tpe: TypeRepr) = '{
        (${ Expr(name) }, ${ summonTypeRes(tpe.widenTermRefByName.dealias) }())
      }
      '{ Value.TermSelect[Tpe](${ resolveOne(name, tpe) }, ${ Expr.ofList(rest.map(resolveOne(_, _))) }) }
    }

    val tpe    = TypeRepr.of[T].dealias.simplified
    val symbol = tpe.typeSymbol

    def liftTermToValue(term: Term): Expr[Value[Tpe]] = term match {
      case Typed(x, _) => liftTermToValue(x)
      case TypeApply(Select(Ident("List"), "empty"), tpt :: Nil) =>
        '{
          lazy val _x = Value.CtorAp[Tpe](
            ${ summonTypeRes(TypeRepr.of[List].appliedTo(tpt.tpe).widenTermRefByName.dealias) }(),
            ${ Expr.ofList(List.empty[Expr[Value[Tpe]]]) }
          )
          _x
        }
      case TypeApply(x, _) => liftTermToValue(x)
      case Apply(Select(tail, "::"), head :: Nil) =>
        '{ Value.Prepend[Tpe](${ liftTermToValue(head) }, ${ liftTermToValue(tail) }) }
      case Apply(TypeApply(Select(tail, "::"), _), head :: Nil) =>
        '{ Value.Prepend[Tpe](${ liftTermToValue(head) }, ${ liftTermToValue(tail) }) }
      case Apply(TypeApply(Select(Ident("List"), "apply"), _), x :: Nil)                       => liftTermToValue(x)
      case Apply(Select(Apply(Ident("List"), List()), "apply"), x :: Nil)                      => liftTermToValue(x)
      case Apply(Select(Ident("ScalaRunTime"), "wrapRefArray" | "genericWrapArray"), x :: Nil) => liftTermToValue(x)
      case Apply(x, Nil)                                                                       => liftTermToValue(x)
      case Repeated(terms, tpt) =>
        '{
          lazy val _x = Value.CtorAp[Tpe](
            ${ summonTypeRes(TypeRepr.of[List].appliedTo(tpt.tpe).widenTermRefByName.dealias) }(),
            ${ Expr.ofList(terms.map(liftTermToValue(_))) }
          )
          _x
        }
      case ap @ Apply(_, args) =>
        '{
          Value.CtorAp[Tpe](
            ${ summonTypeRes(ap.tpe.widenTermRefByName.dealias) }(),
            ${ Expr.ofList(args.map(liftTermToValue(_))) }
          )
        }
      case i @ Ident(x) =>
        val sym = i.symbol
        if (sym.owner == symbol) selectValue(x, i.tpe, Nil)
        else {
          sym.tree match {
            case ValDef(_, _, Some(body)) if !sym.flags.is(Flags.Case) => liftTermToValue(body)
            case DefDef(_, Nil :: Nil, _, Some(body))                  => liftTermToValue(body)
            case _ =>
              '{ Value.CtorAp[Tpe](${ summonTypeRes(i.tpe.dealias) }(), Nil) }
          }
        }
      case Select(qualifier, "asInstanceOf") => liftTermToValue(qualifier)
      case s @ Select(qualifier, name) =>
        val qualifierSym = qualifier.symbol
        if (qualifierSym.owner == symbol) { // we're selecting from one of the ctor args
          selectValue(qualifierSym.name, qualifier.tpe, (name, s.tpe) :: Nil)
        } else { // some other constant
          val sym = s.symbol
          sym.tree match {
            case ValDef(_, _, Some(x)) if !sym.flags.is(Flags.Case) => liftTermToValue(x)
            case DefDef(_, Nil :: Nil | Nil, _, Some(x))            => liftTermToValue(x)
            case _ =>
              '{ Value.CtorAp[Tpe](${ summonTypeRes(s.tpe.dealias) }(), Nil) }
          }
        }
      case _ =>
        pprint.pprintln(term)
        report.errorAndAbort(s"Can't handle expr: $term\n${term.show}")
    }

    findPrimaryCtorParams[T].fold(Expr(Nil)) { case (primaryCtor, _) =>
      Expr.ofList(
        primaryCtor.map(arg => summonTermRes[Value[Tpe]](tc => '{ ${ tc }(Some(${ liftTermToValue(arg) })) }))
      )
    }
  }

  inline def sumTypeCtorParams[T, U, TypeRes[_] <: TypeResolver[U]] =
    ${ sumTypeCtorParamsImpl[T, U, TypeRes] }

  @SuppressWarnings(Array("bonsai:as-instance-of"))
  private def sumTypeCtorParamsImpl[T: Type, U: Type, TypeRes[_] <: TypeResolver[U]: Type](using
      quotes: Quotes
  ): Expr[List[(String, U)]] = {
    import quotes.reflect.*
    val symbol = TypeRepr.of[T].dealias.simplified.typeSymbol
    if (symbol.caseFields.nonEmpty)
      report.errorAndAbort(s"Sum type required, got product type (${symbol.name}) instead")
    else
      symbol.tree match {
        case ClassDef(_, ctor: DefDef, _, _, _) =>
          ctor match {
            case DefDef("<init>", head :: _, _, _) =>
              Expr.ofList(head.params.collect { case ValDef(name, tpeTree, _) =>
                val shape = TypeRepr.of[TypeRes].appliedTo(tpeTree.tpe)
                val instance = Implicits.search(shape) match {
                  case s: ImplicitSearchSuccess => s.tree
                  case _                        => report.errorAndAbort(s"Cannot find an instance of ${shape.show}")
                }
                '{ (${ Expr(name) }, ${ instance.asExpr }.asInstanceOf[TypeRes[Any]]()) }
              })

          }
        case bad => report.errorAndAbort(s"Not a ClassDef symbol for ${symbol.name}: ${bad.show}")
      }

  }

}
