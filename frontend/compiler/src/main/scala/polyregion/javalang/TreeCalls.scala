package polyregion.javalang

import cats.data.WriterT
import cats.syntax.all.*
import com.sun.source.tree.*
import com.sun.source.util.TreeScanner
import com.sun.tools.javac.code.Symbol as JSymbol
import polyregion.ast.{PolyAST as p, *}
import polyregion.bytecode.{BytecodeRemapper, MethodRef, ReflectedArrays, StubAnnotations}
import polyregion.intrinsic.IntrinsicTable

import javax.lang.model.`type`.{TypeKind, TypeMirror}
import javax.lang.model.element.{ElementKind, Modifier}
import scala.annotation.tailrec
import scala.collection.immutable.{ListSet, VectorMap}
import scala.jdk.CollectionConverters.*

@SuppressWarnings(Array("bonsai:acyclic"))
private object TreeCalls {

  import TreeClosures.*
  import TreeDispatch.*
  import TreeExpressions.*
  import TreeScope.*
  import TreeStatements.*
  import TreeSymbols.*
  import TreeTerms.*

  case class Dispatch(sym: JSymbol.MethodSymbol, recv: p.Term, args: List[p.Term], rtn: p.Type)

  case class ImplCall(
      impl: JSymbol.MethodSymbol,
      recv: Option[p.Term],
      values: List[Either[p.Term, Closure]],
      rtn: p.Type
  )

  private val BoxTypes = Set(
    "java.lang.Integer",
    "java.lang.Long",
    "java.lang.Short",
    "java.lang.Byte",
    "java.lang.Character",
    "java.lang.Boolean",
    "java.lang.Float",
    "java.lang.Double"
  )

  private val UnboxMethods = Set(
    "intValue",
    "longValue",
    "shortValue",
    "byteValue",
    "charValue",
    "booleanValue",
    "floatValue",
    "doubleValue"
  )

  private def boxIdentity(
      scope: Scope,
      mi: MethodInvocationTree
  ): Lower[Option[p.Expr]] =
    mi.getMethodSelect match {
      case fa: MemberSelectTree =>
        val sym   = symOf(fa)
        val name  = sym.fold("")(_.name.toString)
        val owner = sym.map(ownerName(_))
        if (name == "valueOf" && owner.exists(BoxTypes.contains(_)) && mi.getArguments.size == 1)
          mapExpr(scope, mi.getArguments.get(0)).map(Some(_))
        else if (UnboxMethods.contains(name) && owner.exists(BoxTypes.contains(_)))
          mapExpr(scope, fa.getExpression).map(Some(_))
        else Lower.pure(None)
      case _ => Lower.pure(None)
    }

  private val EnumOwner = "java.lang.Enum"

  def descriptorOf(inputs: Inputs, sym: JSymbol.MethodSymbol): String = {
    def one(t: TypeMirror): String = JavaTyper.descriptorOf(inputs.types, inputs.elements, t)
    s"(${sym.getParameters.asScala.map(v => one(v.asType)).mkString})${one(sym.getReturnType)}"
  }

  private def intrinsicOf(inputs: Inputs, sym: JSymbol.MethodSymbol, args: List[p.Term]): Lower[Option[p.Expr]] =
    Option.when(sym.isStatic)(IntrinsicTable.resolve(calleeOf(inputs, sym).key, args)).flatten match {
      case Some(IntrinsicTable.Resolved.Inline(expr)) => Lower.pure(Some(expr))
      case Some(IntrinsicTable.Resolved.Call(fn, invoke)) =>
        found(Findings(nativeFns = ListSet(fn))).map(_ => Some(invoke))
      case None => Lower.pure(None)
    }

  private def calleeOf(inputs: Inputs, sym: JSymbol.MethodSymbol): MethodRef =
    MethodRef(binaryOwnerName(sym), sym.name.toString, descriptorOf(inputs, sym))

  private def isBytecodeCallee(inputs: Inputs, sym: JSymbol.MethodSymbol): Boolean =
    sym.isStatic && !sym.getModifiers.contains(Modifier.ABSTRACT) && inputs.treeOf(sym).isEmpty

  private def bytecodeCall(
      inputs: Inputs,
      sym: JSymbol.MethodSymbol,
      args: List[p.Term],
      rtn: p.Type
  ): Lower[p.Expr] = {
    val ref = calleeOf(inputs, sym)
    found(Findings(bytecodeRoots = ListSet(ref))).map(_ =>
      p.Expr.Invoke(p.Type.FnRef(BytecodeRemapper.symbolOf(ref.owner, ref.name)), Nil, None, args, rtn)
    )
  }

  private def callImpl(
      scope: Scope,
      call: ImplCall
  ): Lower[p.Expr] = {
    import call.*
    values
      .traverse {
        case Left(t) => t.success
        case Right(_) =>
          (s"`${fullName(impl)}` backs a functional value that closes over another functional " +
            "value, but its body is not available to inline").fail
      }
      .lower
      .flatMap { terms =>
        impl.asType.getParameterTypes.asScala.toList.traverse(JavaTyper.typer(_)).lower.flatMap { paramTpes =>
          val args =
            if (paramTpes.size == terms.size) terms.zip(paramTpes).traverse((a, t) => coerce(scope, a, t))
            else terms.pure[Lower]
          args.flatMap { args =>
            intrinsicOf(scope.inputs, impl, args).flatMap {
              case Some(e) => Lower.pure(e)
              case None if isUserMethod(impl) =>
                for {
                  _ <- found(Findings(fnSyms = ListSet(impl), callees = VectorMap(scope.self -> ListSet(impl))))
                  receiverTpeArgs =
                    recv.map(r => referent(r.tpe)).collect { case p.Type.Struct(_, ts) => ts }.getOrElse(Nil)
                  ls <- lengthArgsFor(scope, impl, Nil).lower
                  ss <- staticArgsFor(scope, impl).lower
                  passedRecv <- recv
                    .fold(Option.empty[p.Term].pure[Lower])(r => byReference(scope, referencedObject(r)).map(Some(_)))
                  passedArgs <- args
                    .zip(impl.asType.getParameterTypes.asScala.toList)
                    .traverse((a, t) =>
                      byReference(scope, if (t.getKind == TypeKind.DECLARED) referencedObject(a) else a)
                    )
                } yield p.Expr.Invoke(
                  p.Type.FnRef(p.Sym(fullName(impl))),
                  receiverTpeArgs,
                  passedRecv,
                  passedArgs ++ ls ++ ss,
                  rtn
                )
              case None =>
                s"Cannot lower a functional value backed by `${fullName(impl)}`, which has no body to inline".fail.lower
            }
          }
        }
      }
  }

  def bindInlineParams(
      scope: Scope,
      params: List[? <: VariableTree],
      values: List[Either[p.Term, Closure]]
  ): Lower[Scope] = params.zip(values).foldLeft(Lower.pure(scope)) {
    case (acc, (v, Right(c))) => acc.map(s => s.copy(closures = s.closures.updated(declOf(v), c)))
    case (acc, (v, Left(t))) =>
      acc.flatMap { s =>
        JavaTyper.typer(jcType(v)).lower.flatMap { declared =>
          val tpe   = if (referent(t.tpe) == declared) t.tpe else declared
          val named = p.Named(s.uniqueName(v.getName.toString), tpe)
          coerce(s, t, tpe).flatMap(c =>
            emit(p.Stmt.Var(named, Some(p.Expr.Alias(c)), isMutable = true))
              .map(_ => s.copy(locals = s.locals.updated(declOf(v), named)))
          )
        }
      }
  }

  private def inlineBody(
      scope: Scope,
      sym: JSymbol.MethodSymbol,
      tree: MethodTree,
      values: List[Either[p.Term, Closure]],
      rtn: p.Type,
      recursed: => String,
      supplier: String,
      escaping: => String
  )(self: => Lower[Option[p.Named]]): Lower[p.Expr] = {
    val params   = tree.getParameters.asScala.toList
    val stmts    = tree.getBody.getStatements.asScala.toList
    val returns  = LambdaOutliner.collectTree(tree.getBody) { case r: ReturnTree => r :: Nil; case _ => Nil }
    val trailing = stmts.lastOption.collect { case r: ReturnTree => r }
    if (scope.isInlining(sym)) recursed.fail.lower
    else if (params.size != values.size)
      s"`${fullName(sym)}` takes ${params.size} parameter(s) but $supplier supplies ${values.size}".fail.lower
    else if (returns.size > trailing.size) escaping.fail.lower
    else {
      val inner = scope.copy(inlining = scope.inlining + sym)
      for {
        this0 <- self
        bound <- bindInlineParams(inner, params, values)
        bodyScope = bound.copy(receiver = this0)
        finalScope <- mapStmts(bodyScope, stmts.filterNot(s => trailing.contains(s)))
        r <- trailing.flatMap(r => Option(r.getExpression)) match {
          case Some(e) =>
            mapTermAs(finalScope, e, rtn)
          case None => (p.Term.Unit0Const: p.Term).pure[Lower]
        }
      } yield p.Expr.Alias(r)
    }
  }

  private def inlineImpl(
      scope: Scope,
      call: ImplCall,
      tree: MethodTree
  ): Lower[p.Expr] = {
    import call.*
    inlineBody(
      scope,
      impl,
      tree,
      values,
      rtn,
      s"Functional value backed by `${fullName(impl)}` closes over itself",
      "the functional value",
      s"Cannot inline `${fullName(impl)}`: a functional value's body may only return from its last statement"
    ) {
      recv.traverse { r =>
        asSelect(p.Expr.Alias(r)).lower.flatMap { _ =>
          val n = p.Named(scope.uniqueName("this$"), r.tpe)
          emit(p.Stmt.Var(n, Some(p.Expr.Alias(r)))).map(_ => n)
        }
      }
    }
  }

  // structs hold their own members only, so an inherited method cannot be called against a subclass struct
  private def inlineInherited(
      scope: Scope,
      sym: JSymbol.MethodSymbol,
      tree: MethodTree,
      self: p.Named,
      args: List[p.Term],
      rtn: p.Type
  ): Lower[p.Expr] = inlineBody(
    scope,
    sym,
    tree,
    args.map(Left(_)),
    rtn,
    s"`${fullName(sym)}` is inherited and recurses into itself",
    "the call site",
    s"Cannot inline the inherited `${fullName(sym)}`: only a body whose sole `return` is its last " +
      "statement can be lowered into its caller"
  )(Some(self).pure[Lower])

  private def inheritedCall(
      scope: Scope,
      d: Dispatch,
      cls: JSymbol.ClassSymbol
  ): Lower[p.Expr] =
    inlineAt(
      scope,
      d,
      overrideIn(scope, cls, d.sym).getOrElse(d.sym),
      cls.flatName.toString,
      "allocated in the region"
    )

  private def referent(t: p.Type): p.Type = t match {
    case p.Type.Ptr(s @ p.Type.Struct(_, _), _) => s
    case other                                  => other
  }

  private def regionAllocated(scope: Scope, tpe: p.Type): Option[JSymbol.ClassSymbol] = referent(tpe) match {
    case p.Type.Struct(name, _) =>
      val fqn = name.fqn.mkString(".")
      scope.known.witnessed.collectFirst { case c: JSymbol.ClassSymbol if JavaTyper.structName(c) == fqn => c }
    case _ => None
  }

  private def overrideIn(
      scope: Scope,
      cls: JSymbol.ClassSymbol,
      sym: JSymbol.MethodSymbol
  ): Option[JSymbol.MethodSymbol] =
    cls.getEnclosedElements.asScala.collectFirst {
      case m: JSymbol.MethodSymbol
          if !m.getModifiers.contains(Modifier.ABSTRACT) && scope.inputs.elements.overrides(m, sym, cls) =>
        m
    }

  private def referencedObject(t: p.Term): p.Term = t match {
    case sel @ p.Term.Select(_, _, p.Type.Ptr(s @ p.Type.Struct(_, _), p.Type.Space.Global)) =>
      p.Term.Select(sel.root, sel.steps :+ p.PathStep.Deref, s)
    case _ => t
  }

  private def applyClosure(
      scope: Scope,
      cl: Closure,
      samArgs: List[Either[p.Term, Closure]]
  ): Lower[p.Expr] = {
    val impl   = cl.impl
    val values = cl.captures ++ samArgs
    for {
      _   <- refuseStub(impl).lower
      rtn <- JavaTyper.typer(impl.getReturnType).lower
      recvAndValues <- {
        if (impl.isStatic) (Option.empty[p.Term], values).success
        else
          values.headOption match {
            case Some(Left(r)) => (Some(r), values.tail).success
            case _ => s"Instance method `${fullName(impl)}` backs a functional value with no receiver capture".fail
          }
      }.lower
      (recv, rest) = recvAndValues
      e <- scope.inputs.treeOf(impl) match {
        case Some(tree) => inlineImpl(scope, ImplCall(impl, recv, rest, rtn), tree)
        case None       => callImpl(scope, ImplCall(impl, recv, rest, rtn))
      }
      result <- spill(scope, e, rtn)
    } yield p.Expr.Alias(result)
  }

  private def superCall(scope: Scope, d: Dispatch): Lower[p.Expr] =
    inlineAt(scope, d, d.sym, ownerName(d.sym), "reached through `super`")

  private def inlineAt(
      scope: Scope,
      d: Dispatch,
      target: JSymbol.MethodSymbol,
      receiver: String,
      how: String
  ): Lower[p.Expr] = {
    import d.*
    val refused = s"Cannot call `${fullName(sym)}` on `$receiver` $how"
    (recv, scope.inputs.treeOf(target)) match {
      case (p.Term.Select(root, Nil, _), Some(tree)) =>
        val inlined = inlineInherited(scope, target, tree, root, args, rtn)
        WriterT(inlined.run.leftMap(e => RuntimeException(s"$refused: ${e.getMessage}")))
      case (_, None) =>
        s"$refused: its body is not available to lower into the caller".fail.lower
      case _ =>
        s"$refused: only a receiver held in a local can carry an inherited call".fail.lower
    }
  }

  private def samCall(scope: Scope, mi: MethodInvocationTree): Option[Lower[p.Expr]] =
    mi.getMethodSelect match {
      case fa: MemberSelectTree =>
        closureOf(scope, fa.getExpression).map { clr =>
          for {
            cl   <- clr
            args <- argValues(scope, mi.getArguments.asScala.toList)
            e    <- applyClosure(scope, cl, args)
          } yield e
        }
      case _ => None
    }

  private def reflectedGet(
      scope: Scope,
      mi: MethodInvocationTree
  ): Option[Lower[p.Expr]] =
    mi.getMethodSelect match {
      case fa: MemberSelectTree
          if ReflectedArrays.Getters(fa.getIdentifier.toString) && mi.getArguments.size == 1
            && JavaTyper.reflectedArray(jcType(fa.getExpression)) =>
        Some(
          for {
            arr  <- mapTerm(scope, fa.getExpression)
            idx  <- mapTerm(scope, mi.getArguments.get(0))
            comp <- JavaTyper.typer(jcType(mi)).lower
          } yield p.Expr.Index(arr, idx, comp)
        )
      case _ => None
    }

  def invoke(scope: Scope, mi: MethodInvocationTree): Lower[p.Expr] =
    reflectedGet(scope, mi).getOrElse(dynamicSym(mi) match {
      case Some(d) if metafactoryImpl(d).isDefined =>
        ("A functional value has no device representation, so it only lowers where it is called " +
          "directly in the region; it cannot be stored in a field, returned, or handed to a method " +
          "whose body is not available").fail.lower
      case Some(d) => s"Unsupported dynamic call site `${d.name}` (bootstrapped by ${Option(d.bsm).orNull})".fail.lower
      case None    => samCall(scope, mi).getOrElse(plainInvoke(scope, mi))
    })

  private def refuseStub(sym: JSymbol.MethodSymbol): Result[Unit] =
    InterfaceStub
      .identityOf(sym)
      .orElse(InterfaceStub.linearisedOf(sym).map(_._1))
      .traverse_ { identity =>
        StubAnnotations.refusal(s"${ownerName(sym)}.${sym.name}", identity).fail
      }

  private def plainInvoke(scope: Scope, mi: MethodInvocationTree): Lower[p.Expr] =
    boxIdentity(scope, mi).flatMap {
      case Some(e) => Lower.pure(e)
      case None =>
        for {
          symRecvFound <- mi.getMethodSelect match {
            case fa: MemberSelectTree =>
              methodSymOf(fa).lower.flatMap { msym =>
                if (msym.isStatic) Lower.pure((msym, Option.empty[p.Term], Findings.empty))
                else
                  listen(mapExpr(scope, fa.getExpression)).flatMap { (found, r) =>
                    bind(scope, r).map(bound => (msym, Option(bound), found))
                  }
              }
            case id: IdentifierTree =>
              methodSymOf(id).lower.flatMap { msym =>
                if (msym.isStatic) Lower.pure((msym, Option.empty[p.Term], Findings.empty))
                else
                  scope.thisOpt
                    .map(self => (msym, Option(selectTerm(Nil, self): p.Term), Findings.empty))
                    .failIfEmpty(s"Cannot resolve receiver for `${id.getName}` outside an instance method")
                    .lower
              }
            case other => s"Unsupported method selector ${other.getKind}".fail.lower
          }
          (sym, recv, recvFound) = symRecvFound
          _   <- refuseStub(sym).lower
          rtn <- JavaTyper.typer(jcType(mi)).lower
          e <- {
            val inner = scope.copy(known = scope.known |+| recvFound)
            if (mi.getArguments.asScala.exists(isClosureTree(inner, _)))
              closureCall(inner, sym, recv, mi.getArguments.asScala.toList, rtn)
            else directCall(inner, mi, sym, recv, rtn)
          }
          result <- spill(scope, e, rtn)
        } yield p.Expr.Alias(result)
    }

  private def closureCall(
      scope: Scope,
      sym: JSymbol.MethodSymbol,
      recv: Option[p.Term],
      argTrees: List[? <: ExpressionTree],
      rtn: p.Type
  ): Lower[p.Expr] = scope.inputs.treeOf(sym) match {
    case Some(tree) =>
      argValues(scope, argTrees).flatMap(vs => inlineImpl(scope, ImplCall(sym, recv, vs, rtn), tree))
    case None =>
      (s"`${fullName(sym)}` is handed a functional value, which has no device representation, and " +
        "its body is not available to lower into the call site").fail.lower
  }

  // keep an object element as an lvalue path: Index would copy it before the callee takes its address
  @tailrec
  private def callArg(scope: Scope, a: ExpressionTree): Lower[p.Expr] =
    a match {
      case par: ParenthesizedTree => callArg(scope, par.getExpression)
      case aa: ArrayAccessTree =>
        JavaTyper.typer(jcType(aa)).lower.flatMap {
          case p.Type.Struct(_, _) if !sharedArray(aa.getExpression) =>
            selectPath(scope, aa).map(p.Expr.Alias(_))
          case _ => mapExpr(scope, a)
        }
      case _ => mapExpr(scope, a)
    }

  @tailrec
  private def objectElementArg(a: ExpressionTree): Boolean = a match {
    case par: ParenthesizedTree => objectElementArg(par.getExpression)
    case aa: ArrayAccessTree =>
      !sharedArray(aa.getExpression) && JavaTyper.typer(jcType(aa)).exists {
        case p.Type.Struct(_, _) => true
        case _                   => false
      }
    case _ => false
  }

  @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
  private def hasInvocation(t: Tree): Boolean = {
    val scanner = InvocationScanner()
    scanner.scan(t, null)
    scanner.found
  }

  private class InvocationScanner extends TreeScanner[Void, Void] {
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    var found = false
    @SuppressWarnings(Array("scalafix:NoBoxedPrimitives.boxed-type"))
    override def visitMethodInvocation(node: MethodInvocationTree, p: Void): Void = {
      found = true
      super.visitMethodInvocation(node, p)
    }
  }

  private def directCall(
      scope: Scope,
      mi: MethodInvocationTree,
      sym: JSymbol.MethodSymbol,
      recv: Option[p.Term],
      rtn: p.Type
  ): Lower[p.Expr] =
    for {
      paramTpes <- sym.asType.getParameterTypes.asScala.toList.traverse(JavaTyper.typer(_)).lower
      argTrees = mi.getArguments.asScala.toList
      _ <-
        if (
          argTrees.zipWithIndex.exists { case (a, i) =>
            hasInvocation(a) && argTrees.take(i).exists(objectElementArg(_))
          }
        )
          "an object element followed by a call argument would change the element before it is passed".fail.lower
        else Lower.pure(())
      lowered <- lowerAll(argTrees) { a =>
        listen(callArg(scope, a)).flatMap { (found, e) =>
          val len = symOf(a)
            .flatMap(scope.arrayLengths.get(_))
            .orElse(a match { case _: NewArrayTree => found.newArrayLengths.get(a); case _ => None })
          bind(scope, e).map(bound => (found, bound, len))
        }
      }
      argFound   = lowered.foldLeft(Findings.empty)((acc, t) => acc |+| t._1)
      raw        = lowered.map(_._2)
      argLengths = lowered.map(_._3)
      flows = argTrees.zipWithIndex.flatMap { (a, i) =>
        symOf(a).flatMap(scope.paramOf.get(_)).map(j => (sym, i, j))
      }
      _ <-
        if (flows.isEmpty) Lower.pure(())
        else found(Findings(lengthFlows = VectorMap(scope.self -> ListSet.from(flows))))
      viaBytecode = recv.isEmpty && isBytecodeCallee(scope.inputs, sym)
      args <-
        if (paramTpes.size == raw.size) raw.zip(paramTpes).traverse((a, t) => coerceArg(scope, a, t, viaBytecode))
        else raw.pure[Lower]
      e <- intrinsicOf(scope.inputs, sym, args).flatMap {
        case Some(e) => Lower.pure(e)
        case None =>
          invokeOf(
            scope.copy(known = scope.known |+| argFound),
            sym,
            recv,
            args,
            argLengths,
            rtn,
            !isSuperCall(mi)
          )
      }
    } yield e

  private def isSuperCall(mi: MethodInvocationTree): Boolean = mi.getMethodSelect match {
    case fa: MemberSelectTree =>
      fa.getExpression match {
        case id: IdentifierTree      => id.getName.contentEquals("super")
        case outer: MemberSelectTree => outer.getIdentifier.contentEquals("super")
        case _                       => false
      }
    case _ => false
  }

  private def overridable(sym: JSymbol.MethodSymbol): Boolean =
    isUserMethod(sym) && !sym.isStatic && !sym.isConstructor &&
      (sym.getModifiers.asScala.toSet & Set(Modifier.PRIVATE, Modifier.FINAL)).isEmpty &&
      !sym.owner.getModifiers.contains(Modifier.FINAL)

  private def isRecordAccessor(sym: JSymbol.MethodSymbol): Boolean = sym.owner match {
    case c: JSymbol.ClassSymbol if c.getKind == ElementKind.RECORD =>
      c.getEnclosedElements.asScala.exists(e => e.getKind == ElementKind.FIELD && e.getSimpleName == sym.name)
    case _ => false
  }

  private def invokeOf(
      scope: Scope,
      sym: JSymbol.MethodSymbol,
      receiver: Option[p.Term],
      args: List[p.Term],
      argLengths: List[Option[p.Term]],
      rtn: p.Type,
      virtual: Boolean
  ): Lower[p.Expr] = {
    val recv = receiver.map(referencedObject(_))
    if (recv.isEmpty && isBytecodeCallee(scope.inputs, sym))
      args.traverse(byReference(scope, _)).flatMap(bytecodeCall(scope.inputs, sym, _, rtn))
    else if (sym.name.toString == "<init>")
      if (args.isEmpty) (p.Expr.Alias(p.Term.Unit0Const): p.Expr).pure[Lower]
      else s"Unsupported constructor delegation to `${fullName(sym)}`".fail.lower
    else if (ownerName(sym) == EnumOwner && recv.isDefined)
      if (sym.name.toString == "ordinal" && args.isEmpty) p.Expr.Alias(recv.get).pure[Lower]
      else s"Unsupported `${fullName(sym)}`: an enum value travels as its ordinal alone".fail.lower
    else if (isRecordAccessor(sym) && args.isEmpty && recv.isDefined)
      asSelect(p.Expr.Alias(recv.get)).map(sel => p.Expr.Alias(fieldOf(sel, sym.name.toString, rtn))).lower
    else if (recv.isDefined && sym.getModifiers.contains(Modifier.ABSTRACT))
      regionAllocated(scope, recv.get.tpe) match {
        case Some(cls) =>
          overrideIn(scope, cls, sym)
            .failIfEmpty(s"`${cls.flatName}` declares no override of `${fullName(sym)}` to call")
            .lower
            .flatMap { impl =>
              for {
                _          <- found(Findings(fnSyms = ListSet(impl), callees = VectorMap(scope.self -> ListSet(impl))))
                ls         <- lengthArgsFor(scope, impl, argLengths).lower
                ss         <- staticArgsFor(scope, impl).lower
                passedRecv <- recv.fold(Option.empty[p.Term].pure[Lower])(r => byReference(scope, r).map(Some(_)))
                passedArgs <- args.traverse[Lower, p.Term](byReference(scope, _))
              } yield p.Expr.Invoke(
                p.Type.FnRef(p.Sym(fullName(impl))),
                Nil,
                passedRecv,
                passedArgs ++ ls ++ ss,
                rtn
              )
            }
        case None => emitDispatch(scope, Dispatch(sym, recv.get, args, rtn), argLengths)
      }
    else
      recv.filter(_ => virtual).flatMap(r => regionAllocated(scope, r.tpe)).filter(_ != sym.owner) match {
        case Some(cls) => inheritedCall(scope, Dispatch(sym, recv.get, args, rtn), cls)
        case None if recv.isDefined && !virtual && isUserMethod(sym) =>
          superCall(scope, Dispatch(sym, recv.get, args, rtn))
        case None if recv.isDefined && virtual && overridable(sym) && isOverridden(scope, sym) =>
          emitDispatch(scope, Dispatch(sym, recv.get, args, rtn), argLengths)
        case None =>
          val receiverTpeArgs =
            recv.map(r => referent(r.tpe)).collect { case p.Type.Struct(_, ts) => ts }.getOrElse(Nil)
          val user = isUserMethod(sym)
          for {
            _ <-
              if (user) found(Findings(fnSyms = ListSet(sym), callees = VectorMap(scope.self -> ListSet(sym))))
              else Lower.pure(())
            passed  <- if (user) recv.traverse[Lower, p.Term](byReference(scope, _)) else recv.pure[Lower]
            passedA <- if (user) args.traverse[Lower, p.Term](byReference(scope, _)) else args.pure[Lower]
            ls      <- lengthArgsFor(scope, sym, argLengths).lower
            ss      <- staticArgsFor(scope, sym).lower
          } yield p.Expr.Invoke(p.Type.FnRef(p.Sym(fullName(sym))), receiverTpeArgs, passed, passedA ++ ls ++ ss, rtn)
      }
  }
}
