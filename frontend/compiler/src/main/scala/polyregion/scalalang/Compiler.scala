package polyregion.scalalang

import cats.syntax.all.*
import polyregion.ast.Traversal.*
import polyregion.ast.pass.*
import polyregion.ast.{PolyAST as p, *}
import polyregion.intrinsic.IntrinsicTable
import polyregion.bytecode.BytecodeResolver
import polyregion.launch.CompileOptions

import scala.annotation.tailrec
import scala.quoted.Expr
import scala.util.Try

object Compiler {

  import Remapper.*
  import Retyper.*

  private def failIfVerificationErrors(
      label: String,
      verification: List[(p.Function, List[String])]
  ): Result[Unit] =
    if (verification.exists(_._2.nonEmpty))
      s"$label validation failed (error=${verification.map(_._2.size).sum})\n${verification
          .map { case (f, es) =>
            s"${f.repr.linesIterator.map("\t|" + _).mkString("\n")}\n\t[Errors]\n${es.map("\t -> " + _).mkString("\n")}"
          }
          .mkString("\n")}".fail
    else ().success

  private def logVerifier(log: Log, verification: List[(p.Function, List[String])]): Unit =
    log.info(
      "Verifier",
      verification.map((f, xs) => s"${f.signatureKey}\nError = ${xs.map("\t->" + _).mkString("\n")}")*
    )

  def deriveSignature(using q: Quoted)(f: q.DefDef): Result[p.Signature] =
    signatureOf(f, q.RemapContext(root = f.symbol)).map(_.signature)

  // an inherited member is called through another class, so only the last part of its name has to match
  private def matchingSignatures(sigs: Iterable[p.Signature], target: p.Expr.Invoke): List[p.Signature] = {
    val tpeArgCount = target.tpeArgs.size
    val argCount    = target.args.size
    val argTpes     = target.args.map(_.tpe)
    val matching = sigs
      .collect {
        case sig
            if sig.name.last == target.calleeName.last &&
              sig.tpeVars.size == tpeArgCount &&
              sig.args.size == argCount =>
          val appliedTypes =
            sig.tpeVars.zip(target.tpeArgs).map((variable, tpe) => (variable: p.Type) -> tpe).toMap
          sig.modifyAll[p.Type](_.mapLeaf(t => appliedTypes.getOrElse(t, t))) -> sig
      }
      .collect {
        case (applied, sig)
            if applied.rtn == target.rtn &&
              applied.args == argTpes &&
              applied.receiver == target.receiver.map(_.tpe) =>
          sig
      }
      .toList
    val sameName = matching.filter(_.name == target.calleeName)
    if (sameName.nonEmpty) sameName else matching
  }

  // two mirrored collections inherit the same method, and only the receiver tells them apart
  private def sameReceiverClass(sig: p.Signature, target: p.Expr.Invoke): Boolean =
    (sig.receiver, target.receiver.map(_.tpe)) match {
      case (Some(p.Type.Struct(a, _)), Some(p.Type.Struct(b, _))) => a == b
      case _                                                      => true
    }

  private type MirrorLut = Map[p.Signature, (p.Function, Set[p.StructDef])]

  private def selectedBy(target: p.Expr.Invoke)(name: p.Sym, sigs: List[p.Signature]): List[p.Signature] = {
    val exact = matchingSignatures(sigs, target)
    // a closure argument or a wider result keeps the applied signature from matching exactly
    def sameShape = {
      val (tpeArity, arity) = (target.tpeArgs.size, target.args.size)
      sigs.filter(s =>
        s.name == name && s.tpeVars.size == tpeArity && s.args.size == arity && sameReceiverClass(s, target)
      )
    }
    if (exact.nonEmpty) exact else sameShape
  }

  private def mirrorSignatures(name: p.Sym, target: p.Expr.Invoke)(fnLut: MirrorLut): List[p.Signature] =
    selectedBy(target)(name, fnLut.keys.toList).distinctBy(fnLut(_)._1.name)

  private def mirrorsOf(name: p.Sym, target: p.Expr.Invoke)(fnLut: MirrorLut): List[(p.Function, Set[p.StructDef])] =
    mirrorSignatures(name, target)(fnLut).map(fnLut(_))

  private def mirrorsCalledBy(root: p.Function)(fnLut: MirrorLut): List[(p.Function, Set[p.StructDef])] = {
    def called(fn: p.Function): List[p.Signature] = fn
      .collectWhere[p.Expr] { case invoke @ p.Expr.Invoke(p.Type.FnRef(name), _, _, _, _) =>
        mirrorSignatures(name, invoke)(fnLut)
      }
      .flatten
    Closure.order(called(root))(signature => called(fnLut(signature)._1)).map(fnLut(_))
  }

  // Intrinsify replaces calls to these with an allocation, so the ClassTag bodies behind them are never needed
  private val ArrayAllocators = Set("scala.Array$.ofDim", "scala.runtime.Arrays$.newGenericArray")

  // a Java static method has no TASTy, so the bytecode tier lowers it from its class file
  private def bytecodeFallback(using
      q: Quoted
  )(
      sym: q.Symbol,
      defDef: q.DefDef,
      target: p.Expr.Invoke
  ): Option[Result[List[p.Function]]] = {
    val flags = sym.flags
    Option.when(flags.is(q.Flags.JavaDefined) && flags.is(q.Flags.JavaStatic)) {
      for {
        signature <- deriveSignature(defDef)
        _ <- (signature.rtn :: signature.args).filterNot(BytecodeResolver.lowerable(_)) match {
          case Nil => ().success
          case unfit =>
            (s"Cannot lower the Java static `${sym.fullName}` from its class file: " +
              s"${unfit.map(_.repr).mkString(", ")} cannot travel to a device, only primitives and their arrays can").fail
        }
        bytes = BytecodeResolver.loaderClasses(getClass.getClassLoader, ClassLoader.getSystemClassLoader)
        owner   <- BytecodeResolver.locate(sym.owner.fullName.stripSuffix("$"), bytes)
        ref     <- BytecodeResolver.descriptorFor(owner, sym.name, signature.args, signature.rtn, bytes)
        lowered <- BytecodeResolver.resolveRoot(ref, bytes)
        (root, closure) = lowered
        _ <-
          if (closure.virtualCalls.isEmpty) ().success
          else
            (s"Cannot lower the Java static `${sym.fullName}` from its class file: it calls through a receiver " +
              s"(${closure.virtualCalls.map(_.repr).mkString(", ")}), and Scala programs cannot close the set of " +
              "classes that receiver can be").fail
        _ <-
          if (closure.structs.isEmpty) ().success
          else
            (s"Cannot lower the Java static `${sym.fullName}` from its class file: it builds objects of " +
              s"${closure.structs.map(_.name.repr).mkString(", ")}, and Scala programs carry no class file layouts").fail
      } yield
        if (root.name != target.calleeName)
          BytecodeResolver.callableAs(root, target.calleeName, None) :: closure.functions
        else closure.functions
    }
  }

  def compileAllDependencies(using
      q: Quoted
  )(
      sink: Log,
      deps: q.FnWitnesses,
      missingDefDefs: Map[q.Symbol, q.DefDef],
      existing: List[p.Function],
      renameMap: Map[q.Symbol, p.Sym] = Map.empty,
      callers: List[p.Function] = Nil,
      options: CompileOptions = CompileOptions.Default,
      target: String,
      enclosing: Map[q.Symbol, p.Expr],
      overridesOf: (q.Symbol, Set[p.Expr.Invoke]) => List[q.Symbol]
  )(
      fnLut: Map[p.Signature, (p.Function, Set[p.StructDef])],
      structDefs: Map[p.Sym, p.StructDef]
  ): Result[(List[p.Function], Set[p.StructDef], Set[q.Symbol], Boolean, q.FnWitnesses)] = {
    case class Reached(
        pending: q.FnWitnesses,
        functions: List[p.Function] = Nil,
        classes: Set[p.StructDef] = Set.empty,
        modules: Set[q.Symbol] = Set.empty,
        imports: List[InterfaceResolver.Import] = Nil,
        seen: q.FnWitnesses = Map.empty
    )
    val existingFns = existing.map(f => f.signature -> f).toMap
    for {
      log <- sink.subLog(s"Compile ${deps.size} dependent function(s)").success
      _ = deps.foreach { (fn, ivks) =>
        log.info(q.DefDef(fn, rhsFn = _ => None).show, ivks.map(_.repr).toList.sorted*)
      }

      reached <- Reached(pending = deps).iterateWhileM { previous =>
        // a call that dispatches in a dependent function needs the overriding bodies as much as one in the root does
        val overriding = previous.pending.toList.flatMap { (sym, ivks) =>
          overridesOf(sym, ivks)
            .filterNot(o => previous.seen.contains(o) || previous.pending.contains(o))
            .map(_ -> ivks)
        }
        (previous.pending.toList ::: overriding)
          .flatMap((sym, ivks) => ivks.groupBy(_.receiver.map(_.tpe)).values.map(group => sym -> Set(group.head)))
          .foldLeftM(
            previous.copy(pending = Map.empty, seen = previous.seen |+| previous.pending |+| overriding.toMap)
          ) { case (acc, (sym, ivks)) =>
            for {
              // XXX a later pass specialises generic calls
              _ <-
                if (ivks.map(_.callee).size != 1)
                  s"Cannot collapse multiple invocations (${ivks.map(_.repr)}), term compiler may have miscompiled".fail
                else ().success
              target: p.Expr.Invoke = ivks.head

              r <- matchingSignatures(existingFns.keys, target) match {
                case _ :: Nil =>
                  acc.success
                case Nil =>
                  val defDef = sym.tree match {
                    case d: q.DefDef => d
                    case _           => throw IllegalStateException(s"${sym.fullName} is not a method definition")
                  }
                  // their bodies are throwing stubs, and Intrinsify replaces the calls
                  val owner              = sym.maybeOwner.fullName
                  val isScalaArrayMethod = owner == "scala.Array" || ArrayAllocators.contains(sym.fullName)
                  val isIntrinsicStub    = owner.stripSuffix("$") == "polyregion.scalalang.intrinsics"
                  if (isScalaArrayMethod || isIntrinsicStub)
                    acc.success
                  else {
                    mirrorsOf(p.Sym(sym.fullName), target)(fnLut) match {
                      case Nil =>
                        val actualDefDef = missingDefDefs.getOrElse(sym, defDef)
                        val actualSym    = actualDefDef.symbol

                        InterfaceResolver.interfaceIdentity(actualSym) match {
                          case Some((packageName, declaration)) =>
                            val required =
                              InterfaceResolver.Import(packageName, declaration, target.copy(receiver = None))
                            acc.copy(imports = acc.imports :+ required).success
                          case None if actualDefDef.rhs.isEmpty =>
                            bytecodeFallback(actualSym, actualDefDef, target) match {
                              case Some(lowered) =>
                                lowered.map(fs => acc.copy(functions = fs ::: acc.functions))
                              case None =>
                                log.info(
                                  s"No implementation: ${target.repr} (${actualSym.flags.show}); ${actualSym.hashCode()}",
                                  fnLut.keys.map(r => s"Candidate: ${r.repr}").toList*
                                )
                                acc.success
                            }

                          case None =>

                            val visible = RefOutliner
                              .enclosingRefs(actualDefDef :: Nil)
                              .map(_.symbol)
                              .distinct
                              .flatMap(s => enclosing.get(s).map(s -> _))
                            val scope = visible.toMap
                            val assigned = q.collectTree[String](actualDefDef) {
                              case q.Assign(lhs, _) =>
                                val sym = lhs.symbol
                                Option.when(scope.contains(sym))(sym.name).toList
                              case _ => Nil
                            }

                            for {
                              _ <-
                                if (assigned.isEmpty) ().success
                                else
                                  s"`${actualSym.name}` assigns `${assigned.distinct.mkString("`, `")}` from an enclosing scope, a kernel captures it by value and the write would be lost".fail
                              log <- log
                                .subLog(s"Compile (no replacement): ${target.repr} (${actualSym.fullName})")
                                .success
                              (fn0Raw, deps) <- compileFn(log, actualDefDef, scope)
                              fn0 = fn0Raw.copy(decl =
                                fn0Raw.decl.copy(
                                  name = renameMap.getOrElse(actualSym, fn0Raw.name),
                                  termCaptures = visible.collect { case (_, p.Expr.Alias(p.Term.Select(n, Nil, _))) =>
                                    p.Arg(n)
                                  }
                                )
                              )
                              (fn1, wit0, clsDeps, moduleDeps, resolved) <- compileAndReplaceStructDependencies(
                                log,
                                fn0,
                                deps
                              )(
                                structDefs
                              )
                              local = resolved.map(_.name).toSet
                            } yield acc.copy(
                              pending = acc.pending ++ wit0.filterNot((sym, ivks) =>
                                previous.pending.contains(sym) || acc.pending.contains(sym) ||
                                  ivks.exists(ivk => local(ivk.calleeName))
                              ),
                              functions = fn1 :: acc.functions ::: resolved,
                              classes = clsDeps ++ acc.classes,
                              modules = moduleDeps ++ acc.modules
                            )
                        }
                      case (fn, clsDeps) :: Nil =>
                        for {
                          log <- log.subLog(s"${target.repr}").success
                          _ = log.info("Callsites", ivks.map(_.repr).toList*)
                          _ = log.info("Replacing with impl:", fn.repr)
                          _ = log.info("Additional structs:", clsDeps.map(_.repr).toList*)

                          originalFnOwner = defDef.symbol.owner

                          originalFnOwnerStructDef <- structDef0(originalFnOwner)
                            .adaptError(e =>
                              CompilerException(s"Cannot resolve struct def for owner of function $defDef", e)
                            )
                          (called, calledDeps) = mirrorsCalledBy(fn)(fnLut).unzip
                        } yield acc.copy(
                          functions = fn.copy(decl = fn.decl.copy(name = target.calleeName)) ::
                            called.diff(acc.functions) ::: acc.functions,
                          classes = clsDeps ++ calledDeps.flatten ++ acc.classes
                        )
                      case ambiguous =>
                        s"Ambiguous replacement for ${target.repr}, the following replacements all match the signature:\n${ambiguous
                            .map("\t" + _._1.repr)
                            .mkString("\n")}".fail
                    }
                  }
                case overloads =>
                  s"Ambiguous overload for ${target.repr}, the following existing resolved function all match the signature:\n${overloads
                      .map("\t" + _._1.repr)
                      .mkString("\n")}".fail
              }

            } yield r
          }
      }(_.pending.nonEmpty)
      imports <- InterfaceResolver
        .importAll(
          reached.imports,
          callers ::: existing ::: reached.functions,
          options.roots,
          options.capabilities.toSet,
          Map.empty,
          List(target)
        )
        .map(_(target))
        .leftMap(errors => CompilerException(errors.mkString("\n")))
    } yield (
      imports._1 ::: reached.functions,
      imports._2 ++ reached.classes,
      reached.modules,
      reached.imports.nonEmpty,
      reached.seen
    )
  }

  // a tag identifies a class but not its type arguments, so a generic candidate dispatches only where each type
  // parameter of its struct is a type argument of the receiver's struct
  private def instancesOf(using
      q: Quoted
  )(
      method: q.Symbol,
      cls: q.Symbol,
      implOwner: q.Symbol,
      receivers: Set[p.Sym],
      classes: List[q.Symbol]
  ): Option[Map[p.Sym, Devirtualise.Instance]] = {
    val clsVars                  = clsTypeCtorNames(cls)
    val own                      = method.paramSymss.flatten.count(s => s.isType || callableVar(s).isDefined)
    def seenFrom(base: q.Symbol) = Try(q.This(cls).tpe.baseType(base).typeArgs).toOption
    def paramOf(arg: q.TypeRepr) = arg.dealias match {
      case ref @ q.TypeRef(_, name) if ref.typeSymbol.isTypeParam && clsVars.contains(name) => Some(name)
      case _                                                                                => None
    }
    def bound(fixed: Map[String, p.Type])(t: p.Type): Option[p.Type] = t match {
      case p.Type.Var(n, _)                => fixed.get(n)
      case p.Type.Struct(name, args)       => args.traverse(bound(fixed)).map(p.Type.Struct(name, _))
      case p.Type.Ptr(comp, space)         => bound(fixed)(comp).map(p.Type.Ptr(_, space))
      case p.Type.Arr(comp, length, space) => bound(fixed)(comp).map(p.Type.Arr(_, length, space))
      case other                           => Some(other)
    }
    def instance(recv: p.Sym): Option[Devirtualise.Instance] = for {
      recvSym <- (method.maybeOwner :: classes).find(structName0(_) == recv)
      recvVars = clsTypeCtorNames(recvSym)
      seen <- if (clsVars.isEmpty) Some(Nil) else seenFrom(recvSym).filter(_.size == recvVars.size)
      fixed = seen.zip(recvVars).reverse.flatMap((arg, v) => paramOf(arg).map(_ -> (p.Type.Var(v): p.Type))).toMap
      clsArgs <- clsVars.traverse(fixed.get)
      implArgs <-
        if (implOwner == cls) Some(clsArgs)
        else seenFrom(implOwner).flatMap(args => typer0N(args).toOption).flatMap(_._1.traverse(t => bound(fixed)(t._2)))
    } yield Devirtualise.Instance(recvVars, clsArgs, implArgs, own)
    Option
      .unless(Retyper.ownersList(cls).filter(_.isClassDef).exists(clsTypeCtorNames(_).nonEmpty))(())
      .flatMap(_ => receivers.toList.traverse(recv => instance(recv).map(recv -> _)))
      .map(_.toMap)
  }

  private def genericInstancesOf(using
      q: Quoted
  )(
      calls: List[(q.Symbol, List[(q.Symbol, q.Symbol)], Set[p.Sym])],
      classes: List[q.Symbol]
  ): Result[Map[(q.Symbol, q.Symbol), Map[p.Sym, Devirtualise.Instance]]] = {
    val generic = calls.flatMap { (method, candidates, receivers) =>
      candidates.collect {
        case (cls, impl) if Dispatch.isGeneric(cls) || Dispatch.isGeneric(impl.maybeOwner) =>
          (method, cls) -> instancesOf(method, cls, impl.maybeOwner, receivers, classes)
      }
    }
    val refused = generic.collect { case ((method, cls), None) =>
      s"${cls.fullName} (candidate of ${method.fullName})"
    }.distinct
    if (refused.isEmpty) generic.collect { case (key, Some(instances)) => key -> instances }.toMap.success
    else
      s"Cannot devirtualise generic candidate classes, a tag identifies a class but not its type arguments: ${refused.mkString(", ")}".fail
  }

  private def showTree(using q: Quoted)(t: q.Tree): String =
    Try(t.show(using q.Printer.TreeAnsiCode)).getOrElse(t.toString)

  def compileFn(using
      q: Quoted
  ) //
  (
      sink: Log,
      f: q.DefDef,
      scope: Map[q.Symbol, p.Expr] = Map.empty
  ): Result[(p.Function, q.Dependencies)] =
    for {
      log <- sink.subLog(s"Compile DefDef: ${f.name}").success
      _      = log.info("Body", showTree(f))
      symbol = f.symbol
      rhs <- f.rhs.failIfEmpty(s"Function does not contain an implementation: (in ${symbol.maybeOwner}) ${showTree(f)}")

      signed <- signatureOf(f, q.RemapContext(root = symbol))
      (fnRtnTerm -> fnRtnTpe) = signed.rtn
      (fnArgs, paramCtx)      = (signed.args, signed.context)
      allTypeVars             = signed.signature.tpeVars

      _ = log.info(s"Method owner: ${signed.owner}")
      _ = log.info("DefDef arguments", fnArgs.map((a, n) => s"$a(symbol=${a.symbol}) ~> $n")*)
      _ = log.info("DefDef tpe vars (recv+fn)", allTypeVars.map(_.repr)*)

      (rhsStmts, rhsDeps, rhsThisCls) <- fnRtnTerm match {
        case Some(t) =>
          ((p.Stmt.Return(t) :: Nil, q.Dependencies(), None)).success
        case None =>
          compileTerm(
            sink = log,
            term = rhs,
            root = symbol,
            scope = scope,
            tpeArgs = Nil,
            names = paramCtx.names
          ).map((stmts, _, deps, thisCls) => (catchNonLocalReturns(symbol, rhs, fnRtnTpe, stmts), deps, thisCls))
      }

      _ <-
        if (rhsThisCls.exists { case (_, tpe) => tpe != signed.owner })
          s"In `${f.show}` ,`this` type mismatch (${rhsThisCls.map(_._2.repr)}(rhs) != ${signed.owner.repr}(owner))".fail
        else ().success

      deps = rhsDeps.copy(classes = rhsDeps.classes |+| signed.witness)

      compiledFn = p.Function(
        decl = p.FunctionDecl(
          name = q.fnName(symbol),
          tpeVars = allTypeVars,
          receiver = signed.receiver.map(p.Arg(_)),
          args = fnArgs.map { case (_, named) => p.Arg(named) },
          moduleCaptures = deriveModuleStructCaptures(deps).map(p.Arg(_)),
          termCaptures = Nil,
          rtn = fnRtnTpe,
          affinity = p.Function.Affinity.Offload
        ),
        body = rhsStmts,
        visibility = p.Function.Visibility.Exported,
        fpMode = p.Function.FpMode.Relaxed,
        convention = p.CallConvention.RegularCall
      )
      _ = log.info("Result", compiledFn.repr)
    } yield (compiledFn, deps)

  def compileTerm(using
      q: Quoted
  )(
      sink: Log,
      term: q.Term,
      root: q.Symbol,
      scope: Map[q.Symbol, p.Expr],
      tpeArgs: List[p.Type],
      names: Map[q.Symbol, Int]
  ): Result[(List[p.Stmt], p.Type, q.Dependencies, Option[(q.ClassDef, p.Type.Struct)])] = for {
    log <- sink.subLog {
      val label = Try(term.pos)
        .map(pos => s"${pos.sourceFile.name}:${pos.startLine}~${pos.endLine}")
        .getOrElse("<no pos>")
      s"Compile term: $label"
    }.success
    _ = log.info(
      "Body (AST)",
      Try(pprint.tokenize(term, indent = 1, showFieldNames = true).mkString).getOrElse(term.toString)
    )
    _ = log.info("Body (Ascii)", showTree(term))

    (mapped, c0)        <- q.RemapContext(root = root, refs = scope, names = names).mapTerm(term, None, tpeArgs)
    (_ -> termTpe, wit) <- Retyper.typer0(term.tpe)
    (termValue, c)      <- c0.conform(mapped, termTpe)
    _ <-
      if (
        termTpe != termValue.tpe && !((termTpe, termValue.tpe) match {
          case (p.Type.Exec(_, _, _), p.Type.FnRef(_)) => true
          case _                                       => false
        })
      ) {
        s"Term type ($termTpe) is not the same as term value type (${termValue.tpe}), term was $termValue".fail
      } else ().success
  } yield (c.stmts :+ p.Stmt.Return(termValue), termTpe, c.deps, c.thisCls)

  def findMatchingClassInHierarchy(using
      q: Quoted
  )(symbol: q.Symbol, clsLut: Map[p.Sym, p.StructDef]): Option[p.StructDef] =
    hierarchyOf(symbol).collectFirst(Function.unlift(clsLut.get(_)))

  def hierarchyOf(using q: Quoted)(symbol: q.Symbol): List[p.Sym] =
    if (Retyper.isEnumCase(symbol)) Dispatch.namesOf(symbol)
    else structName0(symbol) :: q.TypeIdent(symbol).tpe.baseClasses.map(structName0(_))

  // a mirror is written for its source's known subclasses, and a class extending an open source keeps its own body
  private def mirrorCovers(using q: Quoted)(symbol: q.Symbol, mirror: p.StructDef): Boolean =
    q.TypeIdent(symbol)
      .tpe
      .baseClasses
      .find(structName0(_) == mirror.name)
      .forall(source => source == symbol || source.flags.is(q.Flags.Sealed) || source.flags.is(q.Flags.Final))

  // the host marshaller copies such a capture into the mirror's `length_` and `data` and never reads it back
  private def copiedFromHost(using q: Quoted)(tpe: q.TypeRepr, clsLut: Map[p.Sym, p.StructDef]): Boolean = {
    val symbol = tpe.widen.typeSymbol
    findMatchingClassInHierarchy(symbol, clsLut)
      .filter(mirrorCovers(symbol, _))
      .exists(mirror => Set("length_", "data").subsetOf(mirror.members.map(_.symbol).toSet))
  }

  def compileAndReplaceStructDependencies(using
      q: Quoted
  )(
      sink: Log,
      fn: p.Function,
      deps: q.Dependencies
  )(
      clsLut: Map[p.Sym, p.StructDef]
  ): Result[(p.Function, q.FnWitnesses, Set[p.StructDef], Set[q.Symbol], List[p.Function])] =
    for {
      log <- sink.subLog("Compile dependent structs & apply replacements").success
      (replacedClasses, classes) <- deps.classes.toList.partitionEitherM { case (clsSym, tpeAps) =>
        findMatchingClassInHierarchy(clsSym, clsLut).filter(mirrorCovers(clsSym, _)) match {
          case Some(x) => Left(tpeAps -> x).success
          case None    => structDef0(clsSym).map(x => Right(tpeAps -> x))
        }
      }
      (replacedModules, modules) <- deps.modules.toList.partitionEitherM { case (symbol, tpe) =>
        findMatchingClassInHierarchy(symbol, clsLut) match {
          case Some(x) => Left(tpe -> x).success
          case None    => structDef0(symbol).map(x => Right(tpe -> x))
        }
      }

      _ = log.info("Replaced modules", replacedModules.map((ap, s) => s"${ap.repr} => ${s.repr}")*)
      _ = log.info("Replaced classes", replacedClasses.map((aps, s) => s"${aps.map(_.repr)} => ${s.repr}")*)
      _ = log.info("Reflected modules", modules.map((ap, s) => s"${ap.repr} => ${s.repr}")*)
      _ = log.info("Reflected classes", classes.map((aps, s) => s"${aps.map(_.repr)} => ${s.repr}")*)

      structDefs =
        (replacedClasses :::
          classes :::
          replacedModules :::
          modules).map(_._2).toSet

      // by name, so a replaced class nested in another's type arguments is found whichever is replaced first
      typeLut: Map[p.Sym, p.Sym] =
        replacedClasses.flatMap((tpeAps, sdef) => tpeAps.map(_.name -> sdef.name)).toMap ++
          replacedModules.map((tpe, sdef) => tpe.name -> sdef.name).toMap

      replaceTpe = (t: p.Type) =>
        t match {
          case p.Type.Struct(name, args) => p.Type.Struct(typeLut.getOrElse(name, name), args)
          case t                         => t
        }

      replaceTpeForTerm = (t: p.Term) =>
        t match {
          case s @ p.Term.Select(_, _, _) => s.modifyAll[p.Type](replaceTpe(_))
          case t                          => t
        }

      mappedFn       = fn.modifyAll[p.Type](replaceTpe(_))
      mappedResolved = deps.resolvedFunctions.map(_.modifyAll[p.Type](replaceTpe(_)))
      mappedFnDeps = deps.functions.map((defdef, ivks) =>
        defdef -> ivks.map(ivk =>
          ivk.copy(
            tpeArgs = ivk.tpeArgs.map(replaceTpe(_)),
            receiver = ivk.receiver.map(replaceTpeForTerm(_)),
            args = ivk.args.map(replaceTpeForTerm(_)),
            rtn = replaceTpe(ivk.rtn)
          )
        )
      )

      _ = log.info("Type replacements", typeLut.map((a, b) => s"${a.repr} => ${b.repr}").toList.sorted*)
      _ = log.info("All struct defs", structDefs.toList.map(_.repr).sorted*)
      _ = log.info(
        "Dependent defs",
        mappedFnDeps.map((f, ivks) => s"${f.fullName} \ncallsites: \n${ivks.map(_.repr).mkString("\n")}").toList*
      )
      _ = log.info("Fn after replacements", mappedFn.repr)

    } yield (mappedFn, mappedFnDeps, structDefs, deps.modules.keySet, mappedResolved)

  // a lambda's `this` is the enclosing instance, so it is captured where some local function reads it
  private def liftClosureReceivers(program: p.Program, isLocal: p.Sym => Boolean): p.Program = {
    val closures = (program.entry.toList ::: program.functions).filter { fn =>
      (isLocal(fn.name) || fn.name.fqn.lastOption.exists(_.contains("$anonfun"))) && fn.receiver.nonEmpty
    }
    val closureNames = closures.map(_.name).toSet
    def forwards(fn: p.Function): Set[p.Sym] = fn.receiver.fold(Set.empty[p.Sym]) { recv =>
      fn.collectWhere[p.Expr] {
        case p.Expr.Invoke(p.Type.FnRef(name), _, Some(p.Term.Select(root, Nil, _)), _, _)
            if root == recv.named && closureNames(name) =>
          name
      }.toSet
    }
    def usesDirectly(fn: p.Function): Boolean = fn.receiver.exists { recv =>
      fn.modifyAll[p.Expr] {
        case ivk @ p.Expr.Invoke(p.Type.FnRef(name), _, Some(_), _, _) if closureNames(name) =>
          ivk.copy(receiver = None)
        case expr => expr
      }.collectFirst_[p.Term] { case p.Term.Select(root, _, _) if root == recv.named => true }
        .isDefined
    }
    val needing = doUntilNotEq(closures.filter(usesDirectly).map(_.name).toSet) { (_, needs) =>
      needs ++ closures.filter(fn => forwards(fn).exists(needs)).map(_.name)
    }._2
    val (lifted, dropped) = closures.partition(fn => needing(fn.name))
    val liftedNames       = lifted.map(_.name).toSet
    val droppedNames      = dropped.map(_.name).toSet
    def fix(fn: p.Function): p.Function = {
      val base =
        if (droppedNames(fn.name)) fn.copy(decl = fn.decl.copy(receiver = None))
        else if (liftedNames(fn.name))
          fn.copy(decl = fn.decl.copy(receiver = None, termCaptures = fn.receiver.toList ::: fn.termCaptures))
        else fn
      base.modifyAll[p.Expr] {
        case ivk @ p.Expr.Invoke(p.Type.FnRef(name), _, Some(_), _, _) if droppedNames(name) =>
          ivk.copy(receiver = None)
        case ivk @ p.Expr.Invoke(p.Type.FnRef(name), _, Some(recv), args, _) if liftedNames(name) =>
          ivk.copy(receiver = None, args = recv :: args)
        case expr => expr
      }
    }
    program.copy(entry = program.entry.map(fix(_)), functions = program.functions.map(fix(_)))
  }

  // the steps after this one find functions by name
  private def separateOverloads(program: p.Program): Result[p.Program] = {
    val overloads = program.functions.map(_.signature).distinct.groupBy(_.name).filter(_._2.sizeIs > 1)
    val names = overloads.values
      .flatMap(_.zipWithIndex.map((sig, i) => sig -> p.Sym(sig.name.fqn.init :+ s"${sig.name.last}#$i")))
      .toMap
    def callee(ivk: p.Expr.Invoke): Option[List[p.Signature]] =
      for {
        name <- ivk.calleeSym
        sigs <- overloads.get(name)
      } yield selectedBy(ivk)(name, sigs)
    val unclear = (program.entry.toList ::: program.functions)
      .flatMap(_.collectWhere[p.Expr] {
        case ivk: p.Expr.Invoke if callee(ivk).exists(_.sizeIs != 1) =>
          val candidates = overloads(ivk.calleeName).map(_.repr).mkString("; ")
          s"Cannot tell which overload ${ivk.repr} calls, it has $candidates"
      })
      .distinct
    def separate(fn: p.Function): p.Function =
      fn.copy(decl = fn.decl.copy(name = names.getOrElse(fn.signature, fn.name))).modifyAll[p.Expr] {
        case ivk: p.Expr.Invoke =>
          callee(ivk).flatMap(_.headOption).fold(ivk)(sig => ivk.copy(callee = p.Type.FnRef(names(sig))))
        case expr => expr
      }
    if (unclear.nonEmpty) unclear.mkString("\n").fail
    else program.copy(entry = program.entry.map(separate(_)), functions = program.functions.map(separate(_))).success
  }

  def wireCaptures(program: p.Program, includeModules: Boolean = true): Result[p.Program] = program.entry match {
    case None => "compiler optimisation removed the program entry".fail
    case Some(entry) =>
      val fnByName: Map[p.Sym, p.Function] = (entry :: program.functions).map(fn => fn.name -> fn).toMap
      lazy val callGraph: Map[p.Sym, List[p.Sym]] =
        fnByName.view
          .mapValues(_.collectWhere[p.Expr] { case p.Expr.Invoke(p.Type.FnRef(name), _, _, _, _) => name })
          .toMap
      def computeTransitiveModuleCaps(): Map[p.Sym, List[p.Arg]] = {
        @tailrec def fixpoint(current: Map[p.Sym, List[p.Arg]]): Map[p.Sym, List[p.Arg]] = {
          val next = current.map { case (sym, caps) =>
            val inherited = callGraph(sym).flatMap(callee => current.getOrElse(callee, Nil))
            sym -> (caps ::: inherited).distinctBy(_.named.tpe)
          }
          if (next == current) current else fixpoint(next)
        }
        fixpoint(fnByName.view.mapValues(_.moduleCaptures).toMap)
      }
      def declaredNames(fn: p.Function): Set[p.Named] =
        (fn.receiver.toList ::: fn.args).map(_.named).toSet ++ fn
          .collectWhere[p.Stmt] {
            case p.Stmt.Var(named, _, _)                => named :: Nil
            case p.Stmt.ForRange(induction = induction) => induction :: Nil
            case p.Stmt.Try(_, handlers, _)             => handlers.flatMap(_.binder)
          }
          .flatten
      def computeTransitiveTermCaps(): Map[p.Sym, List[p.Arg]] = {
        val declared = fnByName.view.mapValues(declaredNames(_)).toMap
        @tailrec def fixpoint(current: Map[p.Sym, List[p.Arg]]): Map[p.Sym, List[p.Arg]] = {
          val next = current.map { case (sym, caps) =>
            if (sym == entry.name) sym -> caps
            else {
              val inherited = callGraph(sym).flatMap(callee => current.getOrElse(callee, Nil))
              val extra     = inherited.filterNot(cap => declared(sym)(cap.named)).distinctBy(_.named)
              sym -> (caps ::: extra.filterNot(cap => caps.exists(_.named == cap.named)))
            }
          }
          if (next == current) current else fixpoint(next)
        }
        fixpoint(fnByName.view.mapValues(_.termCaptures).toMap)
      }
      val transitive   = if (includeModules) computeTransitiveModuleCaps() else Map.empty[p.Sym, List[p.Arg]]
      val termCaps     = computeTransitiveTermCaps()
      val entryAllCaps = transitive.getOrElse(entry.name, entry.moduleCaptures)
      val newEntry     = entry.copy(decl = entry.decl.copy(moduleCaptures = entryAllCaps))
      val entryCapByTpe: Map[p.Type, p.Named] =
        (newEntry.moduleCaptures ++ newEntry.termCaptures).map(arg => arg.named.tpe -> arg.named).toMap

      // a body forwards its own captures to its callees, so each function declares the transitive set
      def updateFnCaps(fn: p.Function): p.Function = {
        val moduleCaps = if (includeModules) transitive.getOrElse(fn.name, fn.moduleCaptures) else fn.moduleCaptures
        val termCaps0  = termCaps.getOrElse(fn.name, fn.termCaptures)
        if (moduleCaps == fn.moduleCaptures && termCaps0 == fn.termCaptures) fn
        else fn.copy(decl = fn.decl.copy(moduleCaptures = moduleCaps, termCaptures = termCaps0))
      }

      val updatedFns                              = newEntry :: program.functions.map(updateFnCaps(_))
      val updatedFnByName: Map[p.Sym, p.Function] = updatedFns.map(fn => fn.name -> fn).toMap

      def patchFn(fn: p.Function): p.Function = {
        val ownCapByTpe: Map[p.Type, p.Named] =
          (fn.moduleCaptures ++ fn.termCaptures).map(arg => arg.named.tpe -> arg.named).toMap
        val inScope = declaredNames(fn) ++ (fn.moduleCaptures ++ fn.termCaptures).map(_.named)
        def patchIvk(ivk: p.Expr.Invoke): p.Expr.Invoke = (ivk.callee match {
          case p.Type.FnRef(name) => updatedFnByName.get(name)
          case _                  => None
        }) match {
          case None    => ivk
          case Some(c) =>
            // captures are a leading prefix, and an earlier pass may have added ones the callee no longer has
            val existing = math.max(0, ivk.args.size - c.args.size)
            val modules  = if (includeModules) c.moduleCaptures else Nil
            if (modules.size + c.termCaptures.size == existing) ivk
            else {
              val prefix = ivk.args.take(existing)
              val actual = ivk.args.drop(existing)
              def lookup(arg: p.Arg): p.Term = {
                val tpe = arg.named.tpe
                selectTerm(
                  Nil,
                  if (inScope(arg.named)) arg.named
                  else ownCapByTpe.get(tpe).orElse(entryCapByTpe.get(tpe)).getOrElse(arg.named)
                )
              }
              val terms =
                if (prefix.size >= c.termCaptures.size) prefix.takeRight(c.termCaptures.size)
                else c.termCaptures.map(lookup(_))
              ivk.copy(args = modules.map(lookup(_)) ::: terms ::: actual)
            }
        }
        fn.modifyAll[p.Expr] {
          case ivk: p.Expr.Invoke => patchIvk(ivk)
          case x                  => x
        }
      }
      program
        .copy(
          entry = Some(patchFn(newEntry)),
          functions = updatedFns.tail.map(patchFn(_))
        )
        .success
  }

  // the launch reads the field, so a private one has to belong to the launching object or its companion
  private def isFixedField(using q: Quoted)(owner: q.Term, name: String): Boolean = {
    val declaring = owner.tpe.typeSymbol
    val field     = declaring.fieldMember(name)
    val flags     = field.flags
    val reachable = !flags.is(q.Flags.Private) ||
      Retyper.ownersList(q.Symbol.spliceOwner).exists(s => s == declaring || s == declaring.companionClass)
    !field.isNoSymbol && reachable && !flags.is(q.Flags.Mutable) && !flags.is(q.Flags.Lazy)
  }

  private def lambdaEntry(
      region: p.Function,
      functions: List[p.Function]
  ): Result[(p.Function, List[p.Function])] =
    region.collectWhere[p.Type] { case p.Type.FnRef(name) => name }.distinct match {
      case name :: Nil =>
        functions.filter(_.name == name) match {
          case lambda :: Nil =>
            (
              lambda.copy(
                decl = lambda.decl.copy(affinity = p.Function.Affinity.Offload),
                visibility = p.Function.Visibility.Exported,
                convention = p.CallConvention.OffloadEntry
              ),
              functions.filterNot(_.name == name)
            ).success
          case other => s"callable `${name.repr}` has ${other.size} definitions".fail
        }
      case other => s"expected the expression to be a single lambda, it references ${other.map(_.repr)}".fail
    }

  def compileExpr(using
      q: Quoted
  )(
      sink: Log,
      expr: Expr[Any],
      mirrors: MirrorTables,
      options: CompileOptions,
      callable: Boolean = false
  ): Result[
    (                             //
        List[(p.Named, q.Term)],  //
        Map[p.Sym, p.Sym],        //
        List[(String, p.Program)] //
    )
  ] = {
    val targets = options.targetNames
    compileExprFor(sink, expr, mirrors, options, callable, targets.head).flatMap {
      case (captures, monoMap, program, imported) =>
        val others =
          if (!imported) targets.tail.map(_ -> program.success)
          else
            targets.tail.map(target =>
              target -> compileExprFor(sink, expr, mirrors, options, callable, target).map(_._3)
            )
        others
          .traverse((target, result) => result.map(target -> _))
          .map(rest => (captures, monoMap, (targets.head -> program) :: rest))
    }
  }

  private def compileExprFor(using
      q: Quoted
  )(
      sink: Log,
      expr: Expr[Any],
      mirrors: MirrorTables,
      options: CompileOptions,
      callable: Boolean,
      target: String
  ): Result[
    (                            //
        List[(p.Named, q.Term)], //
        Map[p.Sym, p.Sym],       //
        p.Program,               //
        Boolean                  //
    )
  ] = for {
    log <- sink.subLog("Expr compiler").success
    term     = expr.asTerm
    pos      = term.pos
    exprName = s"${pos.sourceFile.name}:${pos.startLine}-${pos.endLine}"
    _        = log.info(s"Expr name: `$exprName`")
    _ = q.collectTree(term) {
      case cd: q.ClassDef => List(q.markMacroClass(cd))
      case _              => Nil
    }

    (captures, wit) <- RefOutliner.outline(log, term, RefOutliner.enclosingRefs(RefOutliner.localCallees(term)))
    (capturedNameSeq, captureScopeSeq) = captures.foldLeft(
      (Vector.empty[(p.Named, q.Ref)], Vector.empty[(q.Symbol, p.Expr)])
    ) { case ((names, scope), (_, ref, value -> tpe)) =>
      value match {
        case Some(x) => (names, scope :+ (ref.symbol -> x))
        case None =>
          val base = ref match {
            case s @ q.Select(_, _) => s"_capture_${s.show}_${s.pos.startLine}_"
            case i @ q.Ident(_)     => s"_capture_${i.name}_${i.pos.startLine}_"
          }
          val taken = names.count((n, _) => n.symbol.startsWith(base))
          val named = p.Named(if (taken == 0) base else s"$base$taken", tpe)
          (names :+ (named -> ref), scope :+ (ref.symbol -> p.Expr.Alias(p.Term.Select(named, Nil, tpe))))
      }
    }
    capturedNames = capturedNameSeq.toList
    captureScope  = captureScopeSeq.toList

    (exprStmts, exprTpe, exprDeps, exprThisCls) <- compileTerm(
      log,
      term = term,
      root = q.Symbol.spliceOwner,
      scope = captureScope.toMap,
      tpeArgs = Nil, // TODO the owner's type variables
      names = Map.empty
    )

    exprFn = p.Function(
      decl = p.FunctionDecl(
        name = p.Sym(exprName),
        tpeVars = Nil,
        receiver = None,
        args = Nil,
        moduleCaptures = deriveModuleStructCaptures(exprDeps).map(p.Arg(_)),
        termCaptures = (capturedNames.map(_._1) ++
          exprThisCls.map((_, tpe) => p.Named("this", tpe))).map(p.Arg(_)),
        rtn = exprTpe,
        affinity = p.Function.Affinity.Offload
      ),
      body = exprStmts,
      visibility = p.Function.Visibility.Exported,
      fpMode = p.Function.FpMode.Relaxed,
      convention = p.CallConvention.OffloadEntry
    )

    symbolToMacroDefinedDefDefs = q
      .collectTree[(q.Symbol, q.DefDef)](term) {
        case dd: q.DefDef =>
          val sym = dd.symbol
          sym.tree match {
            case q.DefDef(_, _, _, None) => (sym -> dd) :: Nil
            case _                       => Nil
          }
        case _ => Nil
      }
      .toMap

    _ = log.info("Expr Fn", exprFn.repr)
    _ = log.info("symbolToMacroDefinedDefDefs", symbolToMacroDefinedDefDefs.map((k, v) => s"$k => ${v.show}").toList*)
    _ = log.info(
      "External captures",
      capturedNames.map { (n, r) =>
        val sym = r.symbol
        s"$r(symbol=$sym, ${sym.pos}) ~> ${n.repr}"
      }*
    )
    _ = log.info(
      "Scope replacements",
      captureScope.map((sym, term) => s"$sym => ${term.repr}")*
    )
    _ = log.info(
      s"Expr dependent methods (${exprDeps.functions.size})",
      exprDeps.functions.values.map(_.map(_.repr).toString).toList*
    )
    _ = log.info(
      s"Expr dependent structs (${exprDeps.classes.size})",
      exprDeps.classes.values.map(_.map(_.repr).toString).toList*
    )
    _ = log.info(
      s"Expr resolved functions (${exprDeps.resolvedFunctions.size})",
      exprDeps.resolvedFunctions.map(_.repr)*
    )

    declaredClasses = {
      val direct = exprDeps.classes.keys.toList
      val nested = direct.flatMap(c =>
        Try(q.collectTree[q.Symbol](c.tree) {
          case cd: q.ClassDef =>
            val sym = cd.symbol
            if (sym != c) List(sym) else Nil
          case _ => Nil
        }).getOrElse(Nil)
      )
      (direct ++ nested).distinct
    }
    known = (declaredClasses ++ Dispatch.compilationUnit).distinct
    virtualOf = (method: q.Symbol, ivks: Set[p.Expr.Invoke]) => {
      val receivers  = ivks.flatMap(_.receiver.flatMap(r => Retyper.referent(r.tpe)))
      val candidates = Dispatch.classesOf(method, known)
      Option.when(!receivers.exists(mirrors.structDefs.contains(_)) && Dispatch.isVirtual(method, candidates))(
        (method, candidates, receivers)
      )
    }
    virtualCalls = exprDeps.functions.toList.flatMap(virtualOf.tupled)
    virtualInstances <- genericInstancesOf(virtualCalls, known)
    candidateClasses = virtualCalls.flatMap(_._2.map(_._1))
    implClasses      = virtualCalls.flatMap(_._2.view.map(_._2.maybeOwner).filter(_.isClassDef))
    allClassSymbols  = (declaredClasses ++ candidateClasses ++ implClasses).distinct
    depsWithOverrides = exprDeps.functions.flatMap { (sym, ivks) =>
      val symOwner = sym.maybeOwner
      val overridesFromHierarchy = allClassSymbols.view
        .filter(c =>
          !symOwner.isNoSymbol && c.isClassDef &&
            Try(c.typeRef.baseClasses.contains(symOwner)).getOrElse(false)
        )
        .flatMap { c =>
          val viaOverridingSymbol = sym.overridingSymbol(c) match {
            case s if !s.isNoSymbol && s.isDefDef => Some(s)
            case _                                => None
          }
          val viaBodyWalk = Try(c.tree).toOption.collect { case cd: q.ClassDef => cd }.flatMap { cd =>
            cd.body.collectFirst { case dd: q.DefDef if dd.name == sym.name => dd.symbol }
          }
          viaOverridingSymbol.orElse(viaBodyWalk).toList
        }
        .map(_.tree)
        .collect { case x: q.DefDef => x.symbol }
        .filter(_ != sym)
        .toList
      (sym -> ivks) :: overridesFromHierarchy.map(_ -> ivks)
    }

    // anonymous classes share one fullName, so IR names are made unique by symbol identity
    syntheticOverrideNames: Map[q.Symbol, p.Sym] = {
      val anonClassSymbols = allClassSymbols.filter(c => c.fullName.contains("$$anon"))
      anonClassSymbols.flatMap { c =>
        val classSyntheticName = s"${c.fullName}_${System.identityHashCode(c).toHexString}"
        Try(c.tree).toOption.collect { case cd: q.ClassDef => cd }.toList.flatMap { cd =>
          cd.body.collect { case dd: q.DefDef =>
            dd.symbol -> p.Sym(s"$classSyntheticName.${dd.name}")
          }
        }
      }.toMap
    }

    abstractDefs = exprDeps.functions
      .flatMap { (sym, ivks) =>
        allClassSymbols.view
          .map(sym.overridingSymbol(_))
          .filter(s => s.isDefDef)
          .map(_.tree)
          .collect { case x: q.DefDef => x }
          .filter(_.symbol.flags.is(q.Flags.Deferred))
          .toList
      }
      .toList
      .distinctBy(_.symbol)

    abstractFnsWithAssertBody <- abstractDefs.traverse(deriveSignature(_).map { sig =>
      val fn = p.Function(
        decl = p.FunctionDecl(
          name = sig.name,
          tpeVars = sig.tpeVars,
          receiver = sig.receiver.map(p.Named("this", _)).map(p.Arg(_)),
          args = sig.args.zipWithIndex.map((t, i) => p.Arg(p.Named(s"arg$i", t))),
          moduleCaptures = sig.moduleCaptures.zipWithIndex.map((t, i) => p.Arg(p.Named(s"arg$i", t))),
          termCaptures = sig.termCaptures.zipWithIndex.map((t, i) => p.Arg(p.Named(s"arg$i", t))),
          rtn = sig.rtn,
          affinity = p.Function.Affinity.Offload
        ),
        body = p.Stmt.Return(p.Expr.Alias(p.Term.Poison(sig.rtn))) :: Nil,
        visibility = p.Function.Visibility.Exported,
        fpMode = p.Function.FpMode.Relaxed,
        convention = p.CallConvention.RegularCall
      )
      log.info("Abstract (trait function)", sig.repr)
      fn
    })

    exprDeps <- exprDeps
      .copy(
        functions = depsWithOverrides,
        classes = exprDeps.classes ++ (candidateClasses ++ implClasses)
          .filterNot(exprDeps.classes.contains(_))
          .distinct
          .map(c => c -> Set[p.Type.Struct](p.Type.Struct(structName0(c), Nil)))
      )
      .success

    // a mirror method's receiver is the mirrored class, so struct types are replaced before its callees compile
    (rootFn, rootDependentFns, rootDependentStructs, rootDependentModuleSymbols, rootResolvedFns) <-
      compileAndReplaceStructDependencies(log, exprFn, exprDeps)(mirrors.structDefs)

    (allRootDependentFns, transitiveStructs, allRootDependentModuleSymbols, imported, reached) <-
      compileAllDependencies(
        log,
        rootDependentFns,
        symbolToMacroDefinedDefDefs,
        rootResolvedFns,
        syntheticOverrideNames,
        rootFn :: Nil,
        options,
        target,
        captureScope.toMap,
        (method, ivks) =>
          if (Dispatch.isLibrary(method.maybeOwner)) Nil
          else virtualOf(method, ivks).toList.flatMap(_._2.map(_._2)).filterNot(_ == method)
      )(mirrors.functions, mirrors.structDefs)

    transitiveCalls = reached.toList
      .filterNot((m, _) => Dispatch.isLibrary(m.maybeOwner) || virtualCalls.exists(_._1 == m))
      .flatMap(virtualOf.tupled)
    transitiveInstances <- genericInstancesOf(transitiveCalls, known)
    instances = virtualInstances ++ transitiveInstances
    dispatchCalls = (virtualCalls ::: transitiveCalls).map { (method, targets, receivers) =>
      Dispatch.VirtualCall(
        p.Sym(method.fullName),
        receivers,
        targets.map { (cls, impl) =>
          val name  = structName0(cls)
          val owner = structName0(impl.maybeOwner)
          Devirtualise.DispatchTarget(
            name,
            syntheticOverrideNames.getOrElse(impl, p.Sym(impl.fullName)),
            implReceiver = Option.when(owner != name)(owner),
            instances = instances.getOrElse((method, cls), Map.empty)
          )
        }
      )
    }
    definedStructs = (rootDependentStructs ++ transitiveStructs).map(_.name)
    candidateStructs <- transitiveCalls
      .flatMap(_._2.map(_._1))
      .distinct
      .filterNot(c => definedStructs.contains(structName0(c)))
      .traverse(structDef0(_))
    allRootDependentStructs = transitiveStructs ++ candidateStructs

    _ = log.info("A ", rootDependentFns.map(x => x.toString).toList*)

    _ = log.info("This instance", exprThisCls.map((cls, tpe) => s"${cls.symbol} ~> ${tpe.repr}").toList*)

    captureNameToModuleRefTable = (rootDependentModuleSymbols ++ allRootDependentModuleSymbols).map { symbol =>
      // `q.Ref.apply` roots an object local to the scope at `this` even where it is not path dependent, and that root
      // does not typecheck at the splice site
      def removeThisFromRef(t: q.Symbol): q.Ref = {
        val companion = t.companionModule
        q.Ref(companion) match {
          case select @ q.Select(root @ q.This(_), _) if companion.maybeOwner.flags.is(q.Flags.Module) =>
            removeThisFromRef(root.symbol).select(select.symbol)
          case x => x
        }
      }
      symbol.fullName.replace('.', '_') -> removeThisFromRef(symbol)
    }.toMap ++ exprThisCls.map((clsDef, _) => "this" -> q.This(clsDef.symbol)).toMap

    (entryFn, programFns) <-
      if (!callable) (rootFn, abstractFnsWithAssertBody ::: allRootDependentFns ::: rootResolvedFns).success
      else lambdaEntry(rootFn, abstractFnsWithAssertBody ::: allRootDependentFns ::: rootResolvedFns)

    testedRoots = (entryFn :: programFns)
      .flatMap(_.collectWhere[p.Expr] {
        case p.Expr.Invoke(p.Type.FnRef(callee), _, Some(recv), _, _)
            if Devirtualise.testedBy(callee).isDefined && Retyper.referent(recv.tpe).isDefined =>
          callee -> Retyper.referent(recv.tpe).get
      })
      .distinct
    testUniverse = (allClassSymbols ++ Dispatch.compilationUnit).distinct
    testClasses <- testedRoots.traverse { (callee, root) =>
      testUniverse
        .find(structName0(_) == root)
        .map(sym => (callee, root, Dispatch.concreteBelow(sym, Dispatch.compilationUnit)))
        .failIfEmpty(s"Cannot resolve the classes of `${root.repr}` for a runtime type test")
    }
    testCalls = testClasses.map { (callee, root, classes) =>
      Dispatch.VirtualCall(callee, Set(root), classes.map(c => Devirtualise.DispatchTarget(structName0(c), callee)))
    }
    dispatchTags  = Dispatch.tagsOf(dispatchCalls ++ testCalls)
    dispatchTable = Dispatch.table(dispatchCalls, dispatchTags)
    typeTests = testClasses.groupMap(_._1)(_._3).map { (callee, classes) =>
      val tested = Devirtualise.testedBy(callee).get
      val all    = classes.flatten.distinct
      callee -> Devirtualise.TypeTest(
        all.map(c => structName0(c) -> dispatchTags(structName0(c))).toMap,
        all.filter(Dispatch.namesOf(_).contains(tested)).map(c => dispatchTags(structName0(c)))
      )
    }

    unopt <- separateOverloads(
      liftClosureReceivers(
        Devirtualise(dispatchTable, typeTests)(
          p.Program(
            Some(entryFn),
            IntrinsicTable.dedupe(programFns),
            Dispatch.decorate(
              (rootDependentStructs ++ allRootDependentStructs).toList.distinct,
              dispatchCalls ++ testCalls,
              dispatchTags
            ),
            metadata = Dispatch.tagMetadata(dispatchTags)
          ),
          log
        ),
        q.isLocal
      )
    )
    candidatesWithoutDef = dispatchTags.keys.filterNot(unopt.defs.map(_.name).toSet).toList
    _ <-
      if (candidatesWithoutDef.isEmpty) ().success
      else
        s"Devirtualisation candidates without a struct definition: ${candidatesWithoutDef.map(_.repr).mkString(", ")}".fail
    _ = log.info(
      s"Program compiled (unpot), structures = ${unopt.defs.size}, functions = ${unopt.functions.size}"
    )

    unoptLog <- log.subLog("Unopt").success
    _ = unoptLog.info(s"Structures = ${unopt.defs.size}", unopt.defs.map(_.repr)*)
    _ = unoptLog.info(s"Functions  = ${unopt.functions.size}", unopt.functions.map(_.repr)*)
    _ = unoptLog.info("Entry", unopt.entry.fold("<none>")(_.repr))

    unoptVerification <- Verify(unopt, unoptLog, verifyFunction = false).success
    _ = logVerifier(unoptLog, unoptVerification)
    _ <- failIfVerificationErrors("Unopt", unoptVerification)

    optPassLog = log.subLog("Opt Passes")

    unoptWired <- wireCaptures(unopt, includeModules = false)
    specialised = scala.Function.chain(
      // specialising a generic body can make its calls intrinsic, such as `==` on a type variable bound to `Int`
      List[ProgramPass](printPass(Intrinsify), printPass(Specialisation), printPass(Intrinsify))
        .map(p => p(_, optPassLog))
    )(unoptWired)
    objects = ObjectFields(specialised)((field, tpe) =>
      (callable || tpe.isNumeric) &&
        captureNameToModuleRefTable.get(field.owner.symbol).exists(isFixedField(_, field.name))
    )
    measured         <- ArrayLengths(objects.program)
    specialisedTerms <- wireCaptures(measured.program, includeModules = false)
    specialisedWired <- wireCaptures(DeadArgElimination(specialisedTerms, optPassLog))
    inlined          <- wireCaptures(printPass(CallableInline)(specialisedWired, optPassLog), includeModules = false)
    (monomorphicToPolymorphicSym, mono) <- MonoStruct(inlined, log).success
    _ <- Devirtualise.oversizedCasts(mono) match {
      case Nil    => ().success
      case errors => s"Cannot dispatch on a receiver held by value: ${errors.mkString("; ")}".fail
    }
    writable = monomorphicToPolymorphicSym.collect { case (m, poly) if q.isWritable(poly) => m }.toSet
    referenced <- CellReferences(mono, writable).fold(_.fail, _.success)
    opt = scala.Function.chain(
      List[ProgramPass](ArithmeticGuard, PartialEval(), DeadArgElimination).map(p => p(_, optPassLog))
    )(referenced)

    opt <- wireCaptures(opt)

    optLog = log.subLog("Opt")
    optVerification <- Verify(opt, optLog, verifyFunction = true).success

    _ = optLog.info(s"Structures = ${opt.defs.size}", opt.defs.map(_.repr)*)
    _ = optLog.info(s"Functions  = ${opt.functions.size}", opt.functions.map(_.repr)*)
    _ = optLog.info("Entry", opt.entry.fold("<none>")(_.repr))

    _ = logVerifier(optLog, optVerification)
    _ <- failIfVerificationErrors("Opt", optVerification)

    capturedFields = objects.captured.map((named, field) =>
      named -> q.Select.unique(captureNameToModuleRefTable(field.owner.symbol), field.name)
    )
    capturedValues = (capturedNames ::: capturedFields).toMap
    capturedLengths = measured.captured.map((length, array) =>
      length -> q.Select.unique(capturedValues(array), "length")
    )
    capturedNameTable = (capturedNames ::: capturedFields ::: capturedLengths)
      .map((name, ref) => name.symbol -> (name.tpe, ref))
      .toMap
    finalEntry <- opt.entry.failIfEmpty("compiler optimisation removed the program entry")
    captured <- (finalEntry.moduleCaptures ++ finalEntry.termCaptures).traverse { n =>
      capturedNameTable.get(n.named.symbol) match {
        case None => (n -> captureNameToModuleRefTable(n.named.symbol)).success
        case Some((_, ref)) if q.isHostSequence(ref.tpe) && !copiedFromHost(ref.tpe, mirrors.structDefs) =>
          s"`${n.named.symbol}` is a ${ref.tpe.widen.show} built on the host, and a region can only use one it builds itself; capture an array instead".fail
        case Some((tpe, ref)) if tpe.kind == n.named.tpe.kind => (n -> ref).success
        case Some((tpe, ref)) =>
          s"Unexpected type conversion, capture was ${tpe.repr} for $ref but function expected ${n.repr}".fail
      }
    }

    _ = log.info(
      "Final captures",
      captured.map((name, ref) => s"${name.repr} <== ${ref.symbol}: ${ref.tpe.widenTermRefByName.show}")*
    )
    _ = log.info(
      "Final name references (monomorphic -> polymorphic)",
      monomorphicToPolymorphicSym.map((m, p) => s"$m => $p").toList*
    )

  } yield (
    captured.map((arg, term) => arg.named -> term),
    monomorphicToPolymorphicSym,
    opt,
    imported
  )

}
