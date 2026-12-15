package polyregion.ast

import cats.syntax.all.*
import polyregion.ast.Traversal.*
import polyregion.ast.PolyAST as p
import polyregion.ast.pass.*

import scala.annotation.tailrec
import scala.util.Try

object ProgramLinker {

  case class CallSignature(
      name: p.Sym,
      tpeArgs: List[p.Type],
      receiver: Option[p.Type],
      args: List[p.Type],
      rtn: p.Type
  )

  case class CallMatch(
      types: Map[String, p.Type],
      callables: Map[Int, p.Sym],
      environments: Map[Int, p.Type] = Map.empty
  )

  enum ImplementationResult {
    case Direct
    case TrailingOutput(index: Int)
  }

  case class ImplementationMatch(
      types: Map[String, p.Type],
      callables: Map[String, Int],
      result: ImplementationResult,
      systemArguments: Int
  )

  case class ImplementationResolution(
      publicDeclaration: p.FunctionDecl,
      call: CallMatch,
      implementation: p.Function,
      abi: ImplementationMatch
  )

  private def collisionClosure(
      functionGroups: Map[p.Sym, List[p.Function]],
      definitionGroups: Map[p.Sym, List[p.StructDef]],
      stableFunctions: Set[p.Sym],
      stableDefinitions: Set[p.Sym]
  ): (Set[p.Sym], Set[p.Sym]) = {
    val localFunctions = functionGroups.collect {
      case (name, values) if !values.forall(_ == values.head) => name
    }.toSet
    val localDefinitions = definitionGroups.collect {
      case (name, values) if !values.forall(_ == values.head) => name
    }.toSet

    val definitionCandidates = definitionGroups.collect {
      case (name, definitions) if definitions.size >= 2 && !stableDefinitions(name) => name -> definitions
    }
    val functionCandidates = functionGroups.collect {
      case (name, functions) if functions.size >= 2 && !stableFunctions(name) => name -> functions
    }
    def index[A](owners: Map[p.Sym, List[A]])(targets: A => List[p.Sym]): Map[p.Sym, Set[p.Sym]] =
      owners.toList
        .flatMap { case (owner, values) => values.flatMap(targets).map(_ -> owner) }
        .groupMap(_._1)(_._2)
        .view
        .mapValues(_.toSet)
        .toMap

    val definitionsDependingOn =
      index(definitionCandidates)(_.collectAll[p.Type].collect { case p.Type.Struct(target, _) => target })
    val functionsDependingOnDefinition =
      index(functionCandidates)(_.collectAll[p.Type].collect { case p.Type.Struct(target, _) => target })
    val functionsDependingOnFunction =
      index(functionCandidates)(_.collectAll[p.Type].collect { case p.Type.FnRef(target) => target })

    @SuppressWarnings(Array("bonsai:identical-cases"))
    enum Collision {
      case Function(name: p.Sym)
      case Definition(name: p.Sym)
    }
    @tailrec
    def close(
        functions: Set[p.Sym],
        definitions: Set[p.Sym],
        pending: List[Collision]
    ): (Set[p.Sym], Set[p.Sym]) = pending match {
      case Nil => (functions, definitions)
      case Collision.Function(name) :: rest =>
        val next = functionsDependingOnFunction.getOrElse(name, Set.empty).filterNot(functions)
        close(functions ++ next, definitions, next.toList.map(Collision.Function(_)) ::: rest)
      case Collision.Definition(name) :: rest =>
        val nextFunctions   = functionsDependingOnDefinition.getOrElse(name, Set.empty).filterNot(functions)
        val nextDefinitions = definitionsDependingOn.getOrElse(name, Set.empty).filterNot(definitions)
        close(
          functions ++ nextFunctions,
          definitions ++ nextDefinitions,
          nextDefinitions.toList.map(Collision.Definition(_)) ::: nextFunctions.toList.map(
            Collision.Function(_)
          ) ::: rest
        )
    }
    close(
      localFunctions,
      localDefinitions,
      localFunctions.toList.map(Collision.Function(_)) ::: localDefinitions.toList.map(Collision.Definition(_))
    )
  }

  private def containsType(tpe: p.Type, variables: Set[String]): Boolean = tpe match {
    case p.Type.Var(name, _)         => variables(name)
    case p.Type.Struct(_, args)      => args.exists(containsType(_, variables))
    case p.Type.Ptr(component, _)    => containsType(component, variables)
    case p.Type.Arr(component, _, _) => containsType(component, variables)
    case p.Type.Exec(tpeVars, args, rtn) =>
      val unshadowed = variables -- tpeVars.map(_.name)
      args.exists(containsType(_, unshadowed)) || containsType(rtn, unshadowed)
    case _ => false
  }

  private case class TypePair(expected: p.Type, actual: p.Type, path: String)

  // `reported` is newest first
  private case class TypeMatch(
      bindable: Set[String],
      reconcileAliases: Boolean = false,
      bindings: Map[String, p.Type] = Map.empty,
      reported: List[String] = Nil
  ) {
    def errors: List[String] = reported.reverse.distinct

    private def report(error: String): TypeMatch                         = copy(reported = error :: reported)
    private def reportUnless(matches: Boolean)(error: String): TypeMatch = if (matches) this else report(error)

    def bind(name: String, actual: p.Type, path: String, binding: Set[String] = Set.empty): TypeMatch =
      bindings.get(name) match {
        case None                                 => copy(bindings = bindings + (name -> actual))
        case Some(existing) if existing == actual => this
        case Some(existing) if binding(name) =>
          report(s"$path conflicts for `$name`: cyclic binding through $existing and $actual")
        case Some(existing) if !reconcileAliases =>
          copy(reported = TypeMatch(Set.empty, reported = reported).unify(TypePair(existing, actual, path)).reported)
        case Some(existing) => unify(TypePair(existing, actual, path), binding = binding + name)
      }

    def unifyAll(pairs: List[TypePair]): TypeMatch = pairs.foldLeft(this)(_.unify(_))

    def unify(
        pair: TypePair,
        localVariables: Map[String, String] = Map.empty,
        actualBoundVariables: Set[String] = Set.empty,
        binding: Set[String] = Set.empty
    ): TypeMatch = {
      val TypePair(expected, actual, path) = pair
      def unifyEach(
          matched: TypeMatch,
          es: List[p.Type],
          as: List[p.Type],
          count: String,
          element: String,
          locals: Map[String, String],
          bound: Set[String]
      ): TypeMatch =
        es.zip(as)
          .zipWithIndex
          .foldLeft(
            matched.reportUnless(es.size == as.size)(
              s"$path $count count differs: expected ${es.size}, got ${as.size}"
            )
          ) { case (unified, ((e, a), index)) =>
            unified.unify(TypePair(e, a, s"$path $element $index"), locals, bound, binding)
          }

      (expected, actual) match {
        case (p.Type.Var(name, _), p.Type.Var(actualName, _)) if localVariables.contains(name) =>
          val expectedName = localVariables(name)
          reportUnless(expectedName == actualName)(
            s"$path callable type variable differs: expected `$expectedName`, got `$actualName`"
          )
        case (p.Type.Var(name, _), _) if localVariables.contains(name) =>
          report(s"$path callable type variable `${localVariables(name)}` is not preserved by $actual")
        case (p.Type.Var(name, _), candidate) if bindable(name) =>
          if (containsType(candidate, actualBoundVariables))
            report(s"$path cannot bind `$name` to a type containing a callable-local type variable")
          else bind(name, candidate, path, binding)
        case (p.Type.Ptr(ec, es), p.Type.Ptr(ac, as)) =>
          reportUnless(es == as)(s"$path pointer space differs: expected $es, got $as")
            .unify(TypePair(ec, ac, s"$path pointee"), localVariables, actualBoundVariables, binding)
        case (p.Type.Arr(ec, en, es), p.Type.Arr(ac, an, as)) =>
          reportUnless(en == an)(s"$path array length differs: expected $en, got $an")
            .reportUnless(es == as)(s"$path array space differs: expected $es, got $as")
            .unify(TypePair(ec, ac, s"$path element"), localVariables, actualBoundVariables, binding)
        case (p.Type.Struct(en, ea), p.Type.Struct(an, aa)) =>
          val named = reportUnless(en == an)(s"$path struct differs: expected $en, got $an")
          unifyEach(named, ea, aa, "struct type-argument", "type argument", localVariables, actualBoundVariables)
        case (p.Type.Exec(etv, eargs, eret), p.Type.Exec(atv, aargs, aret)) =>
          val nestedVariables = localVariables ++ etv.map(_.name).zip(atv.map(_.name))
          val nestedActual    = actualBoundVariables ++ atv.map(_.name)
          val parameters = reportUnless(etv.size == atv.size)(
            s"$path callable type-parameter count differs: expected ${etv.size}, got ${atv.size}"
          )
          unifyEach(parameters, eargs, aargs, "callable argument", "callable argument", nestedVariables, nestedActual)
            .unify(TypePair(eret, aret, s"$path callable return"), nestedVariables, nestedActual, binding)
        case _ => reportUnless(expected == actual)(s"$path type differs: expected $expected, got $actual")
      }
    }
  }

  private case class CallableUse(
      expected: p.Type.Exec,
      actual: p.Type.FnRef | p.Type.Struct,
      path: String,
      argument: Option[Int]
  )

  private case class ResolvedCallable(argument: Option[Int], name: p.Sym, environment: Option[p.Type.Struct])

  private def receivesEnvironment(candidate: p.FunctionDecl, environment: p.Type.Struct): Boolean =
    candidate.receiver.exists(_.named.tpe match {
      case p.Type.Ptr(component, _) => component == environment
      case other                    => other == environment
    })

  private def resolveCallable(
      callerDecls: List[p.FunctionDecl]
  )(matched: TypeMatch, use: CallableUse): (TypeMatch, Either[List[String], ResolvedCallable]) = {
    val CallableUse(expected, actual, path, argument) = use
    val (name, environment, declared) = actual match {
      case struct: p.Type.Struct => (struct.name, Some(struct), callerDecls.filter(receivesEnvironment(_, struct)))
      case p.Type.FnRef(name)    => (name, None, callerDecls.filter(_.name == name))
    }
    val callableName = name.fqn.mkString(".")
    val attempts = declared.sortBy(_.signatureKey).map { candidate =>
      val unsupported = List(
        Option.when(expected.tpeVars.nonEmpty)(
          s"$path generic callable declarations are not supported yet: ${expected.tpeVars.mkString(", ")}"
        ),
        Option.when(candidate.tpeVars.nonEmpty)(s"$path callable `$callableName` is still generic"),
        Option.when(
          (environment.isEmpty && candidate.receiver.nonEmpty) ||
            candidate.moduleCaptures.nonEmpty || candidate.termCaptures.nonEmpty
        )(s"$path callable `$callableName` has an unsupported receiver or explicit captures")
      ).flatten
      val invalid    = candidate.validate.map(error => s"$path callable `$callableName`: $error")
      val candidates = p.Type.Exec(candidate.tpeVars, candidate.args.map(_.named.tpe), candidate.rtn)
      val unified    = matched.copy(reported = Nil).unify(TypePair(expected, candidates, path))
      (candidate, unified, (invalid ::: unsupported ::: unified.errors).distinct)
    }
    attempts.collect { case (candidate, unified, Nil) => candidate -> unified } match {
      case List((candidate, unified)) =>
        unified.copy(reported = matched.reported) -> Right(ResolvedCallable(argument, candidate.name, environment))
      case Nil if attempts.isEmpty =>
        matched -> Left(List(s"$path references callable `$callableName` without a declaration"))
      case Nil =>
        matched -> Left(
          s"$path has no matching declaration for callable `$callableName`" :: attempts.flatMap(_._3).distinct
        )
      case several =>
        matched -> Left(List(s"$path has ${several.size} matching declarations for callable `$callableName`"))
    }
  }

  def matchCall(
      decl: p.FunctionDecl,
      signature: ProgramLinker.CallSignature,
      callerDecls: List[p.FunctionDecl],
      matchResult: Boolean = true
  ): Either[List[String], CallMatch] = {
    val binderErrors =
      signature.tpeArgs.zipWithIndex.flatMap((tpe, index) =>
        validateCallableBinders(tpe, s"signature type argument $index")
      ) :::
        signature.receiver.toList.flatMap(validateCallableBinders(_, "signature receiver")) :::
        signature.args.zipWithIndex.flatMap((tpe, index) =>
          validateCallableBinders(tpe, s"signature argument $index")
        ) :::
        validateCallableBinders(signature.rtn, "signature return")
    val shapeErrors = List(
      Option.when(decl.name != signature.name)(
        s"symbol differs: expected ${decl.name.fqn.mkString(".")}, got ${signature.name.fqn.mkString(".")}"
      ),
      Option.when(signature.tpeArgs.nonEmpty && signature.tpeArgs.size != decl.tpeVars.size)(
        s"type-argument count differs: expected ${decl.tpeVars.size}, got ${signature.tpeArgs.size}"
      ),
      Option.when(decl.moduleCaptures.nonEmpty || decl.termCaptures.nonEmpty)(
        "public declarations with explicit captures cannot be called directly"
      ),
      Option.when(decl.receiver.isDefined != signature.receiver.isDefined)("receiver presence differs"),
      Option.when(decl.args.size != signature.args.size)(
        s"argument count differs: expected ${decl.args.size}, got ${signature.args.size}"
      )
    ).flatten

    val receiver = decl.receiver.zip(signature.receiver).map { (expected, actual) =>
      TypePair(expected.named.tpe, actual, "receiver") -> None
    }
    val arguments = decl.args.zip(signature.args).zipWithIndex.map { case ((expected, actual), index) =>
      TypePair(expected.named.tpe, actual, s"argument $index `${expected.named.symbol}`") -> Some(index)
    }
    val returned = Option.when(matchResult)(TypePair(decl.rtn, signature.rtn, "return") -> None)
    val (callables, values) = (receiver.toList ::: arguments ::: returned.toList).partitionMap {
      case (TypePair(expected: p.Type.Exec, actual: p.Type.FnRef, path), index) =>
        Left(CallableUse(expected, actual, path, index))
      case (TypePair(expected: p.Type.Exec, actual: p.Type.Struct, path), index) =>
        Left(CallableUse(expected, actual, path, index))
      case (pair, _) => Right(pair)
    }
    val explicitTypes = decl.tpeVars
      .zip(signature.tpeArgs)
      .foldLeft(TypeMatch(decl.tpeVars.map(_.name).toSet, reconcileAliases = true)) {
        case (matched, (variable, actual)) =>
          matched.bind(variable.name, actual, s"type argument `${variable.name}`")
      }
    val (matched, resolutions) =
      callables.mapAccumulate(explicitTypes.unifyAll(values))(resolveCallable(callerDecls)(_, _))
    val (callableErrors, resolved) = resolutions.separate
    val (unresolvedTypes, concrete) = decl.tpeVars.partitionMap { variable =>
      val name = variable.name
      matched.bindings.get(name) match {
        case None => Left(s"declaration type variable `$name` is not bound by the signature")
        case Some(tpe) =>
          Binders.resolve(tpe, matched.bindings) match {
            case Left(reason) => Left(s"declaration type variable `$name` is not concrete: $reason")
            case Right(value) => Right(name -> value)
          }
      }
    }
    val errors =
      (decl.validate ::: binderErrors ::: shapeErrors ::: callableErrors.flatten ::: matched.errors ::: unresolvedTypes).distinct
    Either.cond(
      errors.isEmpty,
      CallMatch(
        concrete.toMap,
        resolved.collect { case ResolvedCallable(Some(index), name, _) => index -> name }.toMap,
        resolved.collect { case ResolvedCallable(Some(index), _, Some(environment)) => index -> environment }.toMap
      ),
      errors
    )
  }

  def matchImplementation(
      implementation: p.FunctionDecl,
      publicDecl: p.FunctionDecl
  ): Either[List[String], ImplementationMatch] = {
    def paired(expected: List[p.Arg], actual: List[p.Arg], path: String): List[(p.Arg, p.Arg, String)] =
      expected.zip(actual).zipWithIndex.map { case ((e, a), index) => (e, a, s"$path $index") }
    def countErrors(expected: List[p.Arg], actual: List[p.Arg], path: String): List[String] =
      Option
        .when(expected.size != actual.size)(s"$path count differs: expected ${expected.size}, got ${actual.size}")
        .toList

    val captures =
      implementation.receiver
        .zip(publicDecl.receiver)
        .map((expected, actual) => (expected, actual, "receiver"))
        .toList :::
        paired(implementation.moduleCaptures, publicDecl.moduleCaptures, "module capture") :::
        paired(implementation.termCaptures, publicDecl.termCaptures, "term capture")
    val captureErrors =
      countErrors(implementation.moduleCaptures, publicDecl.moduleCaptures, "module capture") :::
        countErrors(implementation.termCaptures, publicDecl.termCaptures, "term capture") :::
        captures.collect {
          case (expected, actual, path) if expected.boundary != actual.boundary =>
            s"$path boundary differs: expected ${actual.boundary}, got ${expected.boundary}"
        }

    val (system, comparable) = implementation.args.splitAt(
      if (implementation.args.headOption.exists(_.named.symbol == "#context")) 1 else 0
    )
    val systemArguments = system.size
    val shapeErrors = List(
      Option.when(publicDecl.affinity != implementation.affinity)(
        s"affinity differs: expected ${publicDecl.affinity}, got ${implementation.affinity}"
      ),
      Option.when(implementation.receiver.isDefined != publicDecl.receiver.isDefined)("receiver presence differs"),
      Option.when(system.exists(_.named.tpe != p.Spec.ContextType))("context system argument has the wrong type")
    ).flatten
    val trailing = comparable.lastOption.filter(_ =>
      comparable.size == publicDecl.args.size + 1 &&
        implementation.rtn == p.Type.Unit0 &&
        publicDecl.rtn != p.Type.Unit0
    )
    val result = trailing.fold(ImplementationResult.Direct)(_ =>
      ImplementationResult.TrailingOutput(systemArguments + publicDecl.args.size)
    )
    val (returned, resultErrors) = trailing match {
      case Some(output) =>
        val expectedBoundary = p.Arg.Boundary(p.Arg.Access.Write, p.Arg.Extent.Elements(p.Arg.SizeExpr.Const(1)))
        val boundaryErrors = Option
          .when(!output.boundary.contains(expectedBoundary))(
            s"trailing result boundary differs: expected $expectedBoundary, got ${output.boundary}"
          )
          .toList
        output.named.tpe match {
          case p.Type.Ptr(comp, p.Type.Space.Global) =>
            Some(TypePair(comp, publicDecl.rtn, "trailing result pointee")) -> boundaryErrors
          case p.Type.Ptr(_, space) => None -> (s"trailing result pointer is not global: $space" :: boundaryErrors)
          case other                => None -> (s"trailing result is not a pointer: $other" :: boundaryErrors)
        }
      case None if comparable.size == publicDecl.args.size =>
        Some(TypePair(implementation.rtn, publicDecl.rtn, "return")) -> Nil
      case None =>
        None -> List(
          s"argument/result shape differs: public has ${publicDecl.args.size} arguments and returns ${publicDecl.rtn}; " +
            s"implementation has ${comparable.size} public arguments and returns ${implementation.rtn}"
        )
    }
    val ordinary  = comparable.take(publicDecl.args.size)
    val arguments = paired(ordinary, publicDecl.args, "argument")
    val argumentErrors = Option
      .when(ordinary.size != publicDecl.args.size)(
        s"argument count differs: expected ${publicDecl.args.size}, got ${ordinary.size}"
      )
      .toList ::: arguments.flatMap { (expected, actual, path) =>
      val expectedBoundary = LinkRewrites.shiftBoundary(actual.boundary, systemArguments)
      Option.when(expected.boundary != expectedBoundary)(
        s"$path boundary differs: expected $expectedBoundary, got ${expected.boundary}"
      )
    }

    def typesOf(pairs: List[(p.Arg, p.Arg, String)]): List[TypePair] =
      pairs.map((expected, actual, path) => TypePair(expected.named.tpe, actual.named.tpe, path))
    val matched = TypeMatch(implementation.tpeVars.map(_.name).toSet)
      .unifyAll(typesOf(captures) ::: returned.toList ::: typesOf(arguments))
    val unbound = implementation.tpeVars.map(_.name).filterNot(matched.bindings.contains(_)).map { name =>
      s"implementation type variable `$name` is not bound by the public declaration"
    }
    val callables = arguments.zipWithIndex.collect {
      case (
            (p.Arg(p.Named(_, p.Type.Var(name, _), _), _, _), p.Arg(p.Named(_, p.Type.Exec(_, _, _), _), _, _), _),
            index
          ) =>
        name -> index
    }.toMap
    val errors = (publicDecl.validate.map(error => s"public declaration: $error") :::
      implementation.validate.map(error => s"implementation declaration: $error") :::
      shapeErrors ::: captureErrors ::: resultErrors ::: argumentErrors ::: matched.errors ::: unbound).distinct
    Either.cond(
      errors.isEmpty,
      ImplementationMatch(matched.bindings, callables, result, systemArguments),
      errors
    )
  }

  case class Rejection(errors: List[String], unfit: Option[String] = None)

  def resolve(
      pkg: p.Package,
      signature: ProgramLinker.CallSignature,
      callerDecls: List[p.FunctionDecl],
      capabilities: Set[String],
      typeSizes: Map[p.Type, Int]
  ): Either[List[String], ImplementationResolution] =
    resolution(pkg, signature, callerDecls, capabilities, typeSizes).left.map(_.errors)

  def resolution(
      pkg: p.Package,
      signature: ProgramLinker.CallSignature,
      callerDecls: List[p.FunctionDecl],
      capabilities: Set[String],
      typeSizes: Map[p.Type, Int],
      matchResult: Boolean = true
  ): Either[Rejection, ImplementationResolution] =
    matchDeclaration(pkg, signature, callerDecls, matchResult).flatMap { (decl, callMatch) =>
      selectImplementation(pkg, decl, callMatch, capabilities, typeSizes)
    }

  @SuppressWarnings(Array("bonsai:complexity"))
  private def matchDeclaration(
      pkg: p.Package,
      signature: ProgramLinker.CallSignature,
      callerDecls: List[p.FunctionDecl],
      matchResult: Boolean
  ): Either[Rejection, (p.FunctionDecl, CallMatch)] = {
    val decls              = pkg.interface.declarations.filter(_.name == signature.name)
    val declarationMatches = decls.map(decl => decl -> matchCall(decl, signature, callerDecls, matchResult))
    declarationMatches.collect { case (decl, Right(result)) => decl -> result } match {
      case _ if decls.isEmpty =>
        Left(Rejection(List(s"no public declaration `${signature.name.fqn.mkString(".")}`")))
      case List(result) => Right(result)
      case Nil =>
        Left(
          Rejection(
            "no matching public declaration" :: declarationMatches.flatMap { case (candidate, result) =>
              result.left.toOption.toList.flatten.map(error => s"`${candidate.toString}`: $error")
            }
          )
        )
      case matches =>
        Left(
          Rejection(
            List(s"ambiguous public declaration `${signature.name.fqn.mkString(".")}`: ${matches.size} matches")
          )
        )
    }
  }

  private case class ImplementationAttempt(
      implementation: p.Function,
      matched: Option[ImplementationMatch],
      errors: List[String],
      misses: List[(p.Type, Int, Int)],
      fits: Boolean
  )

  @SuppressWarnings(Array("bonsai:complexity", "scalafix:DisableSyntax.var"))
  private def selectImplementation(
      pkg: p.Package,
      decl: p.FunctionDecl,
      callMatch: CallMatch,
      capabilities: Set[String],
      typeSizes: Map[p.Type, Int]
  ): Either[Rejection, ImplementationResolution] = {
    def implementationKey(function: p.Function) = (
      function.signatureKey,
      function.requiredCapabilities.sorted.mkString("\u0000")
    )
    val implementations = pkg.program.functions.filter(_.implements.contains(decl.name)).sortBy(implementationKey(_))
    if (implementations.isEmpty)
      Left(Rejection(List(s"no implementations for `${decl.name.fqn.mkString(".")}`")))
    else {
      def attempt(implementation: p.Function): ImplementationAttempt = {
        val errors = List.newBuilder[String]
        val misses = List.newBuilder[(p.Type, Int, Int)]
        var fits   = true
        def reject(error: String): Unit = {
          errors += error
          fits = false
        }
        implementation.requiredCapabilities.distinct.sorted.filterNot(capabilities).foreach { capability =>
          errors += s"requires capability `$capability`"
        }
        val implementationMatch = matchImplementation(implementation.decl, decl)
        implementationMatch.left.foreach(_.foreach(reject(_)))
        implementationMatch.foreach { result =>
          val constraints = implementation.tpeVars.flatMap(variable => variable.exactSizeInBytes.map(variable -> _))
          val constrained = constraints.map(_._1.name)
          val sizeable    = result.types.keySet -- result.callables.keySet
          if (constrained.distinct.size != constrained.size)
            reject("type-size constraints must be distinct")
          if (constrained.nonEmpty && constrained.toSet != sizeable)
            reject(s"type-size constraints must cover `${sizeable.toList.sorted.mkString(", ")}`")
          constraints.sortBy(_._1.name).foreach { case (variable, requiredSize) =>
            if (requiredSize <= 0)
              reject(s"type-size constraint for `${variable.name}` must be positive")
            result.types.get(variable.name) match {
              case None => reject(s"type-size constraint references unbound variable `${variable.name}`")
              case Some(bound) =>
                Binders.resolve(bound, callMatch.types) match {
                  case Left(reason) => reject(s"cannot resolve `${variable.name}`: $reason")
                  case Right(tpe) =>
                    typeSizes.get(tpe) match {
                      case None => reject(s"has no layout for `${tpe.repr}`")
                      case Some(actual) if actual != requiredSize =>
                        errors += s"requires `${variable.name}` size $requiredSize, got $actual for `${tpe.repr}`"
                        misses += ((tpe, actual, requiredSize))
                      case _ => ()
                    }
                }
            }
          }
        }
        ImplementationAttempt(
          implementation,
          implementationMatch.toOption,
          errors.result().distinct,
          misses.result(),
          fits
        )
      }

      val (unqualified, matches) = implementations.map(attempt(_)).partitionMap {
        case ImplementationAttempt(implementation, Some(abi), Nil, _, _) => Right(implementation -> abi)
        case failed                                                      => Left(failed)
      }
      val specialised = matches.filter(_._1.tpeVars.exists(_.exactSizeInBytes.nonEmpty))
      val candidates  = if (specialised.nonEmpty) specialised else matches
      candidates match {
        case List((implementation, abi)) =>
          Right(ImplementationResolution(decl, callMatch, implementation, abi))
        case Nil =>
          val rejected = unqualified.flatMap { a =>
            val name = a.implementation.name.fqn.mkString(".")
            a.errors.map(error => s"`$name`: $error")
          }
          val sizeMisses = for {
            a    <- unqualified if a.implementation.requiredCapabilities.forall(capabilities)
            miss <- a.misses
          } yield miss
          val unfit = Option.when(unqualified.forall(_.fits))(sizeMisses match {
            case Nil => "capability not satisfied"
            case misses =>
              misses
                .groupBy((tpe, actual, _) => (tpe, actual))
                .toList
                .sortBy { case ((tpe, actual), _) => (tpe.repr, actual) }
                .map { case ((tpe, actual), required) =>
                  s"no implementation fits `${tpe.repr}` of $actual bytes (sizes: ${required.map(_._3).distinct.sorted.mkString(", ")})"
                }
                .mkString("; ")
          })
          Left(
            Rejection(s"no compatible implementation for `${decl.name.fqn.mkString(".")}`" :: rejected, unfit)
          )
        case values =>
          Left(
            Rejection(
              List(
                s"ambiguous implementations for `${decl.name.fqn.mkString(".")}`: ${values
                    .map(_._1.name.fqn.mkString("."))
                    .mkString(", ")}"
              )
            )
          )
      }
    }
  }

  private def implementationClosure(
      pkg: p.Package,
      resolution: ImplementationResolution,
      callerFns: List[p.Function],
      omitCallableArguments: Boolean = true
  ): Either[List[String], List[p.Function]] = {
    val errors = List.newBuilder[String]
    val callableVariables = resolution.abi.callables.flatMap { case (name, index) =>
      resolution.call.callables.get(index).map(name -> _)
    }
    val environmentVariables = resolution.abi.callables.flatMap { case (name, index) =>
      resolution.call.environments.get(index).map(name -> _)
    }
    val implementationVariables = resolution.abi.types.map { case (name, tpe) =>
      val bound = environmentVariables
        .get(name)
        .orElse(callableVariables.get(name).map(p.Type.FnRef(_)))
        .getOrElse(Binders.substitute(tpe, resolution.call.types))
      name -> bound
    }
    val statelessCallables = resolution.call.callables -- resolution.call.environments.keySet
    def bindCallees(function: p.Function, shadowed: Set[String]) = function.modifyAll[p.Expr] {
      case invoke @ p.Expr.Invoke(p.Type.Var(name, _), _, receiver, _, _)
          if callableVariables.contains(name) && !shadowed(name) =>
        invoke.copy(
          callee = p.Type.FnRef(callableVariables(name)),
          receiver = receiver.filter(_ => environmentVariables.contains(name))
        )
      case expression => expression
    }
    val candidates = pkg.program.functions ::: callerFns
    val byName     = candidates.groupBy(_.name)
    byName.foreach { case (name, functions) =>
      if (!functions.forall(_ == functions.head))
        errors += s"function `${name.repr}` conflicts between package and caller"
    }
    val selectedCount = pkg.program.functions.count(_.decl == resolution.implementation.decl)
    if (selectedCount != 1)
      errors += (if (selectedCount == 0) "resolved implementation is absent"
                 else "resolved implementation is ambiguous")
    callableVariables.values.foreach { name =>
      if (!byName.contains(name)) errors += s"resolved callable `${name.repr}` is absent"
    }
    val roots = callableVariables.values.toList :+ resolution.implementation.name
    // Substitution exposes concrete consumer callables as FnRefs, so the ordinary dependency walk closes over
    // precisely the required caller functions without retaining unrelated consumer code.
    val out = List.newBuilder[p.Function]
    val closed = Closure.order(roots) { name =>
      byName.get(name).flatMap(_.headOption) match {
        case None =>
          errors += s"function `${name.repr}` is absent"
          Nil
        case Some(original) =>
          val isSelectedImplementation = original.decl == resolution.implementation.decl
          val bound =
            bindCallees(original, if (isSelectedImplementation) Set.empty else original.tpeVars.map(_.name).toSet)
          val withoutCallables =
            if (!isSelectedImplementation || !omitCallableArguments) bound
            else {
              val replacements = original.args.zipWithIndex.flatMap {
                case (argument, index)
                    if index >= resolution.abi.systemArguments &&
                      statelessCallables.contains(index - resolution.abi.systemArguments) =>
                  statelessCallables
                    .get(index - resolution.abi.systemArguments)
                    .map(argument.named.symbol -> p.Type.FnRef(_))
                case _ => None
              }.toMap
              bound.visitAll[p.Term] {
                case select @ p.Term.Select(root, steps, _) if replacements.contains(root.symbol) && steps.nonEmpty =>
                  errors += s"callable placeholder `${select.root.symbol}` is projected as a runtime value"
                case _ => ()
              }
              bound
                .modifyAll[p.Expr] {
                  case p.Expr.RefTo(p.Term.Select(root, Nil, _), None, _, space, _)
                      if replacements.contains(root.symbol) =>
                    p.Expr.Alias(p.Term.Poison(p.Type.Ptr(replacements(root.symbol), space)))
                  case expression => expression
                }
                .modifyAll[p.Term] {
                  case p.Term.Select(root, Nil, _) if replacements.contains(root.symbol) =>
                    p.Term.Poison(replacements(root.symbol))
                  case term => term
                }
                .copy(
                  decl = original.decl.copy(args = original.args.zipWithIndex.collect {
                    case (argument, index)
                        if index < resolution.abi.systemArguments ||
                          !statelessCallables.contains(index - resolution.abi.systemArguments) =>
                      argument
                  }),
                  implements = None,
                  requiredCapabilities = Nil
                )
            }
          val substitutions =
            if (isSelectedImplementation) implementationVariables
            else implementationVariables -- withoutCallables.tpeVars.map(_.name)
          val function = withoutCallables.modifyAll[p.Type](Binders.substitute(_, substitutions))
          out += function
          function.collectWhere[p.Type] { case p.Type.FnRef(target) => target }
      }
    }
    val closedNames = closed.toSet
    callableVariables.values.foreach { name =>
      if (!closedNames(name)) errors += s"resolved callable `${name.repr}` is unreachable"
    }
    val distinct = errors.result().distinct
    Either.cond(distinct.isEmpty, out.result(), distinct)
  }

  private def resolvedStructClosure(
      pkg: p.Package,
      functions: List[p.Function],
      callerDefs: List[p.StructDef]
  ): Either[List[String], List[p.StructDef]] = {
    val errors            = List.newBuilder[String]
    val out               = List.newBuilder[p.StructDef]
    val definitionsByName = (pkg.program.defs ::: callerDefs).groupBy(_.name)
    @annotation.tailrec
    def loop(frontier: List[p.Type.Struct], reached: Set[p.Sym]): Unit = frontier match {
      case Nil => ()
      case applied :: rest =>
        val matches = definitionsByName.getOrElse(applied.name, Nil)
        matches.headOption match {
          case None =>
            errors += s"struct definition `${applied.name.repr}` is absent"
            loop(rest, reached + applied.name)
          case Some(definition) =>
            if (matches.exists(_ != definition))
              errors += s"struct definition `${applied.name.repr}` conflicts between package and caller"
            if (definition.tpeVars.size != applied.args.size)
              errors +=
                s"struct `${applied.name.repr}` type-argument count differs: expected ${definition.tpeVars.size}, got ${applied.args.size}"
            if (reached(applied.name)) loop(rest, reached)
            else {
              definition.validate.foreach(error => errors += s"struct definition `${applied.name.repr}`: $error")
              out += definition
              val nested = definition.collectWhere[p.Type] { case value: p.Type.Struct => value }
              loop(nested ::: rest, reached + applied.name)
            }
        }
    }
    val roots = functions.collectWhere[p.Type] { case value: p.Type.Struct => value }
    loop(roots, Set.empty)
    val distinct = errors.result().distinct
    Either.cond(distinct.isEmpty, out.result(), distinct)
  }

  private def materializeEntry(
      name: String,
      resolution: ImplementationResolution,
      typeSizes: Map[p.Type, Int]
  ): Either[List[String], p.Function] = {
    val errors         = List.newBuilder[String]
    val publicDecl     = resolution.publicDeclaration
    val publicArgs     = publicDecl.args.toVector
    val implementation = resolution.implementation.decl
    val concreteTypes = publicArgs.zipWithIndex.map { (arg, index) =>
      resolution.call.environments.getOrElse(index, Binders.substitute(arg.named.tpe, resolution.call.types))
    }
    val omitted                               = resolution.call.callables.keySet -- resolution.call.environments.keySet
    def select(named: p.Named): p.Term.Select = p.Term.Select(named, Nil, named.tpe)
    def spec(op: p.Spec): p.Expr              = p.Expr.SpecOp(op)
    def intr(op: p.Intr): p.Expr              = p.Expr.IntrOp(op)
    def let(named: p.Named, expr: p.Expr): p.Stmt = p.Stmt.Var(named, Some(expr))
    def effect(name: String, op: p.Spec): p.Stmt =
      p.Stmt.Var(p.Named(name, p.Type.Unit0), Some(spec(op)), isMutable = true)

    val concreteResult = Binders.substitute(publicDecl.rtn, resolution.call.types)
    val returnsValue   = concreteResult != p.Type.Unit0
    val result         = Option.when(returnsValue)(p.Named("result", p.Type.Ptr(concreteResult, p.Type.Space.Global)))

    val contextType = p.Spec.ContextType
    val context     = p.Named("#context", contextType)
    val remoteTpe   = p.Type.Ptr(p.Type.IntU8, p.Type.Space.Global)
    val sourceArgs: List[(Int, p.Named)] = publicDecl.args.indices.toList.collect {
      case index if !omitted.contains(index) =>
        val concrete = concreteTypes(index)
        index -> p.Named(
          s"a$index",
          concrete match {
            case p.Type.Ptr(_, _) => concrete
            case _                => p.Type.Ptr(concrete, p.Type.Space.Global)
          }
        )
    }
    val sourceArg = sourceArgs.toMap
    val entryArgs = p.Arg(context) :: sourceArgs.map((_, named) => p.Arg(named)) ::: result.map(p.Arg(_)).toList
    val scalarValues: List[(Int, p.Named)] = sourceArgs.collect {
      case (index, _) if !concreteTypes(index).isPtr => index -> p.Named(s"v$index", concreteTypes(index))
    }
    val scalarValue = scalarValues.toMap
    val scalarLoads = scalarValues.map { (index, named) =>
      let(named, p.Expr.Index(select(sourceArg(index)), p.Term.IntS32Const(0), concreteTypes(index)))
    }

    val temporaryIds = Iterator.from(0)
    def computed(expr: p.Expr): (p.Term, List[p.Stmt]) = {
      val named = p.Named(s"extentTerm${temporaryIds.next()}", p.Type.IntU64)
      (select(named), List(let(named, expr)))
    }
    def combined(lhs: p.Arg.SizeExpr, rhs: p.Arg.SizeExpr)(
        op: (p.Term, p.Term, p.Type) => p.Intr
    ): (p.Term, List[p.Stmt]) = {
      val (lhsValue, lhsStmts) = extent(lhs)
      val (rhsValue, rhsStmts) = extent(rhs)
      val (value, stmts)       = computed(intr(op(lhsValue, rhsValue, p.Type.IntU64)))
      (value, lhsStmts ::: rhsStmts ::: stmts)
    }
    @tailrec
    def extent(expr: p.Arg.SizeExpr): (p.Term, List[p.Stmt]) = expr match {
      case p.Arg.SizeExpr.Param(index) =>
        scalarValue.get(index) match {
          case None =>
            errors += s"extent references unavailable argument $index"
            (p.Term.IntU64Const(0), Nil)
          case Some(value) => computed(p.Expr.Cast(select(value), p.Type.IntU64))
        }
      case p.Arg.SizeExpr.Const(value)  => (p.Term.IntU64Const(value), Nil)
      case p.Arg.SizeExpr.Add(lhs, rhs) => combined(lhs, rhs)(p.Intr.Add(_, _, _))
      case p.Arg.SizeExpr.Mul(lhs, rhs) => combined(lhs, rhs)(p.Intr.Mul(_, _, _))
      case p.Arg.SizeExpr.Min(lhs, rhs) => combined(lhs, rhs)(p.Intr.Min(_, _, _))
      case p.Arg.SizeExpr.Result(bound) => extent(bound)
    }

    case class LaunchStep(
        body: List[p.Stmt],
        downloads: List[p.Stmt],
        allocation: Option[(p.Stmt, List[p.Stmt], p.Stmt)],
        invoke: Option[p.Term]
    )

    def step(index: Int): LaunchStep = concreteTypes(index) match {
      case pointer: p.Type.Ptr =>
        publicArgs(index).boundary match {
          case None =>
            errors += s"pointer argument `${publicArgs(index).named.symbol}` has no boundary"
            LaunchStep(Nil, Nil, None, None)
          case Some(boundary) =>
            val size = boundary.extent match {
              case p.Arg.Extent.Bytes(size)    => size
              case p.Arg.Extent.Elements(size) => size
            }
            val width = boundary.extent match {
              case p.Arg.Extent.Bytes(_) => None
              case p.Arg.Extent.Elements(_) =>
                typeSizes.get(pointer.comp) match {
                  case None =>
                    errors += s"has no layout for `${pointer.comp.repr}`"
                    Some(0L)
                  case Some(width) => Some(width.toLong)
                }
            }
            def scaled(name: String, term: p.Term): (p.Term, List[p.Stmt]) = width match {
              case None => (term, Nil)
              case Some(bytes) =>
                val named = p.Named(name, p.Type.IntU64)
                (select(named), List(let(named, intr(p.Intr.Mul(term, p.Term.IntU64Const(bytes), p.Type.IntU64)))))
            }
            val (bound, extentStmts) = extent(size)
            val (count, countStmts)  = scaled(s"bytes$index", bound)
            size match {
              case p.Arg.SizeExpr.Result(_) =>
                val returned                            = p.Named(s"returned$index", concreteResult)
                val widened                             = p.Named(s"returnedExtent$index", p.Type.IntU64)
                val clamped                             = p.Named(s"returnedBound$index", p.Type.IntU64)
                val (downloadCount, downloadCountStmts) = scaled(s"downloadBytes$index", select(clamped))
                val remote                              = p.Named(s"remote$index", remoteTpe)
                val typed                               = p.Named(s"p$index", pointer)
                val acquire =
                  p.Stmt.Var(remote, Some(spec(p.Spec.RemoteTempAlloc(select(context), count))), isMutable = true)
                val setup = let(typed, p.Expr.Cast(select(remote), pointer)) ::
                  Option
                    .when(boundary.access == p.Arg.Access.Read || boundary.access == p.Arg.Access.ReadWrite)(
                      effect(
                        s"upload$index",
                        p.Spec.RemoteMemcpy(
                          select(context),
                          select(remote),
                          select(sourceArg(index)),
                          count,
                          p.Direction.LocalToRemote
                        )
                      )
                    )
                    .toList
                val cleanup = effect(s"free$index", p.Spec.RemoteFree(select(context), select(remote)))
                LaunchStep(
                  extentStmts ::: countStmts,
                  let(returned, p.Expr.Index(select(result.get), p.Term.IntS32Const(0), concreteResult)) ::
                    let(widened, p.Expr.Cast(select(returned), p.Type.IntU64)) ::
                    let(clamped, intr(p.Intr.Min(select(widened), bound, p.Type.IntU64))) ::
                    downloadCountStmts :::
                    Option
                      .when(boundary.access == p.Arg.Access.Write || boundary.access == p.Arg.Access.ReadWrite)(
                        effect(
                          s"download$index",
                          p.Spec.RemoteMemcpy(
                            select(context),
                            select(sourceArg(index)),
                            select(remote),
                            downloadCount,
                            p.Direction.RemoteToLocal
                          )
                        )
                      )
                      .toList,
                  Some((acquire, setup, cleanup)),
                  Some(select(typed))
                )
              case _ =>
                LaunchStep(
                  extentStmts ::: countStmts ::: List(
                    effect(s"extent$index", p.Spec.RemoteExtent(select(context), select(sourceArg(index)), count))
                  ),
                  Nil,
                  None,
                  Some(select(sourceArg(index)))
                )
            }
        }
      case _ => LaunchStep(Nil, Nil, None, Some(select(scalarValue(index))))
    }

    val steps       = sourceArgs.map((index, _) => step(index))
    val body        = scalarLoads ::: steps.flatMap(_.body)
    val downloads   = steps.flatMap(_.downloads)
    val allocations = steps.flatMap(_.allocation)
    val invokeArgs =
      Option.when(resolution.abi.systemArguments != 0)(select(context)).toList :::
        steps.flatMap(_.invoke) :::
        (resolution.abi.result match {
          case ImplementationResult.TrailingOutput(_) => result.map(select(_)).toList
          case ImplementationResult.Direct            => Nil
        })

    val tpeArgs = List.newBuilder[p.Type]
    implementation.tpeVars.foreach { variable =>
      resolution.abi.types.get(variable.name) match {
        case None =>
          errors += s"implementation type variable `${variable.name}` is not bound"
        case Some(bound) =>
          val publicType = Binders.substitute(bound, resolution.call.types)
          publicType match {
            case p.Type.Exec(_, _, _) =>
              val callable = for {
                index  <- resolution.abi.callables.get(variable.name)
                symbol <- resolution.call.callables.get(index)
              } yield resolution.call.environments.getOrElse(index, p.Type.FnRef(symbol))
              callable match {
                case Some(tpeArg) => tpeArgs += tpeArg
                case None =>
                  errors += s"callable type variable `${variable.name}` has no resolved function"
              }
            case value => tpeArgs += value
          }
      }
    }
    val invokeResult = resolution.abi.result match {
      case ImplementationResult.TrailingOutput(_) => p.Type.Unit0
      case ImplementationResult.Direct            => concreteResult
    }
    val invoke = p.Expr.Invoke(
      p.Type.FnRef(implementation.name),
      tpeArgs.result(),
      None,
      invokeArgs,
      invokeResult
    )
    val invokeBody = (returnsValue, resolution.abi.result) match {
      case (true, ImplementationResult.Direct) =>
        val callResult = p.Named("callResult", concreteResult)
        List(
          p.Stmt.Var(callResult, Some(invoke)),
          p.Stmt.Update(select(result.get), p.Term.IntS32Const(0), select(callResult))
        )
      case _ => List(p.Stmt.Var(p.Named("invoke", invokeResult), Some(invoke), isMutable = true))
    }
    val guarded = allocations.foldRight(invokeBody ::: downloads) { case ((acquire, setup, cleanup), nested) =>
      List(acquire, p.Stmt.Try(setup ::: nested, Nil, List(cleanup)))
    }
    val fullBody = body ::: guarded ::: List(p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const)))

    val distinct = errors.result().distinct
    val declaration = p.FunctionDecl(
      p.Sym(name),
      Nil,
      None,
      entryArgs,
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )
    val entry = p.Function(
      declaration,
      fullBody,
      p.Function.Visibility.Exported,
      p.Function.FpMode.Relaxed,
      p.CallConvention.RegularCall
    )
    Either.cond(distinct.isEmpty, entry, distinct)
  }

  private enum RootLink {
    case Bound(root: p.Sym, program: Try[Either[List[String], p.Program]], implementation: p.Sym)
    case Unfit(root: p.Sym, reason: String)
  }

  private case class RootScope(
      pkg: p.Package,
      callerFns: List[p.Function],
      callerDefs: List[p.StructDef],
      capabilities: Set[String],
      typeSizes: Map[p.Type, Int]
  )

  private def resolveRootCall(
      root: p.Function,
      scope: RootScope
  ): Either[List[String], Either[Rejection, ImplementationResolution]] =
    root.implements.toRight(List(s"consumer root `${root.name.repr}` has no public declaration")).map { declaration =>
      val signature = ProgramLinker.CallSignature(
        declaration,
        root.tpeVars,
        root.receiver.map(_.named.tpe),
        root.args.map(_.named.tpe),
        root.rtn
      )
      resolution(
        scope.pkg,
        signature,
        scope.callerFns.map(_.decl),
        scope.capabilities,
        scope.typeSizes,
        matchResult = root.rtn != p.Type.Nothing
      )
    }

  private def linkRoot(
      root: p.Function,
      scope: RootScope,
      prepare: p.Program => Either[List[String], p.Program]
  ): Either[List[String], RootLink] =
    resolveRootCall(root, scope).flatMap {
      case Left(Rejection(_, Some(reason))) => Right(RootLink.Unfit(root.name, reason))
      case Left(Rejection(errors, None))    => Left(errors)
      case Right(resolution) =>
        for {
          closure     <- implementationClosure(scope.pkg, resolution, scope.callerFns)
          definitions <- resolvedStructClosure(scope.pkg, closure, scope.callerDefs)
          entry       <- materializeEntry(root.name.fqn.mkString("."), resolution, scope.typeSizes)
        } yield RootLink.Bound(
          root.name,
          Try(
            prepare(
              p.Program(
                Some(entry),
                closure,
                definitions,
                metadata = resolution.call.callables.values.toList.distinct.map(callable =>
                  p.MetaEntry(p.Conventions.LinkCallableMeta + callable.fqcn, root.name.fqcn)
                )
              )
            )
          ),
          resolution.implementation.name
        )
    }

  private def importRoot(
      root: p.Function,
      signature: CallSignature,
      scope: RootScope
  ): Either[List[String], p.Program] = {
    val target = root.implements.toRight(List(s"consumer root `${root.name.repr}` has no public declaration"))
    target.flatMap { declaration =>
      for {
        _ <- Either.cond(
          signature.name == declaration,
          (),
          List(
            s"logical call signature `${signature.name.repr}` differs from consumer declaration `${declaration.repr}`"
          )
        )
        resolution <- resolve(scope.pkg, signature, scope.callerFns.map(_.decl), scope.capabilities, scope.typeSizes)
        _ <- Either.cond(
          resolution.abi.result == ImplementationResult.Direct,
          (),
          List("logical imports do not support trailing-output implementations")
        )
        closure     <- implementationClosure(scope.pkg, resolution, scope.callerFns, omitCallableArguments = false)
        definitions <- resolvedStructClosure(scope.pkg, closure, scope.callerDefs)
      } yield {
        val implementationName = resolution.implementation.name
        val renamed = closure.map { original =>
          val function = original.modifyAll[p.Type] {
            case p.Type.FnRef(name) if name == implementationName => p.Type.FnRef(root.name)
            case tpe                                              => tpe
          }
          if (function.name != implementationName) function
          else
            function.copy(decl = function.decl.copy(name = root.name, tpeVars = Nil, receiver = root.receiver))
        }
        p.Program(None, renamed, definitions)
      }
    }
  }

  private def missingRemoteLaunchTargets(program: p.Program): List[p.Sym] = {
    val functions     = program.entry.toList ::: program.functions
    val functionNames = functions.map(_.name).toSet
    functions
      .collectWhereOption[p.Expr] {
        case p.Expr.SpecOp(launch: p.Spec.RemoteLaunch) =>
          launch.kernel.tpe match {
            case p.Type.FnRef(name) => Some(name)
            case _                  => None
          }
        case _ => None
      }
      .distinct
      .filterNot(functionNames)
  }

  private def validateRemoteLaunchTargets(program: p.Program): Either[List[String], p.Program] = {
    val functions = program.entry.toList ::: program.functions
    val dynamic = functions.flatMap { function =>
      function.collectWhere[p.Expr] {
        case p.Expr.SpecOp(launch: p.Spec.RemoteLaunch) if !launch.kernel.tpe.isFnRef =>
          val origin = launch.kernel match {
            case p.Term.Select(root, Nil, _) =>
              function
                .collectFirst_[p.Stmt] {
                  case p.Stmt.Var(name, Some(value), _) if name == root =>
                    s"; `${root.repr}` is initialised by `${value.repr}`"
                }
                .getOrElse("")
            case _ => ""
          }
          s"remote launch in `${function.name.fqcn}` has unresolved target `${launch.kernel.repr}` of type `${launch.kernel.tpe.repr}`$origin"
      }
    }
    val missing = missingRemoteLaunchTargets(program)
    val errors  = dynamic ::: missing.map(name => s"remote launch target `${name.fqcn}` has no prepared definition")
    Either.cond(errors.isEmpty, program, errors)
  }

  private def hostOnlyFunctions(program: p.Program): Set[p.Sym] = {
    val functions = (program.entry.toList ::: program.functions).filter(_.affinity == p.Function.Affinity.Host)
    def callees(function: p.Function) =
      function.collectWhere[p.Expr] { case p.Expr.Invoke(p.Type.FnRef(target), _, _, _, _) => target }
    def needsHost(function: p.Function) =
      function.args.headOption.exists(_.named.symbol == "#context") ||
        function
          .collectFirst_[p.Expr] {
            case p.Expr.SpecOp(
                  p.Spec.RemoteLaunch(_, _, _, _, _, _, _, _, _, _, _) | p.Spec.RemoteAlloc(_, _) |
                  p.Spec.RemoteTempAlloc(_, _) | p.Spec.RemoteFree(_, _) | p.Spec.RemoteMemcpy(_, _, _, _, _) |
                  p.Spec.RemoteSync(_)
                ) =>
              true
          }
          .isDefined
    val callers = functions
      .flatMap(function => callees(function).map(_ -> function.name))
      .groupMap(_._1)(_._2)
    @annotation.tailrec
    def loop(frontier: List[p.Sym], reached: Set[p.Sym]): Set[p.Sym] = frontier match {
      case Nil                           => reached
      case name :: rest if reached(name) => loop(rest, reached)
      case name :: rest                  => loop(callers.getOrElse(name, Nil) ::: rest, reached + name)
    }
    loop(functions.filter(needsHost(_)).map(_.name), Set.empty)
  }

  private def validateOffloadHostCalls(program: p.Program): Either[List[String], p.Program] = {
    val hostOnly = hostOnlyFunctions(program)
    val errors = (program.entry.toList ::: program.functions).flatMap { function =>
      if (function.affinity != p.Function.Affinity.Offload) Nil
      else
        function
          .collectWhere[p.Expr] { case p.Expr.Invoke(p.Type.FnRef(target), _, _, _, _) => target }
          .distinct
          .filter(hostOnly)
          .map(target => s"offload function `${function.name.fqcn}` calls host function `${target.fqcn}`")
    }
    Either.cond(errors.isEmpty, program, errors)
  }

  private def propagateHostAffinity(program: p.Program): p.Program = {
    val all    = program.entry.toList ::: program.functions
    val byName = all.groupBy(_.name)
    val host = Closure.reachable(
      all.collect { case function if function.affinity == p.Function.Affinity.Host => function.name }
    ) { name =>
      for {
        function <- byName.getOrElse(name, Nil) if function.convention == p.CallConvention.RegularCall
        target   <- function.collectWhere[p.Expr] { case p.Expr.Invoke(p.Type.FnRef(target), _, _, _, _) => target }
      } yield target
    }
    def promote(function: p.Function): p.Function =
      if (host(function.name) && function.convention == p.CallConvention.RegularCall)
        function.copy(decl = function.decl.copy(affinity = p.Function.Affinity.Host))
      else function
    program.copy(entry = program.entry.map(promote(_)), functions = program.functions.map(promote(_)))
  }

  private def resolveOverloads(program: p.Program, log: Log): p.Program =
    MonoStruct(Specialisation(program, log), log)._2

  private def lowerLinkedProgram(
      logicalAddressing: Boolean,
      stackDepth: Option[Int]
  )(program: p.Program, log: Log): p.Program = {
    val inlined   = stackDepth.fold(OffloadEntryInline())(OffloadEntryInline(_))(program, log)
    val flattened = if (logicalAddressing) inlined else KernelCaptureFlatten(inlined, log)
    DeadStructElimination(DeadFunctionElimination(flattened, log), log)
  }

  private def prepareLinkedProgram(
      program: p.Program,
      stackDepth: Option[Int],
      logicalAddressing: Boolean
  ): Either[List[String], p.Program] = {
    val monomorphic = resolveOverloads(program, PluginEntry.defaultLog)
    val candidates  = program.functions.groupBy(_.name)

    @tailrec
    def closeRemoteTargets(current: p.Program, restored: Set[p.Sym]): Either[List[String], p.Program] = {
      val missing = missingRemoteLaunchTargets(current)
      if (missing.isEmpty) Right(current)
      else {
        val (errors, additions) = missing.partitionMap { name =>
          if (restored(name))
            Left(s"remote launch target `${name.fqcn}` could not be prepared from its source definition")
          else
            candidates.getOrElse(name, Nil).distinct match {
              case function :: Nil => Right(function)
              case Nil             => Left(s"remote launch target `${name.fqcn}` has no source definition")
              case conflicts =>
                Left(s"remote launch target `${name.fqcn}` has ${conflicts.size} source definitions")
            }
        }
        val distinctErrors = errors.distinct
        if (distinctErrors.nonEmpty) Left(distinctErrors)
        else {
          val withTemplates = current.copy(
            functions = current.functions ::: additions,
            defs = (program.defs ::: current.defs).distinctBy(_.name)
          )
          val next = resolveOverloads(withTemplates, PluginEntry.defaultLog)
          closeRemoteTargets(next, restored ++ additions.map(_.name))
        }
      }
    }

    val closed = closeRemoteTargets(monomorphic, Set.empty)
    closed
      .map { program =>
        val reachable = DeadFunctionElimination(program, PluginEntry.defaultLog)
        propagateHostAffinity(reachable)
      }
      .flatMap(validateOffloadHostCalls(_))
      .map(lowerLinkedProgram(logicalAddressing, stackDepth)(_, PluginEntry.defaultLog))
      .flatMap(validateRemoteLaunchTargets(_))
  }

  private def consistentGroups[A](kind: String, items: List[A])(name: A => p.Sym): (List[A], List[String]) = {
    val groups                    = items.groupBy(name).toList.sortBy(_._1.fqn.mkString("."))
    val (consistent, conflicting) = groups.partition((_, values) => values.forall(_ == values.head))
    (
      consistent.map(_._2.head),
      conflicting.map((sym, _) => s"linked consumer program contains conflicting $kind `${sym.repr}`")
    )
  }

  private def mergeLinkedPrograms(programs: List[p.Program]): Either[List[String], p.Program] =
    if (programs.isEmpty) Left(List("consumer program has no package roots"))
    else {
      val errors           = List.newBuilder[String]
      val entryNames       = programs.flatMap(_.entry.map(_.name)).toSet
      val functionGroups   = programs.flatMap(program => program.entry.toList ++ program.functions).groupBy(_.name)
      val definitionGroups = programs.flatMap(_.defs).groupBy(_.name)
      val entryStructs = programs
        .flatMap(_.entry.map(_.decl))
        .collectWhere[p.Type] { case value: p.Type.Struct => value.name }
        .toSet
      val (conflictingFunctions, conflictingDefinitions) =
        collisionClosure(functionGroups, definitionGroups, entryNames, entryStructs)

      entryNames.intersect(conflictingFunctions).foreach(name => errors += s"consumer entry `${name.repr}` conflicts")
      entryStructs
        .intersect(conflictingDefinitions)
        .foreach(name => errors += s"consumer ABI struct `${name.repr}` conflicts")
      val localFunctions   = conflictingFunctions -- entryNames
      val localDefinitions = conflictingDefinitions -- entryStructs

      def localName(index: Int, name: p.Sym): p.Sym = p.Sym("#consumer" :: index.toString :: name.fqn)
      val isolated = programs.zipWithIndex.map { case (program, index) =>
        val allFunctions = program.entry.toList ++ program.functions
        val functionNames = allFunctions.collect {
          case function if localFunctions(function.name) => function.name -> localName(index, function.name)
        }.toMap
        val definitionNames = program.defs.collect {
          case definition if localDefinitions(definition.name) => definition.name -> localName(index, definition.name)
        }.toMap
        val rewriteType = LinkRewrites.renameTypes(functionNames, definitionNames)
        val renames     = functionNames.nonEmpty || definitionNames.nonEmpty
        val functions = allFunctions.map { function =>
          val rewritten = if (renames) function.modifyAll[p.Type](rewriteType) else function
          LinkRewrites.renameFunction(functionNames, rewritten)
        }
        val definitions = program.defs.map { definition =>
          val rewritten = if (renames) definition.modifyAll[p.Type](rewriteType) else definition
          LinkRewrites.renameDefinition(definitionNames, rewritten)
        }
        val callableKeys = functionNames.map { (from, to) =>
          (p.Conventions.LinkCallableMeta + from.fqcn) -> (p.Conventions.LinkCallableMeta + to.fqcn)
        }
        val metadata =
          program.metadata.map(entry => callableKeys.get(entry.key).fold(entry)(key => entry.copy(key = key)))
        p.Program(None, functions, definitions, metadata = metadata)
      }

      val (functions, functionConflicts)     = consistentGroups("function", isolated.flatMap(_.functions))(_.name)
      val (definitions, definitionConflicts) = consistentGroups("struct", isolated.flatMap(_.defs))(_.name)
      errors ++= functionConflicts ++ definitionConflicts
      val metadata = isolated.flatMap(_.metadata).distinctBy(_.key)
      val distinct = errors.result().distinct
      val primaryEntry =
        programs.flatMap(_.entry.map(_.name)).headOption.flatMap(name => functions.find(_.name == name))
      val linked = primaryEntry match {
        case Some(entry) =>
          p.Program(Some(entry), functions.filterNot(_.name == entry.name), definitions, metadata = metadata)
        case None => p.Program(None, functions, definitions, metadata = metadata)
      }
      Either.cond(distinct.isEmpty, linked, distinct)
    }

  private def consumerRoots(request: p.Program.LinkRequest): List[p.Function] =
    request.consumer.functions.filter(function =>
      function.visibility == p.Function.Visibility.Exported && function.implements.nonEmpty
    ) ++ request.consumer.entry.toList.filter(_.implements.nonEmpty)

  private def resolveRoots[A](
      request: p.Program.LinkRequest,
      resolveRoot: (p.Function, RootScope) => Either[List[String], A]
  ): (List[String], List[(p.Function, Either[List[String], A])]) = {
    val groupedTypeSizes = request.typeSizes.groupBy(_.tpe)
    val layoutErrors = groupedTypeSizes.toList
      .flatMap { case (tpe, values) =>
        val sizes = values.map(_.sizeInBytes).distinct
        Option.when(sizes.exists(_ <= 0))(s"layout for `${tpe.repr}` must be positive") ::
          Option.when(sizes.size != 1)(s"layout for `${tpe.repr}` conflicts: ${sizes.sorted.mkString(", ")}") :: Nil
      }
      .flatten
      .distinct
    val roots     = consumerRoots(request)
    val rootNames = roots.map(_.name).toSet
    val callerFns = request.consumer.functions.filterNot(function => rootNames(function.name))
    val packagesByDeclaration =
      request.packages.flatMap(pkg => pkg.interface.declarations.map(_.name -> pkg)).groupBy(_._1)
    val typeSizes    = groupedTypeSizes.view.mapValues(_.head.sizeInBytes).toMap
    val capabilities = request.capabilities.toSet
    val linked = roots.map { root =>
      val target = root.implements.get
      root -> (packagesByDeclaration.getOrElse(target, Nil).map(_._2).distinct match {
        case List(pkg) =>
          resolveRoot(root, RootScope(pkg, callerFns, request.consumer.defs, capabilities, typeSizes))
        case Nil => Left(List(s"no package declares `${target.repr}` for consumer root `${root.name.repr}`"))
        case matches =>
          Left(List(s"${matches.size} packages declare `${target.repr}` for consumer root `${root.name.repr}`"))
      })
    }
    (layoutErrors, linked)
  }

  private def resolveRequest[A](
      request: p.Program.LinkRequest,
      resolveRoot: (p.Function, RootScope) => Either[List[String], A]
  ): Either[List[String], List[A]] = {
    val (layoutErrors, linked) = resolveRoots(request, resolveRoot)
    val errors                 = layoutErrors ::: linked.flatMap(_._2.left.toOption.toList.flatten)
    if (errors.nonEmpty) Left(errors.distinct)
    else Right(linked.flatMap(_._2.toOption))
  }

  def select(request: p.Program.LinkRequest): Either[List[String], p.Program] = {
    val (_, roots) = resolveRoots(
      request,
      (root, scope) => resolveRootCall(root, scope).map(_.map(_.implementation.name))
    )
    val metadata = roots.collect { case (root, Right(Right(implementation))) =>
      p.MetaEntry(p.Conventions.LinkImplementationMeta + root.name.fqcn, implementation.fqcn)
    }
    Right(p.Program(None, Nil, Nil, metadata = metadata))
  }

  def link(request: p.Program.LinkRequest): Either[List[String], p.Program] = {
    val prepare: p.Program => Either[List[String], p.Program] =
      prepareLinkedProgram(_, request.stackDepth, request.logicalAddressing)
    resolveRequest(
      request,
      (root, scope) => linkRoot(root, scope, prepare)
    ).flatMap { roots =>
      val bound = roots.collect { case RootLink.Bound(_, program, _) => program }
      val metadata = roots.map {
        case RootLink.Bound(root, _, implementation) =>
          p.MetaEntry(p.Conventions.LinkImplementationMeta + root.fqcn, implementation.fqcn)
        case RootLink.Unfit(root, reason) => p.MetaEntry(p.Conventions.LinkUnfitMeta + root.fqcn, reason)
      }
      // Package roots are independent imports. Each selected closure is prepared as soon as it is resolved, so
      // specialisation and offload-entry handling never retain unrelated widths in the same expanding AST and only
      // the prepared programs stay live until the merge.
      val linked =
        if (bound.isEmpty && roots.nonEmpty) Right(p.Program(None, Nil, Nil))
        else bound.traverse(_.get).flatMap(mergeLinkedPrograms(_))
      linked.map(program => program.copy(metadata = metadata ::: program.metadata))
    }
  }

  private def validateImportedHostCalls(
      imported: p.Program,
      callers: List[p.Function]
  ): Either[List[String], p.Program] = {
    val callerNames = callers.map(_.name).toSet
    val checked = p.Program(
      None,
      callers ::: imported.functions.filterNot(function => callerNames(function.name)),
      Nil
    )
    validateOffloadHostCalls(propagateHostAffinity(checked)).map(_ => imported)
  }

  def importProgram(
      request: p.Program.LinkRequest,
      signatures: Map[p.Sym, CallSignature]
  ): Either[List[String], p.Program] = {
    val rootNames = consumerRoots(request).map(_.name).toSet
    val callers   = request.consumer.functions.filterNot(function => rootNames(function.name))
    resolveRequest(
      request,
      (root, scope) =>
        signatures
          .get(root.name)
          .toRight(List(s"consumer root `${root.name.repr}` has no logical call signature"))
          .flatMap(signature => importRoot(root, signature, scope))
    ).flatMap(mergeLinkedPrograms(_)).flatMap(validateImportedHostCalls(_, callers))
  }
}
