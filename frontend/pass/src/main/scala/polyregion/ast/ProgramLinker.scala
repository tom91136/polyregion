package polyregion.ast

import cats.syntax.all.*
import polyregion.ast.Traversal.*
import polyregion.ast.{PolyAST as p, given}
import polyregion.ast.pass.*

import scala.collection.mutable
import scala.util.Try

private[polyregion] object ProgramLinker {

  final case class CallSignature(
      name: p.Sym,
      tpeArgs: List[p.Type],
      receiver: Option[p.Type],
      args: List[p.Type],
      rtn: p.Type
  )

  final case class CallMatch(
      types: Map[String, p.Type],
      callables: Map[Int, p.Sym],
      environments: Map[Int, p.Type] = Map.empty
  )

  enum ImplementationResult {
    case Direct
    case TrailingOutput(index: Int)
  }

  final case class ImplementationMatch(
      types: Map[String, p.Type],
      callables: Map[String, Int],
      result: ImplementationResult,
      systemArguments: Int
  )

  final case class ImplementationResolution(
      publicDeclaration: p.FunctionDecl,
      call: CallMatch,
      implementation: p.Function,
      abi: ImplementationMatch
  )

  private def shiftSize(size: p.Arg.SizeExpr, by: Int): p.Arg.SizeExpr = size match {
    case p.Arg.SizeExpr.Param(index)  => p.Arg.SizeExpr.Param(index + by)
    case value: p.Arg.SizeExpr.Const  => value
    case p.Arg.SizeExpr.Add(lhs, rhs) => p.Arg.SizeExpr.Add(shiftSize(lhs, by), shiftSize(rhs, by))
    case p.Arg.SizeExpr.Mul(lhs, rhs) => p.Arg.SizeExpr.Mul(shiftSize(lhs, by), shiftSize(rhs, by))
    case p.Arg.SizeExpr.Min(lhs, rhs) => p.Arg.SizeExpr.Min(shiftSize(lhs, by), shiftSize(rhs, by))
    case p.Arg.SizeExpr.Result(bound) => p.Arg.SizeExpr.Result(shiftSize(bound, by))
  }

  private[ast] def shiftBoundary(boundary: Option[p.Arg.Boundary], by: Int): Option[p.Arg.Boundary] =
    boundary.map { value =>
      val extent = value.extent match {
        case p.Arg.Extent.Elements(size) => p.Arg.Extent.Elements(shiftSize(size, by))
        case p.Arg.Extent.Bytes(size)    => p.Arg.Extent.Bytes(shiftSize(size, by))
      }
      value.copy(extent = extent)
    }

  private[ast] def renameTypes(
      functionNames: Map[p.Sym, p.Sym],
      definitionNames: Map[p.Sym, p.Sym]
  ): p.Type => p.Type = {
    case value @ p.Type.FnRef(name)        => functionNames.get(name).fold(value)(p.Type.FnRef(_))
    case value @ p.Type.Struct(name, args) => definitionNames.get(name).fold(value)(p.Type.Struct(_, args))
    case value                             => value
  }

  private[ast] def renameFunction(names: Map[p.Sym, p.Sym], function: p.Function): p.Function =
    names.get(function.name).fold(function)(name => function.copy(decl = function.decl.copy(name = name)))

  private[ast] def renameDefinition(names: Map[p.Sym, p.Sym], definition: p.StructDef): p.StructDef =
    names.get(definition.name).fold(definition)(name => definition.copy(name = name))

  private[ast] def collisionClosure(
      functionGroups: Map[p.Sym, List[p.Function]],
      definitionGroups: Map[p.Sym, List[p.StructDef]],
      stableFunctions: Set[p.Sym],
      stableDefinitions: Set[p.Sym]
  ): (mutable.Set[p.Sym], mutable.Set[p.Sym]) = {
    val localFunctions = mutable.Set.from(functionGroups.collect {
      case (name, values) if !values.forall(_ == values.head) => name
    })
    val localDefinitions = mutable.Set.from(definitionGroups.collect {
      case (name, values) if !values.forall(_ == values.head) => name
    })

    val definitionCandidates = definitionGroups.collect {
      case (name, definitions) if definitions.size >= 2 && !stableDefinitions(name) => name -> definitions
    }
    val functionCandidates = functionGroups.collect {
      case (name, functions) if functions.size >= 2 && !stableFunctions(name) => name -> functions
    }
    val definitionsDependingOn         = mutable.Map.empty[p.Sym, mutable.Set[p.Sym]]
    val functionsDependingOnDefinition = mutable.Map.empty[p.Sym, mutable.Set[p.Sym]]
    val functionsDependingOnFunction   = mutable.Map.empty[p.Sym, mutable.Set[p.Sym]]
    def dependent(index: mutable.Map[p.Sym, mutable.Set[p.Sym]], target: p.Sym, owner: p.Sym): Unit =
      index.getOrElseUpdate(target, mutable.Set.empty) += owner

    definitionCandidates.foreach { case (name, definitions) =>
      definitions.foreach(_.visitAll[p.Type] {
        case p.Type.Struct(target, _) => dependent(definitionsDependingOn, target, name)
        case _                        => ()
      })
    }
    functionCandidates.foreach { case (name, functions) =>
      functions.foreach(_.visitAll[p.Type] {
        case p.Type.FnRef(target)     => dependent(functionsDependingOnFunction, target, name)
        case p.Type.Struct(target, _) => dependent(functionsDependingOnDefinition, target, name)
        case _                        => ()
      })
    }

    enum Collision {
      case Function(name: p.Sym)
      case Definition(name: p.Sym)
    }
    val pending = mutable.Queue.empty[Collision]
    pending ++= localFunctions.iterator.map(Collision.Function(_))
    pending ++= localDefinitions.iterator.map(Collision.Definition(_))
    while (pending.nonEmpty)
      pending.dequeue() match {
        case Collision.Function(name) =>
          functionsDependingOnFunction
            .get(name)
            .foreach(_.foreach { dependentName =>
              if (localFunctions.add(dependentName)) pending.enqueue(Collision.Function(dependentName))
            })
        case Collision.Definition(name) =>
          definitionsDependingOn
            .get(name)
            .foreach(_.foreach { dependentName =>
              if (localDefinitions.add(dependentName)) pending.enqueue(Collision.Definition(dependentName))
            })
          functionsDependingOnDefinition
            .get(name)
            .foreach(_.foreach { dependentName =>
              if (localFunctions.add(dependentName)) pending.enqueue(Collision.Function(dependentName))
            })
      }
    localFunctions -> localDefinitions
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

  private final class TypeMatcher(bindable: Set[String], reconcileAliases: Boolean = false) {
    private var env                           = Map.empty[String, p.Type]
    private var binding                       = Set.empty[String]
    private val diagnostics                   = List.newBuilder[String]
    private val defaultReport: String => Unit = diagnostics += _

    def bindings: Map[String, p.Type] = env
    def errors: List[String]          = diagnostics.result().distinct

    def bind(name: String, actual: p.Type, path: String, report: String => Unit = defaultReport): Unit =
      env.get(name) match {
        case None                                 => env += name -> actual
        case Some(existing) if existing == actual => ()
        case Some(existing) if binding(name) =>
          report(s"$path conflicts for `$name`: cyclic binding through $existing and $actual")
        case Some(existing) if !reconcileAliases =>
          TypeMatcher(Set.empty).unify(existing, actual, path, report = report)
        case Some(existing) =>
          binding += name
          try unify(existing, actual, path, report = report)
          finally binding -= name
      }

    def unify(
        expected: p.Type,
        actual: p.Type,
        path: String,
        localVariables: Map[String, String] = Map.empty,
        actualBoundVariables: Set[String] = Set.empty,
        report: String => Unit = defaultReport
    ): Unit = {
      def unifyAll(
          es: List[p.Type],
          as: List[p.Type],
          count: String,
          element: String,
          locals: Map[String, String],
          bound: Set[String]
      ): Unit = {
        if (es.size != as.size) report(s"$path $count count differs: expected ${es.size}, got ${as.size}")
        es.zip(as).zipWithIndex.foreach { case ((e, a), index) =>
          unify(e, a, s"$path $element $index", locals, bound, report)
        }
      }

      (expected, actual) match {
        case (p.Type.Var(name, _), p.Type.Var(actualName, _)) if localVariables.contains(name) =>
          val expectedName = localVariables(name)
          if (expectedName != actualName)
            report(s"$path callable type variable differs: expected `$expectedName`, got `$actualName`")
        case (p.Type.Var(name, _), _) if localVariables.contains(name) =>
          report(s"$path callable type variable `${localVariables(name)}` is not preserved by $actual")
        case (p.Type.Var(name, _), actual) if bindable(name) =>
          if (containsType(actual, actualBoundVariables))
            report(s"$path cannot bind `$name` to a type containing a callable-local type variable")
          else bind(name, actual, path, report)
        case (p.Type.Ptr(ec, es), p.Type.Ptr(ac, as)) =>
          if (es != as) report(s"$path pointer space differs: expected $es, got $as")
          unify(ec, ac, s"$path pointee", localVariables, actualBoundVariables, report)
        case (p.Type.Arr(ec, en, es), p.Type.Arr(ac, an, as)) =>
          if (en != an) report(s"$path array length differs: expected $en, got $an")
          if (es != as) report(s"$path array space differs: expected $es, got $as")
          unify(ec, ac, s"$path element", localVariables, actualBoundVariables, report)
        case (p.Type.Struct(en, ea), p.Type.Struct(an, aa)) =>
          if (en != an) report(s"$path struct differs: expected $en, got $an")
          unifyAll(ea, aa, "struct type-argument", "type argument", localVariables, actualBoundVariables)
        case (p.Type.Exec(etv, eargs, eret), p.Type.Exec(atv, aargs, aret)) =>
          if (etv.size != atv.size)
            report(s"$path callable type-parameter count differs: expected ${etv.size}, got ${atv.size}")
          val nestedVariables = localVariables ++ etv.map(_.name).zip(atv.map(_.name))
          val nestedActual    = actualBoundVariables ++ atv.map(_.name)
          unifyAll(eargs, aargs, "callable argument", "callable argument", nestedVariables, nestedActual)
          unify(eret, aret, s"$path callable return", nestedVariables, nestedActual, report)
        case _ =>
          if (expected != actual) report(s"$path type differs: expected $expected, got $actual")
      }
    }
  }

  private def substituteType(
      tpe: p.Type,
      bindings: Map[String, p.Type],
      boundVariables: Set[String] = Set.empty,
      resolving: Set[String] = Set.empty
  ): Either[String, p.Type] = tpe match {
    case p.Type.Var(name, _) if boundVariables(name) => Right(tpe)
    case p.Type.Var(name, _) if resolving(name)      => Left(s"cyclic reference to `$name`")
    case p.Type.Var(name, _) =>
      bindings.get(name) match {
        case Some(value) => substituteType(value, bindings, boundVariables, resolving + name)
        case None        => Left(s"unresolved type variable `$name`")
      }
    case p.Type.Struct(name, args) =>
      substituteAll(args, bindings, boundVariables, resolving).map(p.Type.Struct(name, _))
    case p.Type.Ptr(component, space) =>
      substituteType(component, bindings, boundVariables, resolving).map(p.Type.Ptr(_, space))
    case p.Type.Arr(component, length, space) =>
      substituteType(component, bindings, boundVariables, resolving).map(p.Type.Arr(_, length, space))
    case p.Type.Exec(typeVariables, args, rtn) =>
      val nested = boundVariables ++ typeVariables.map(_.name)
      for {
        resolvedArgs <- substituteAll(args, bindings, nested, resolving)
        resolvedRtn  <- substituteType(rtn, bindings, nested, resolving)
      } yield p.Type.Exec(typeVariables, resolvedArgs, resolvedRtn)
    case other => Right(other)
  }

  private def substituteAll(
      values: List[p.Type],
      bindings: Map[String, p.Type],
      boundVariables: Set[String],
      resolving: Set[String]
  ): Either[String, List[p.Type]] =
    values.foldRight[Either[String, List[p.Type]]](Right(Nil)) { (value, result) =>
      for {
        head <- substituteType(value, bindings, boundVariables, resolving)
        tail <- result
      } yield head :: tail
    }

  def matchCall(
      decl: p.FunctionDecl,
      signature: ProgramLinker.CallSignature,
      callerDecls: List[p.FunctionDecl],
      matchResult: Boolean = true
  ): Either[List[String], CallMatch] = {
    val errors = List.newBuilder[String]
    errors ++= decl.validate
    signature.tpeArgs.zipWithIndex.foreach((tpe, index) =>
      errors ++= validateCallableBinders(tpe, s"signature type argument $index")
    )
    signature.receiver.foreach(tpe => errors ++= validateCallableBinders(tpe, "signature receiver"))
    signature.args.zipWithIndex.foreach((tpe, index) =>
      errors ++= validateCallableBinders(tpe, s"signature argument $index")
    )
    errors ++= validateCallableBinders(signature.rtn, "signature return")

    val tpeVarNames   = decl.tpeVars.map(_.name).toSet
    val matcher       = TypeMatcher(tpeVarNames, reconcileAliases = true)
    val deferred      = List.newBuilder[(p.Type.Exec, p.Type.FnRef | p.Type.Struct, String, Option[Int])]
    var callableBinds = Map.empty[Int, p.Sym]
    var environments  = Map.empty[Int, p.Type]

    def matchType(expected: p.Type, actual: p.Type, path: String, callableIndex: Option[Int] = None): Unit =
      (expected, actual) match {
        case (expected: p.Type.Exec, actual: p.Type.FnRef)  => deferred += ((expected, actual, path, callableIndex))
        case (expected: p.Type.Exec, actual: p.Type.Struct) => deferred += ((expected, actual, path, callableIndex))
        case _                                              => matcher.unify(expected, actual, path)
      }

    def receivesEnvironment(candidate: p.FunctionDecl, environment: p.Type.Struct) =
      candidate.receiver.exists(_.named.tpe match {
        case p.Type.Ptr(component, _) => component == environment
        case other                    => other == environment
      })

    if (decl.name != signature.name)
      errors += s"symbol differs: expected ${decl.name.fqn.mkString(".")}, got ${signature.name.fqn.mkString(".")}"
    if (signature.tpeArgs.nonEmpty && signature.tpeArgs.size != decl.tpeVars.size)
      errors += s"type-argument count differs: expected ${decl.tpeVars.size}, got ${signature.tpeArgs.size}"
    decl.tpeVars.zip(signature.tpeArgs).foreach { case (variable, actual) =>
      matcher.bind(variable.name, actual, s"type argument `${variable.name}`")
    }
    if (decl.moduleCaptures.nonEmpty || decl.termCaptures.nonEmpty)
      errors += "public declarations with explicit captures cannot be called directly"
    (decl.receiver, signature.receiver) match {
      case (Some(expected), Some(actual)) => matchType(expected.named.tpe, actual, "receiver")
      case (None, None)                   => ()
      case _                              => errors += "receiver presence differs"
    }
    if (decl.args.size != signature.args.size)
      errors += s"argument count differs: expected ${decl.args.size}, got ${signature.args.size}"
    decl.args.zip(signature.args).zipWithIndex.foreach { case ((expected, actual), index) =>
      matchType(expected.named.tpe, actual, s"argument $index `${expected.named.symbol}`", Some(index))
    }
    if (matchResult) matchType(decl.rtn, signature.rtn, "return")
    val callableIndex = callerDecls.groupBy(_.name).view.mapValues(_.sortBy(_.signatureKey)).toMap
    deferred.result().foreach { case (expected, actual, path, argumentIndex) =>
      val environment = actual match {
        case environment: p.Type.Struct => Some(environment)
        case p.Type.FnRef(_)            => None
      }
      val (name, candidates) = actual match {
        case environment: p.Type.Struct =>
          environment.name -> callerDecls.filter(receivesEnvironment(_, environment)).sortBy(_.signatureKey)
        case p.Type.FnRef(name) => name -> callableIndex.getOrElse(name, Nil)
      }
      if (candidates.isEmpty)
        errors += s"$path references callable `${name.fqn.mkString(".")}` without a declaration"
      else {
        val callableName    = name.fqn.mkString(".")
        val expectedTpeVars = expected.tpeVars.mkString(", ")
        val attemptsBuilder = List.newBuilder[(p.FunctionDecl, (Map[String, p.Type], List[String]))]
        candidates.foreach { candidate =>
          val candidateErrors = List.newBuilder[String]
          candidate.validate.foreach(error => candidateErrors += s"$path callable `$callableName`: $error")
          if (expected.tpeVars.nonEmpty)
            candidateErrors += s"$path generic callable declarations are not supported yet: $expectedTpeVars"
          if (candidate.tpeVars.nonEmpty)
            candidateErrors += s"$path callable `$callableName` is still generic"
          if (
            (environment.isEmpty && candidate.receiver.nonEmpty) ||
            candidate.moduleCaptures.nonEmpty || candidate.termCaptures.nonEmpty
          )
            candidateErrors += s"$path callable `$callableName` has an unsupported receiver or explicit captures"
          val candidateMatcher = TypeMatcher(tpeVarNames, reconcileAliases = true)
          matcher.bindings.foreach { case (variable, value) =>
            candidateMatcher.bind(variable, value, path, candidateErrors += _)
          }
          candidateMatcher.unify(
            expected,
            p.Type.Exec(candidate.tpeVars, candidate.args.map(_.named.tpe), candidate.rtn),
            path,
            report = candidateErrors += _
          )
          attemptsBuilder += candidate -> (candidateMatcher.bindings, candidateErrors.result().distinct)
        }
        val attempts = attemptsBuilder.result()
        attempts.filter(_._2._2.isEmpty) match {
          case List((candidate, (bindings, _))) =>
            bindings.foreach { case (variable, value) => matcher.bind(variable, value, path, errors += _) }
            argumentIndex.foreach { index =>
              callableBinds += index -> candidate.name
              environment.foreach(environments += index -> _)
            }
          case Nil =>
            errors += s"$path has no matching declaration for callable `${name.fqn.mkString(".")}`"
            attempts.flatMap(_._2._2).distinct.foreach(errors += _)
          case matches =>
            errors += s"$path has ${matches.size} matching declarations for callable `${name.fqn.mkString(".")}`"
        }
      }
    }
    errors ++= matcher.errors

    val resolvedTypes = Map.newBuilder[String, p.Type]
    decl.tpeVars.foreach { variable =>
      val name = variable.name
      matcher.bindings.get(name) match {
        case None => errors += s"declaration type variable `$name` is not bound by the signature"
        case Some(tpe) =>
          substituteType(tpe, matcher.bindings, resolving = Set(name)) match {
            case Left(reason) => errors += s"declaration type variable `$name` is not concrete: $reason"
            case Right(value) => resolvedTypes += name -> value
          }
      }
    }
    val publicTypes = resolvedTypes.result()
    val distinct    = errors.result().distinct
    if (distinct.isEmpty) Right(CallMatch(publicTypes, callableBinds, environments)) else Left(distinct)
  }

  def matchImplementation(
      implementation: p.FunctionDecl,
      publicDecl: p.FunctionDecl
  ): Either[List[String], ImplementationMatch] = {
    val errors  = List.newBuilder[String]
    val matcher = TypeMatcher(implementation.tpeVars.map(_.name).toSet)
    errors ++= publicDecl.validate.map(error => s"public declaration: $error")
    errors ++= implementation.validate.map(error => s"implementation declaration: $error")

    def compareArg(expected: p.Arg, actual: p.Arg, path: String): Unit = {
      matcher.unify(expected.named.tpe, actual.named.tpe, path)
      if (expected.boundary != actual.boundary)
        errors += s"$path boundary differs: expected ${actual.boundary}, got ${expected.boundary}"
    }

    def compareArgs(expected: List[p.Arg], actual: List[p.Arg], path: String): Unit = {
      if (expected.size != actual.size)
        errors += s"$path count differs: expected ${expected.size}, got ${actual.size}"
      expected.zip(actual).zipWithIndex.foreach { case ((e, a), index) => compareArg(e, a, s"$path $index") }
    }

    if (publicDecl.affinity != implementation.affinity)
      errors += s"affinity differs: expected ${publicDecl.affinity}, got ${implementation.affinity}"
    (implementation.receiver, publicDecl.receiver) match {
      case (Some(expected), Some(actual)) => compareArg(expected, actual, "receiver")
      case (None, None)                   => ()
      case _                              => errors += "receiver presence differs"
    }
    compareArgs(implementation.moduleCaptures, publicDecl.moduleCaptures, "module capture")
    compareArgs(implementation.termCaptures, publicDecl.termCaptures, "term capture")

    val systemArguments = if (implementation.args.headOption.exists(_.named.symbol == "#context")) 1 else 0
    implementation.args.headOption.filter(_.named.symbol == "#context").foreach { argument =>
      if (argument.named.tpe != p.Spec.ContextType) errors += "context system argument has the wrong type"
    }
    val comparable = implementation.args.drop(systemArguments)
    val (ordinary, result) =
      if (comparable.size == publicDecl.args.size) {
        matcher.unify(implementation.rtn, publicDecl.rtn, "return")
        comparable -> ImplementationResult.Direct
      } else if (
        comparable.size == publicDecl.args.size + 1 &&
        implementation.rtn == p.Type.Unit0 &&
        publicDecl.rtn != p.Type.Unit0
      ) {
        val resultIndex = systemArguments + publicDecl.args.size
        val resultArg   = comparable.last
        resultArg.named.tpe match {
          case p.Type.Ptr(comp, p.Type.Space.Global) => matcher.unify(comp, publicDecl.rtn, "trailing result pointee")
          case p.Type.Ptr(_, space)                  => errors += s"trailing result pointer is not global: $space"
          case other                                 => errors += s"trailing result is not a pointer: $other"
        }
        val expectedBoundary = p.Arg.Boundary(
          p.Arg.Access.Write,
          p.Arg.Extent.Elements(p.Arg.SizeExpr.Const(1))
        )
        if (!resultArg.boundary.contains(expectedBoundary))
          errors += s"trailing result boundary differs: expected $expectedBoundary, got ${resultArg.boundary}"
        comparable.init -> ImplementationResult.TrailingOutput(resultIndex)
      } else {
        errors +=
          s"argument/result shape differs: public has ${publicDecl.args.size} arguments and returns ${publicDecl.rtn}; " +
            s"implementation has ${comparable.size} public arguments and returns ${implementation.rtn}"
        comparable.take(publicDecl.args.size) -> ImplementationResult.Direct
      }
    if (ordinary.size != publicDecl.args.size)
      errors += s"argument count differs: expected ${publicDecl.args.size}, got ${ordinary.size}"
    val paired = ordinary.zip(publicDecl.args).zipWithIndex
    paired.foreach { case ((implementationArg, publicArg), index) =>
      matcher.unify(implementationArg.named.tpe, publicArg.named.tpe, s"argument $index")
      val expectedBoundary = shiftBoundary(publicArg.boundary, systemArguments)
      if (implementationArg.boundary != expectedBoundary)
        errors += s"argument $index boundary differs: expected $expectedBoundary, got ${implementationArg.boundary}"
    }

    errors ++= matcher.errors
    implementation.tpeVars
      .filterNot(variable => matcher.bindings.contains(variable.name))
      .foreach(variable =>
        errors += s"implementation type variable `${variable.name}` is not bound by the public declaration"
      )
    val callables = paired.collect {
      case (
            (p.Arg(p.Named(_, p.Type.Var(name, _), _), _, _), p.Arg(p.Named(_, p.Type.Exec(_, _, _), _), _, _)),
            index
          ) =>
        name -> index
    }.toMap
    val distinct = errors.result().distinct
    if (distinct.isEmpty)
      Right(ImplementationMatch(matcher.bindings, callables, result, systemArguments))
    else Left(distinct)
  }

  final case class Rejection(errors: List[String], unfit: Option[String] = None)

  def resolve(
      pkg: p.Package,
      signature: ProgramLinker.CallSignature,
      callerDecls: List[p.FunctionDecl],
      capabilities: Set[String],
      typeSizes: Map[p.Type, Int]
  ): Either[List[String], ImplementationResolution] =
    resolution(pkg, signature, callerDecls, capabilities, typeSizes).left.map(_.errors)

  @SuppressWarnings(Array("bonsai:complexity"))
  def resolution(
      pkg: p.Package,
      signature: ProgramLinker.CallSignature,
      callerDecls: List[p.FunctionDecl],
      capabilities: Set[String],
      typeSizes: Map[p.Type, Int],
      matchResult: Boolean = true
  ): Either[Rejection, ImplementationResolution] = {
    val decls = pkg.interface.declarations.filter(_.name == signature.name)
    if (decls.isEmpty)
      return Left(Rejection(List(s"no public declaration `${signature.name.fqn.mkString(".")}`")))
    val declarationMatches = decls.map(decl => decl -> matchCall(decl, signature, callerDecls, matchResult))
    val matchingDecls      = declarationMatches.collect { case (decl, Right(result)) => decl -> result }
    val (decl, callMatch) = matchingDecls match {
      case List(result) => result
      case Nil =>
        return Left(
          Rejection(
            "no matching public declaration" :: declarationMatches.flatMap { case (candidate, result) =>
              result.left.toOption.toList.flatten.map(error => s"`${candidate.toString}`: $error")
            }
          )
        )
      case matches =>
        return Left(
          Rejection(
            List(s"ambiguous public declaration `${signature.name.fqn.mkString(".")}`: ${matches.size} matches")
          )
        )
    }
    def implementationKey(function: p.Function) = (
      function.signatureKey,
      function.requiredCapabilities.sorted.mkString("\u0000")
    )
    val implementations = pkg.program.functions.filter(_.implements.contains(decl.name)).sortBy(implementationKey)
    if (implementations.isEmpty)
      return Left(Rejection(List(s"no implementations for `${decl.name.fqn.mkString(".")}`")))

    val compatible = List.newBuilder[(p.Function, ImplementationMatch)]
    val rejected   = List.newBuilder[String]
    val sizeMisses = List.newBuilder[(p.Type, Int, Int)]
    var structural = false
    implementations.foreach { implementation =>
      val label  = implementation.name.fqn.mkString(".")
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
      implementationMatch.left.foreach(_.foreach(reject))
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
              substituteType(bound, callMatch.types) match {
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
      val distinct = errors.result().distinct
      implementationMatch match {
        case Right(result) if distinct.isEmpty => compatible += implementation -> result
        case _ =>
          val capable = implementation.requiredCapabilities.forall(capabilities)
          distinct.foreach(error => rejected += s"`$label`: $error")
          if (!fits) structural = true
          if (capable) sizeMisses ++= misses.result()
      }
    }

    val matches     = compatible.result()
    val specialised = matches.filter(_._1.tpeVars.exists(_.exactSizeInBytes.nonEmpty))
    val candidates  = if (specialised.nonEmpty) specialised else matches
    candidates match {
      case List((implementation, abi)) =>
        Right(ImplementationResolution(decl, callMatch, implementation, abi))
      case Nil =>
        val unfit = Option.when(!structural)(sizeMisses.result() match {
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
          Rejection(s"no compatible implementation for `${decl.name.fqn.mkString(".")}`" :: rejected.result(), unfit)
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

  private def substitute(tpe: p.Type, bindings: Map[String, p.Type], bound: Set[String] = Set.empty): p.Type =
    tpe match {
      case p.Type.Var(name, _) if !bound(name)  => bindings.get(name).fold(tpe)(substitute(_, bindings, bound))
      case p.Type.Struct(name, args)            => p.Type.Struct(name, args.map(substitute(_, bindings, bound)))
      case p.Type.Ptr(component, space)         => p.Type.Ptr(substitute(component, bindings, bound), space)
      case p.Type.Arr(component, length, space) => p.Type.Arr(substitute(component, bindings, bound), length, space)
      case p.Type.Exec(vars, args, rtn) =>
        val nested = bound ++ vars.map(_.name)
        p.Type.Exec(vars, args.map(substitute(_, bindings, nested)), substitute(rtn, bindings, nested))
      case _ => tpe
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
        .getOrElse(substitute(tpe, resolution.call.types))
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
    @annotation.tailrec
    def loop(frontier: List[p.Sym], reached: Set[p.Sym], out: List[p.Function]): List[p.Function] = frontier match {
      case Nil                           => out.reverse
      case name :: rest if reached(name) => loop(rest, reached, out)
      case name :: rest =>
        byName.get(name).flatMap(_.headOption) match {
          case None =>
            errors += s"function `${name.repr}` is absent"
            loop(rest, reached + name, out)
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
            val function     = withoutCallables.modifyAll[p.Type](substitute(_, substitutions))
            val dependencies = function.collectWhere[p.Type] { case p.Type.FnRef(target) => target }
            loop(dependencies ::: rest, reached + name, function :: out)
        }
    }
    // Substitution exposes concrete consumer callables as FnRefs, so the ordinary dependency walk closes over
    // precisely the required caller functions without retaining unrelated consumer code.
    val closed      = loop(roots, Set.empty, Nil)
    val closedNames = closed.map(_.name).toSet
    callableVariables.values.foreach { name =>
      if (!closedNames(name)) errors += s"resolved callable `${name.repr}` is unreachable"
    }
    val distinct = errors.result().distinct
    Either.cond(distinct.isEmpty, closed, distinct)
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
      resolution.call.environments.getOrElse(index, substitute(arg.named.tpe, resolution.call.types))
    }
    val omitted                               = resolution.call.callables.keySet -- resolution.call.environments.keySet
    val entryArgs                             = mutable.ListBuffer.empty[p.Arg]
    val body                                  = mutable.ListBuffer.empty[p.Stmt]
    val downloads                             = mutable.ListBuffer.empty[p.Stmt]
    val allocations                           = mutable.ListBuffer.empty[(p.Stmt, List[p.Stmt], p.Stmt)]
    val invokeArgs                            = mutable.ListBuffer.empty[p.Term]
    val sourceArgs                            = mutable.Map.empty[Int, p.Named]
    val scalarValues                          = mutable.Map.empty[Int, p.Named]
    def select(named: p.Named): p.Term.Select = p.Term.Select(named, Nil, named.tpe)
    def spec(op: p.Spec): p.Expr              = p.Expr.SpecOp(op)
    def intr(op: p.Intr): p.Expr              = p.Expr.IntrOp(op)
    def immutable(named: p.Named, expr: p.Expr): Unit   = body += p.Stmt.Var(named, Some(expr))
    def temporary(prefix: String, tpe: p.Type): p.Named = p.Named(s"$prefix${body.size}", tpe)

    val concreteResult = substitute(publicDecl.rtn, resolution.call.types)
    val returnsValue   = concreteResult != p.Type.Unit0
    val result         = Option.when(returnsValue)(p.Named("result", p.Type.Ptr(concreteResult, p.Type.Space.Global)))

    val contextType = p.Spec.ContextType
    val context     = p.Named("#context", contextType)
    val remoteTpe   = p.Type.Ptr(p.Type.IntU8, p.Type.Space.Global)
    entryArgs += p.Arg(context)
    if (resolution.abi.systemArguments != 0) invokeArgs += select(context)
    publicDecl.args.indices.foreach { index =>
      if (!omitted.contains(index)) {
        val concrete = concreteTypes(index)
        val abiType = concrete match {
          case p.Type.Ptr(_, _) => concrete
          case _                => p.Type.Ptr(concrete, p.Type.Space.Global)
        }
        val named = p.Named(s"a$index", abiType)
        sourceArgs(index) = named
        entryArgs += p.Arg(named)
      }
    }
    publicDecl.args.indices.foreach { index =>
      if (!omitted.contains(index) && !concreteTypes(index).isInstanceOf[p.Type.Ptr]) {
        val concrete = concreteTypes(index)
        val named    = p.Named(s"v$index", concrete)
        val load     = p.Expr.Index(select(sourceArgs(index)), p.Term.IntS32Const(0), concrete)
        immutable(named, load)
        scalarValues(index) = named
      }
    }

    def extent(expr: p.Arg.SizeExpr): p.Term = expr match {
      case p.Arg.SizeExpr.Param(index) =>
        scalarValues.get(index) match {
          case None =>
            errors += s"extent references unavailable argument $index"
            p.Term.IntU64Const(0)
          case Some(value) =>
            val named = temporary(s"extentParam$index", p.Type.IntU64)
            immutable(named, p.Expr.Cast(select(value), p.Type.IntU64))
            select(named)
        }
      case p.Arg.SizeExpr.Const(value) => p.Term.IntU64Const(value)
      case p.Arg.SizeExpr.Add(lhs, rhs) =>
        val lhsValue = extent(lhs)
        val rhsValue = extent(rhs)
        val named    = temporary("extent", p.Type.IntU64)
        immutable(named, intr(p.Intr.Add(lhsValue, rhsValue, p.Type.IntU64)))
        select(named)
      case p.Arg.SizeExpr.Mul(lhs, rhs) =>
        val lhsValue = extent(lhs)
        val rhsValue = extent(rhs)
        val named    = temporary("extent", p.Type.IntU64)
        immutable(named, intr(p.Intr.Mul(lhsValue, rhsValue, p.Type.IntU64)))
        select(named)
      case p.Arg.SizeExpr.Min(lhs, rhs) =>
        val lhsValue = extent(lhs)
        val rhsValue = extent(rhs)
        val named    = temporary("extent", p.Type.IntU64)
        immutable(named, intr(p.Intr.Min(lhsValue, rhsValue, p.Type.IntU64)))
        select(named)
      case p.Arg.SizeExpr.Result(bound) => extent(bound)
    }

    publicDecl.args.indices.foreach { index =>
      if (!omitted.contains(index)) {
        concreteTypes(index) match {
          case pointer: p.Type.Ptr =>
            publicArgs(index).boundary match {
              case None => errors += s"pointer argument `${publicArgs(index).named.symbol}` has no boundary"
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
                def scaled(name: String, term: p.Term, sink: p.Stmt => Unit): p.Term = width match {
                  case None => term
                  case Some(width) =>
                    val named = p.Named(name, p.Type.IntU64)
                    sink(
                      p.Stmt.Var(
                        named,
                        Some(intr(p.Intr.Mul(term, p.Term.IntU64Const(width), p.Type.IntU64))),
                        isMutable = false
                      )
                    )
                    select(named)
                }
                val bound = extent(size)
                val count = scaled(s"bytes$index", bound, body += _)
                size match {
                  case p.Arg.SizeExpr.Result(_) =>
                    val returned = p.Named(s"returned$index", concreteResult)
                    val widened  = p.Named(s"returnedExtent$index", p.Type.IntU64)
                    val clamped  = p.Named(s"returnedBound$index", p.Type.IntU64)
                    downloads += p.Stmt.Var(
                      returned,
                      Some(p.Expr.Index(select(result.get), p.Term.IntS32Const(0), concreteResult)),
                      isMutable = false
                    )
                    downloads += p.Stmt.Var(
                      widened,
                      Some(p.Expr.Cast(select(returned), p.Type.IntU64)),
                      isMutable = false
                    )
                    downloads += p.Stmt.Var(
                      clamped,
                      Some(intr(p.Intr.Min(select(widened), bound, p.Type.IntU64))),
                      isMutable = false
                    )
                    val downloadCount = scaled(s"downloadBytes$index", select(clamped), downloads += _)
                    val remote        = p.Named(s"remote$index", remoteTpe)
                    val typed         = p.Named(s"p$index", pointer)
                    val acquire =
                      p.Stmt.Var(remote, Some(spec(p.Spec.RemoteTempAlloc(select(context), count))), isMutable = true)
                    val setup = List.newBuilder[p.Stmt]
                    setup += p.Stmt.Var(typed, Some(p.Expr.Cast(select(remote), pointer)), isMutable = false)
                    invokeArgs += select(typed)
                    if (boundary.access == p.Arg.Access.Read || boundary.access == p.Arg.Access.ReadWrite)
                      setup += p.Stmt.Var(
                        p.Named(s"upload$index", p.Type.Unit0),
                        Some(
                          spec(
                            p.Spec.RemoteMemcpy(
                              select(context),
                              select(remote),
                              select(sourceArgs(index)),
                              count,
                              p.Direction.LocalToRemote
                            )
                          )
                        ),
                        isMutable = true
                      )
                    if (boundary.access == p.Arg.Access.Write || boundary.access == p.Arg.Access.ReadWrite)
                      downloads += p.Stmt.Var(
                        p.Named(s"download$index", p.Type.Unit0),
                        Some(
                          spec(
                            p.Spec.RemoteMemcpy(
                              select(context),
                              select(sourceArgs(index)),
                              select(remote),
                              downloadCount,
                              p.Direction.RemoteToLocal
                            )
                          )
                        ),
                        isMutable = true
                      )
                    val cleanup = p.Stmt.Var(
                      p.Named(s"free$index", p.Type.Unit0),
                      Some(spec(p.Spec.RemoteFree(select(context), select(remote)))),
                      isMutable = true
                    )
                    allocations += ((acquire, setup.result(), cleanup))
                  case _ =>
                    invokeArgs += select(sourceArgs(index))
                    body += p.Stmt.Var(
                      p.Named(s"extent$index", p.Type.Unit0),
                      Some(spec(p.Spec.RemoteExtent(select(context), select(sourceArgs(index)), count))),
                      isMutable = true
                    )
                }
            }
          case _ => invokeArgs += select(scalarValues(index))
        }
      }
    }

    val tpeArgs = List.newBuilder[p.Type]
    implementation.tpeVars.foreach { variable =>
      resolution.abi.types.get(variable.name) match {
        case None =>
          errors += s"implementation type variable `${variable.name}` is not bound"
        case Some(bound) =>
          val publicType = substitute(bound, resolution.call.types)
          publicType match {
            case p.Type.Exec(_, _, _) =>
              val callable = for {
                index  <- resolution.abi.callables.get(variable.name)
                symbol <- resolution.call.callables.get(index)
              } yield resolution.call.environments.getOrElse(index, p.Type.FnRef(symbol))
              callable match {
                case Some(bound) => tpeArgs += bound
                case None =>
                  errors += s"callable type variable `${variable.name}` has no resolved function"
              }
            case value => tpeArgs += value
          }
      }
    }
    result.foreach(named => entryArgs += p.Arg(named))
    resolution.abi.result match {
      case ImplementationResult.TrailingOutput(_) => result.foreach(named => invokeArgs += select(named))
      case ImplementationResult.Direct            => ()
    }
    val invokeResult = resolution.abi.result match {
      case ImplementationResult.TrailingOutput(_) => p.Type.Unit0
      case ImplementationResult.Direct            => concreteResult
    }
    val invoke = p.Expr.Invoke(
      p.Type.FnRef(implementation.name),
      tpeArgs.result(),
      None,
      invokeArgs.toList,
      invokeResult
    )
    val invokeBody = List.newBuilder[p.Stmt]
    (returnsValue, resolution.abi.result) match {
      case (true, ImplementationResult.Direct) =>
        val callResult = p.Named("callResult", concreteResult)
        invokeBody += p.Stmt.Var(callResult, Some(invoke))
        invokeBody += p.Stmt.Update(select(result.get), p.Term.IntS32Const(0), select(callResult))
      case _ => invokeBody += p.Stmt.Var(p.Named("invoke", invokeResult), Some(invoke), isMutable = true)
    }
    val guarded = allocations.foldRight(invokeBody.result() ::: downloads.toList) {
      case ((acquire, setup, cleanup), nested) =>
        List(acquire, p.Stmt.Try(setup ::: nested, Nil, List(cleanup)))
    }
    body ++= guarded
    body += p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))

    val distinct = errors.result().distinct
    val declaration = p.FunctionDecl(
      p.Sym(name),
      Nil,
      None,
      entryArgs.toList,
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )
    val entry = p.Function(
      declaration,
      body.toList,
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

  private final case class RootScope(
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
        val renamed = closure
          .map(
            _.modifyAll[p.Type] {
              case p.Type.FnRef(name) if name == implementationName => p.Type.FnRef(root.name)
              case tpe                                              => tpe
            }
          )
          .map { function =>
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
        case p.Expr.SpecOp(launch: p.Spec.RemoteLaunch) if !launch.kernel.tpe.isInstanceOf[p.Type.FnRef] =>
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
    loop(functions.filter(needsHost).map(_.name), Set.empty)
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
    @annotation.tailrec
    def loop(frontier: List[p.Sym], reached: Set[p.Sym]): Set[p.Sym] = frontier match {
      case Nil                           => reached
      case name :: rest if reached(name) => loop(rest, reached)
      case name :: rest =>
        val dependencies = byName
          .getOrElse(name, Nil)
          .filter(_.convention == p.CallConvention.RegularCall)
          .flatMap(
            _.collectWhere[p.Expr] { case p.Expr.Invoke(p.Type.FnRef(target), _, _, _, _) => target }
          )
        loop(dependencies ::: rest, reached + name)
    }
    val host =
      loop(all.collect { case function if function.affinity == p.Function.Affinity.Host => function.name }, Set.empty)
    def promote(function: p.Function): p.Function =
      if (host(function.name) && function.convention == p.CallConvention.RegularCall)
        function.copy(decl = function.decl.copy(affinity = p.Function.Affinity.Host))
      else function
    program.copy(entry = program.entry.map(promote), functions = program.functions.map(promote))
  }

  private def prepareLinkedProgram(
      program: p.Program,
      stackDepth: Option[Int],
      logicalAddressing: Boolean
  ): Either[List[String], p.Program] = {
    val specialised = Specialisation(program, PluginEntry.defaultLog)
    val monomorphic = MonoStruct(specialised, PluginEntry.defaultLog)._2
    val candidates  = program.functions.groupBy(_.name)

    def closeRemoteTargets(current: p.Program, restored: Set[p.Sym]): Either[List[String], p.Program] = {
      val missing = missingRemoteLaunchTargets(current)
      if (missing.isEmpty) Right(current)
      else {
        val errors    = List.newBuilder[String]
        val additions = List.newBuilder[p.Function]
        missing.foreach { name =>
          if (restored(name))
            errors += s"remote launch target `${name.fqcn}` could not be prepared from its source definition"
          else
            candidates.getOrElse(name, Nil).distinct match {
              case function :: Nil => additions += function
              case Nil             => errors += s"remote launch target `${name.fqcn}` has no source definition"
              case conflicts =>
                errors += s"remote launch target `${name.fqcn}` has ${conflicts.size} source definitions"
            }
        }
        val distinctErrors = errors.result().distinct
        if (distinctErrors.nonEmpty) Left(distinctErrors)
        else {
          val restoredFunctions = additions.result()
          val withTemplates = current.copy(
            functions = current.functions ::: restoredFunctions,
            defs = (program.defs ::: current.defs).distinctBy(_.name)
          )
          val next = MonoStruct(Specialisation(withTemplates, PluginEntry.defaultLog), PluginEntry.defaultLog)._2
          closeRemoteTargets(next, restored ++ restoredFunctions.map(_.name))
        }
      }
    }

    val closed = closeRemoteTargets(monomorphic, Set.empty)
    closed
      .map { program =>
        val reachable = DeadFunctionElimination(program, PluginEntry.defaultLog)
        propagateHostAffinity(reachable)
      }
      .flatMap(validateOffloadHostCalls)
      .map { program =>
        val inlined = stackDepth.fold(OffloadEntryInline())(OffloadEntryInline(_))(program, PluginEntry.defaultLog)
        val flattened =
          if (logicalAddressing) inlined else KernelCaptureFlatten(inlined, PluginEntry.defaultLog)
        val functions = DeadFunctionElimination(flattened, PluginEntry.defaultLog)
        DeadStructElimination(functions, PluginEntry.defaultLog)
      }
      .flatMap(validateRemoteLaunchTargets)
  }

  private def consistentGroups[A](kind: String, items: List[A])(name: A => p.Sym): (List[A], List[String]) = {
    val groups                    = items.groupBy(name).toList.sortBy(_._1.fqn.mkString("."))
    val (consistent, conflicting) = groups.partition((_, values) => values.forall(_ == values.head))
    (
      consistent.map(_._2.head),
      conflicting.map((sym, _) => s"linked consumer program contains conflicting $kind `${sym.repr}`")
    )
  }

  private def mergeLinkedPrograms(programs: List[p.Program]): Either[List[String], p.Program] = {
    if (programs.isEmpty) return Left(List("consumer program has no package roots"))
    val errors           = List.newBuilder[String]
    val entryNames       = programs.flatMap(_.entry.map(_.name)).toSet
    val functionGroups   = programs.flatMap(program => program.entry.toList ++ program.functions).groupBy(_.name)
    val definitionGroups = programs.flatMap(_.defs).groupBy(_.name)
    val entryStructs = programs
      .flatMap(_.entry.map(_.decl))
      .collectWhere[p.Type] { case value: p.Type.Struct => value.name }
      .toSet
    val (localFunctions, localDefinitions) =
      collisionClosure(functionGroups, definitionGroups, entryNames, entryStructs)

    entryNames.intersect(localFunctions.toSet).foreach(name => errors += s"consumer entry `${name.repr}` conflicts")
    entryStructs
      .intersect(localDefinitions.toSet)
      .foreach(name => errors += s"consumer ABI struct `${name.repr}` conflicts")
    localFunctions --= entryNames
    localDefinitions --= entryStructs

    def localName(index: Int, name: p.Sym): p.Sym = p.Sym("#consumer" :: index.toString :: name.fqn)
    val isolated = programs.zipWithIndex.map { case (program, index) =>
      val allFunctions = program.entry.toList ++ program.functions
      val functionNames = allFunctions.collect {
        case function if localFunctions(function.name) => function.name -> localName(index, function.name)
      }.toMap
      val definitionNames = program.defs.collect {
        case definition if localDefinitions(definition.name) => definition.name -> localName(index, definition.name)
      }.toMap
      val rewriteType = renameTypes(functionNames, definitionNames)
      val renames     = functionNames.nonEmpty || definitionNames.nonEmpty
      val functions = allFunctions.map { function =>
        val rewritten = if (renames) function.modifyAll[p.Type](rewriteType) else function
        renameFunction(functionNames, rewritten)
      }
      val definitions = program.defs.map { definition =>
        val rewritten = if (renames) definition.modifyAll[p.Type](rewriteType) else definition
        renameDefinition(definitionNames, rewritten)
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
    val metadata     = isolated.flatMap(_.metadata).distinctBy(_.key)
    val distinct     = errors.result().distinct
    val primaryEntry = programs.flatMap(_.entry.map(_.name)).headOption.flatMap(name => functions.find(_.name == name))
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
        else bound.traverse(_.get).flatMap(mergeLinkedPrograms)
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
    ).flatMap(mergeLinkedPrograms).flatMap(validateImportedHostCalls(_, callers))
  }
}
