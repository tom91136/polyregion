package polyregion.ast

import polyregion.ast.Traversal.*
import polyregion.ast.PolyAST as p
import polyregion.ast.pass.*

private object PackageLinker {

  private def symbol(name: p.Sym): String = name.fqn.mkString(".")

  private def composeImplementationDecl(
      harvested: p.FunctionDecl,
      publicDecl: p.FunctionDecl
  ): Either[List[String], p.FunctionDecl] = {
    val systemArguments = harvested.args.headOption.count(_.named.symbol == "#context")
    val publicArguments = harvested.args.size - systemArguments
    val trailingResult = publicArguments == publicDecl.args.size + 1 &&
      harvested.rtn == p.Type.Unit0 && publicDecl.rtn != p.Type.Unit0
    if (publicArguments != publicDecl.args.size && !trailingResult)
      Left(List("argument/result shape differs"))
    else {
      val publicArgs = publicDecl.args.toVector
      val args = harvested.args.zipWithIndex.map { case (argument, index) =>
        if (index >= systemArguments && index < systemArguments + publicArgs.size)
          argument.copy(boundary =
            LinkRewrites.shiftBoundary(publicArgs(index - systemArguments).boundary, systemArguments)
          )
        else argument
      }.toArray
      if (trailingResult) {
        args(args.length - 1) = args.last.copy(boundary =
          Some(
            p.Arg.Boundary(
              p.Arg.Access.Write,
              p.Arg.Extent.Elements(p.Arg.SizeExpr.Const(1))
            )
          )
        )
      }
      val initiallyComposed = harvested.copy(args = args.toList)
      val usedNames         = initiallyComposed.collectAll[p.Type].collect { case p.Type.Var(name, _) => name }.toSet
      val composed          = initiallyComposed.copy(tpeVars = initiallyComposed.tpeVars.filter(v => usedNames(v.name)))
      ProgramLinker.matchImplementation(composed, publicDecl).map(_ => composed)
    }
  }

  private def implementationClosure(
      roots: List[p.Sym],
      functionsByName: Map[p.Sym, List[p.Function]]
  ): Either[List[String], List[p.Function]] = {
    val errors = List.newBuilder[String]
    val out    = List.newBuilder[p.Function]
    Closure.order(roots) { name =>
      val matches = functionsByName.getOrElse(name, Nil)
      if (matches.size != 1) {
        errors +=
          s"implementation closure references ${if (matches.isEmpty) "absent" else "ambiguous"} function `${symbol(name)}`"
        Nil
      } else {
        val function = matches.head
        function.decl.validate.foreach(error => errors += s"implementation closure function `${symbol(name)}`: $error")
        out += function
        function.collectAll[p.Type].collect { case p.Type.FnRef(target) => target }
      }
    }
    val distinct = errors.result().distinct
    Either.cond(distinct.isEmpty, out.result(), distinct)
  }

  private def validateStructClosure(
      functions: List[p.Function],
      definitionsByName: Map[p.Sym, List[p.StructDef]]
  ): List[String] = {
    @annotation.tailrec
    def loop(frontier: List[p.Type.Struct], reached: Set[p.Sym], errors: List[String]): List[String] =
      frontier match {
        case Nil => errors
        case applied :: rest =>
          val matches = definitionsByName.getOrElse(applied.name, Nil)
          if (matches.size != 1)
            loop(
              rest,
              reached + applied.name,
              s"struct definition `${symbol(applied.name)}` is ${
                  if (matches.isEmpty) "absent" else "ambiguous"
                }" :: errors
            )
          else {
            val definition = matches.head
            val sizeErrors =
              if (definition.tpeVars.size != applied.args.size)
                List(
                  s"struct `${symbol(applied.name)}` type-argument count differs: expected ${definition.tpeVars.size}, got ${applied.args.size}"
                )
              else Nil
            if (reached(applied.name)) loop(rest, reached, sizeErrors reverse_::: errors)
            else {
              val nested = definition.collectAll[p.Type].collect { case value: p.Type.Struct => value }
              val definitionErrors =
                definition.validate.map(error => s"struct definition `${symbol(applied.name)}`: $error")
              loop(nested ::: rest, reached + applied.name, (sizeErrors ::: definitionErrors) reverse_::: errors)
            }
          }
      }
    val roots = functions.flatMap(_.collectAll[p.Type].collect { case value: p.Type.Struct => value })
    loop(roots, Set.empty, Nil).reverse.distinct
  }

  @SuppressWarnings(Array("bonsai:complexity"))
  private def validate(pkg: p.Package): List[String] = {
    val functionsByName = pkg.program.functions.groupBy(_.name)
    def archiveSymbolErrors(kind: String, name: p.Sym): List[String] =
      Option.when(name.fqn.isEmpty || name.fqn.exists(_.isEmpty))(s"$kind contains an empty component").toList :::
        Option.when(name.fqn.exists(_.contains('.')))(s"$kind contains `.` within a component").toList
    val headerErrors = archiveSymbolErrors("package identity", pkg.interface.name) :::
      Option.when(pkg.program.entry.nonEmpty)("package program must be entryless").toList
    val structErrors = pkg.program.defs.flatMap { definition =>
      definition.validate.map(error => s"struct definition `${symbol(definition.name)}`: $error")
    }
    val declarationErrors = pkg.interface.declarations.flatMap { declaration =>
      archiveSymbolErrors(s"public declaration `${symbol(declaration.name)}`", declaration.name) :::
        declaration.validate.map(error => s"public declaration `${symbol(declaration.name)}`: $error")
    }
    val implementations    = pkg.program.functions.filter(_.implements.nonEmpty)
    val declarationsByName = pkg.interface.declarations.groupBy(_.name)
    val implementationErrors = implementations.flatMap { implementation =>
      val name = symbol(implementation.name)
      val capabilityErrors =
        Option
          .when(implementation.requiredCapabilities.distinct.size != implementation.requiredCapabilities.size)(
            s"implementation `$name` has duplicate capabilities"
          )
          .toList :::
          implementation.requiredCapabilities
            .filter(_.contains('@'))
            .map(capability => s"implementation `$name` has malformed capability `$capability`")
      val declarations = implementation.implements.toList.flatMap(declarationsByName.getOrElse(_, Nil))
      val compatible =
        declarations.flatMap(decl => ProgramLinker.matchImplementation(implementation.decl, decl).toOption)
      val matchErrors =
        Option
          .when(compatible.size != 1)(s"implementation `$name` matches ${compatible.size} public declarations")
          .toList :::
          compatible.headOption.toList.flatMap { result =>
            val constraints = implementation.tpeVars.flatMap(v => v.exactSizeInBytes.map(v.name -> _))
            val names       = constraints.map(_._1)
            val sizeable    = result.types.keySet -- result.callables.keySet
            Option
              .when(names.distinct.size != names.size)(
                s"implementation `$name` has duplicate type-size constraints"
              )
              .toList :::
              Option
                .when(names.nonEmpty && names.toSet != sizeable)(
                  s"implementation `$name` type-size constraints must cover all type variables"
                )
                .toList
          }
      archiveSymbolErrors(s"implementation `$name`", implementation.name) :::
        Option
          .when(implementation.visibility != p.Function.Visibility.Exported)(s"implementation `$name` is not exported")
          .toList :::
        capabilityErrors ::: matchErrors
    }
    val closureErrors = implementationClosure(implementations.map(_.name), functionsByName) match {
      case Left(messages) => messages
      case Right(functions) =>
        val definitionsByName = pkg.program.defs.groupBy(_.name)
        validateStructClosure(functions, definitionsByName)
    }
    val coverageErrors = pkg.interface.declarations.flatMap { declaration =>
      val covered = pkg.program.functions.exists { implementation =>
        implementation.implements.contains(declaration.name) &&
        ProgramLinker.matchImplementation(implementation.decl, declaration).isRight
      }
      Option.when(!covered)(s"public declaration `${symbol(declaration.name)}` has no compatible implementation").toList
    }
    (headerErrors ::: structErrors ::: declarationErrors ::: implementationErrors ::: closureErrors ::: coverageErrors).distinct
  }

  private def localName(identity: String, name: p.Sym): p.Sym = p.Sym("#fragment" :: identity :: name.fqn)

  def link(request: p.Package.LinkRequest): Either[List[String], p.Package] = {
    val identities = request.fragments.map(_.identity)
    val identityErrors =
      Option.when(identities.exists(_.isEmpty))("package fragment identity must not be empty").toList :::
        Option
          .when(identities.distinct.size != identities.size)("package fragment identities must be unique")
          .toList
    val capabilities = request.capabilities.toSet
    val publicDefinitions = request.interface.declarations
      .flatMap(_.collectAll[p.Type].collect { case value: p.Type.Struct => value.name })
      .toSet
    val selected = request.fragments.map { fragment =>
      if (capabilities.isEmpty) fragment
      else
        fragment.copy(program = fragment.program.copy(functions = fragment.program.functions.filter { function =>
          function.implements.isEmpty || function.requiredCapabilities.forall(capabilities)
        }))
    }
    val isolated = selected.map { fragment =>
      val functionNames = fragment.program.functions.collect {
        case function if function.implements.isEmpty => function.name -> localName(fragment.identity, function.name)
      }.toMap
      val definitionNames = fragment.program.defs.collect {
        case definition if !publicDefinitions(definition.name) =>
          definition.name -> localName(fragment.identity, definition.name)
      }.toMap
      val rewriteType = LinkRewrites.renameTypes(functionNames, definitionNames)
      val functions = fragment.program.functions.map { function =>
        val rewritten = function.modifyAll[p.Type](rewriteType)
        LinkRewrites.renameFunction(functionNames, rewritten)
      }
      val definitions = fragment.program.defs.map { definition =>
        val rewritten = definition.modifyAll[p.Type](LinkRewrites.renameTypes(Map.empty, definitionNames))
        LinkRewrites.renameDefinition(definitionNames, rewritten)
      }
      p.Program(None, functions, definitions)
    }
    val declarationsByName = request.interface.declarations.groupBy(_.name)
    val (implementationErrors, functions) = isolated
      .flatMap(_.functions.map { function =>
        function.implements.fold(Nil -> function) { publicName =>
          val attempts =
            declarationsByName.getOrElse(publicName, Nil).map(composeImplementationDecl(function.decl, _))
          attempts.flatMap(_.toOption) match {
            case List(decl) => Nil -> function.copy(decl = decl, visibility = p.Function.Visibility.Exported)
            case matches =>
              val mismatch =
                s"implementation `${symbol(function.name)}` matches ${matches.size} public declarations for `${symbol(publicName)}`"
              val reasons = if (matches.isEmpty) attempts.flatMap(_.left.toOption.toList.flatten).distinct else Nil
              (mismatch :: reasons) -> function
          }
        }
      })
      .unzip
    val mergedFunctions = functions.groupBy(_.name)
    val functionConflictErrors = mergedFunctions.toList.flatMap { case (name, values) =>
      Option
        .when(!values.forall(_ == values.head))(
          s"package program contains conflicting function `${symbol(name)}`"
        )
        .toList
    }
    val definitions       = isolated.flatMap(_.defs)
    val mergedDefinitions = definitions.groupBy(_.name)
    val definitionConflictErrors = mergedDefinitions.toList.flatMap { case (name, values) =>
      Option
        .when(!values.forall(_ == values.head))(
          s"package program contains conflicting struct definition `${symbol(name)}`"
        )
        .toList
    }
    val program = p.Program(
      None,
      mergedFunctions.values.map(_.head).toList.sortBy(_.name.fqn.mkString(".")),
      mergedDefinitions.values.map(_.head).toList.sortBy(_.name.fqn.mkString("."))
    )
    val linkedInterface =
      if (!request.pruneUnimplementedDeclarations) request.interface
      else
        request.interface.copy(declarations = request.interface.declarations.filter { declaration =>
          program.functions.exists { implementation =>
            implementation.implements.contains(declaration.name) &&
            ProgramLinker.matchImplementation(implementation.decl, declaration).isRight
          }
        })
    val pkg = p.Package(linkedInterface, program)
    val allErrors =
      (identityErrors ::: implementationErrors.flatten ::: functionConflictErrors ::: definitionConflictErrors ::: validate(
        pkg
      )).distinct
    Either.cond(allErrors.isEmpty, pkg, allErrors)
  }
}
