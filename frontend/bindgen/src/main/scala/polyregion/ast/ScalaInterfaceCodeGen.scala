package polyregion.ast

import polyregion.ast.PolyAST as p

private object ScalaInterfaceCodeGen {
  import InterfaceCodeGenSupport.*

  private val ProjectedBuiltinTypes = Set("Array", "Boolean", "Byte", "Double", "Float", "Int", "Long", "Short", "Unit")

  private val Keywords = Set(
    "abstract",
    "case",
    "catch",
    "class",
    "def",
    "do",
    "else",
    "enum",
    "export",
    "extends",
    "false",
    "final",
    "finally",
    "for",
    "forSome",
    "given",
    "if",
    "implicit",
    "import",
    "lazy",
    "match",
    "new",
    "null",
    "object",
    "opaque",
    "open",
    "override",
    "package",
    "private",
    "protected",
    "return",
    "sealed",
    "super",
    "then",
    "this",
    "throw",
    "trait",
    "transparent",
    "true",
    "try",
    "type",
    "val",
    "var",
    "while",
    "with",
    "yield",
    "_"
  )

  private def identifier(value: String, what: String): String =
    targetIdentifier(value, s"Scala $what", Keywords)

  private def tpe(value: p.Type): String = value match {
    case p.Type.Float32             => "Float"
    case p.Type.Float64             => "Double"
    case p.Type.IntS8               => "Byte"
    case p.Type.IntS16              => "Short"
    case p.Type.IntS32              => "Int"
    case p.Type.IntS64              => "Long"
    case p.Type.Bool1               => "Boolean"
    case p.Type.Unit0               => "Unit"
    case p.Type.Var(name, _)        => name
    case p.Type.Struct(name, Nil)   => s"_root_.${name.fqn.map(identifier(_, "type")).mkString(".")}"
    case p.Type.Ptr(comp, _)        => s"Array[${tpe(comp)}]"
    case p.Type.Arr(comp, _, _)     => s"Array[${tpe(comp)}]"
    case p.Type.Exec(Nil, Nil, rtn) => s"() => ${tpe(rtn)}"
    case p.Type.Exec(Nil, List(arg), rtn) =>
      val parameter = arg match {
        case p.Type.Exec(_, _, _) => s"(${tpe(arg)})"
        case _                    => tpe(arg)
      }
      s"$parameter => ${tpe(rtn)}"
    case p.Type.Exec(Nil, args, rtn) => s"(${args.map(tpe(_)).mkString(", ")}) => ${tpe(rtn)}"
    case p.Type.Exec(_, _, _)        => fail("generic callable types are not supported by the Scala projection yet")
    case other                       => fail(s"type has no exact Scala interface projection: $other")
  }

  private def render(prefix: String, parameters: List[String], suffix: String): String = {
    val inline = s"$prefix${parameters.mkString(", ")}$suffix"
    if (inline.length <= 120) inline
    else s"$prefix\n${parameters.map("      " + _).mkString(",\n")}\n  $suffix"
  }

  private val CurrentContext = "Context.current()"

  private val ContextImport = "polyregion.jvm.runtime.Context"

  private val LaunchImport = "polyregion.scalalang.launch"

  private val CallsPerPart = 24

  private def simpleName(qualified: String): String = qualified.substring(qualified.lastIndexOf('.') + 1)

  private def signature(decl: p.FunctionDecl, context: Option[String], mirror: Boolean): String = {
    val tpeVars = if (decl.tpeVars.nonEmpty) decl.tpeVars.map(_.name).mkString("[", ", ", "]") else ""
    val parameters = context.map(tpe => s"$ContextParameter: $tpe").toList ++ decl.args.map { arg =>
      val modifier = arg.named.tpe match {
        case p.Type.Exec(_, _, _) if !mirror => "inline "
        case _                               => ""
      }
      s"$modifier${arg.named.symbol}: ${tpe(arg.named.tpe)}"
    }
    val keyword = if (mirror) "def" else "inline def"
    render(s"  $keyword ${decl.name.last}$tpeVars(", parameters, s"): ${tpe(decl.rtn)} =")
  }

  private def declaration(interfaceDef: p.Interface, decl: p.FunctionDecl, context: Option[String]): String = {
    val arguments = (if (context.isDefined) ContextParameter else CurrentContext) :: decl.args.map(_.named.symbol)
    s"""  @compileTimeOnly("${marker(interfaceDef, decl)}")
       |${signature(decl, context, mirror = false)}
       |${launchCall(interfaceDef, decl, arguments)}""".stripMargin
  }

  private def launchCall(interfaceDef: p.Interface, decl: p.FunctionDecl, arguments: List[String]): String = {
    val prefix =
      s"    launch.call[${tpe(decl.rtn)}](\"${interfaceIdentity(interfaceDef, decl)}\", "
    val inline = s"$prefix${arguments.mkString(", ")})"
    if (inline.length <= 120) inline
    else
      s"    launch.call[${tpe(decl.rtn)}](\n      \"${interfaceIdentity(interfaceDef, decl)}\",\n${arguments
          .map("      " + _)
          .mkString(",\n")}\n    )"
  }

  private def linearisedStub(decl: p.FunctionDecl, context: Option[String], rank: Int): String = {
    val tpeVars  = if (decl.tpeVars.nonEmpty) decl.tpeVars.map(_.name).mkString("[", ", ", "]") else ""
    val dims     = extents(rank)
    val total    = dims.tail.foldLeft(dims.head)((acc, dim) => s"math.multiplyExact($acc, $dim)")
    val ctxParam = context.map(tpe => s"$ContextParameter: $tpe").toList
    val ctxArg   = Option.when(context.isDefined)(ContextParameter).toList
    val rest     = decl.args.tail
    val parameters = ctxParam ++ dims.map(d => s"$d: Long") ++ rest.map { arg =>
      arg.named.tpe match {
        case p.Type.Exec(Nil, List(p.Type.IntS64), rtn) =>
          s"inline ${arg.named.symbol}: (${List.fill(rank)("Long").mkString(", ")}) => ${tpe(rtn)}"
        case other @ p.Type.Exec(_, _, _) => s"inline ${arg.named.symbol}: ${tpe(other)}"
        case other                        => s"${arg.named.symbol}: ${tpe(other)}"
      }
    }
    val arguments = ctxArg ++ (total :: rest.map { arg =>
      arg.named.tpe match {
        case p.Type.Exec(Nil, List(p.Type.IntS64), _) =>
          s"($LinearIndex: Long) => ${arg.named.symbol}(${linearisedIndices(rank).mkString(", ")})"
        case _ => arg.named.symbol
      }
    })
    val signature = render(s"  inline def ${decl.name.last}$tpeVars(", parameters, s"): ${tpe(decl.rtn)} =")
    val positionalExtents =
      if (rank < 3) "" else "  @SuppressWarnings(Array(\"scalafix:PublicSignatures.primitive-run\"))\n"
    s"""$positionalExtents$signature
       |${call("    ", decl.name.last, arguments)}""".stripMargin
  }

  private def task(decl: p.FunctionDecl, context: Option[String]): String = {
    val parameters = context.map(tpe => s"$ContextParameter: $tpe").toList :+ "inline body: () => Unit"
    val arguments  = Option.when(context.isDefined)(ContextParameter).toList ++ List("1L", "(_: Long) => body()")
    s"""${render("  inline def task(", parameters, "): Unit =")}
       |    ${decl.name.last}(${arguments.mkString(", ")})""".stripMargin
  }

  private def validated(interfaceDef: p.Interface, region: Boolean): List[p.FunctionDecl] = {
    val decls = declarations(interfaceDef)
    validatePortableOverloads(decls, "Scala")
    if (region) validateRegionNames(decls)
    decls.foreach { decl =>
      identifier(decl.name.last, "method")
      decl.tpeVars.foreach { variable =>
        val name = variable.name
        identifier(name, "type variable")
        if (ProjectedBuiltinTypes(name))
          fail(s"Scala type variable `$name` shadows a projected built-in type")
      }
      decl.args.foreach(arg => identifier(arg.named.symbol, "parameter"))
    }
    decls
  }

  def signatures(interfaceDef: p.Interface, objectName: String): String = {
    identifier(objectName, "object")
    val body = validated(interfaceDef, region = true)
      .map(decl => s"${signature(decl, None, mirror = true)}\n    ???")
      .mkString("\n\n")
    s"""object $objectName {
       |
       |$body
       |}
       |""".stripMargin
  }

  def apply(interfaceDef: p.Interface, config: ScalaConfig): String = {
    if (config.packageName.isEmpty) fail("Scala package name is empty")
    config.packageName.split('.').foreach(identifier(_, "package"))
    identifier(config.objectName, "object")
    val decls    = validated(interfaceDef, region = config.region.nonEmpty)
    val contexts = None :: config.region.map(region => Some(simpleName(region.contextType))).toList
    val stubs    = decls.flatMap(decl => contexts.map(declaration(interfaceDef, decl, _)))
    val linearisedStubs = config.region.toList.flatMap { _ =>
      decls.view
        .filter(isIndexed(_))
        .flatMap(decl => contexts.flatMap(context => Ranks.map(linearisedStub(decl, context, _))))
        .toList
        ++ decls.view.filter(isTask(_)).flatMap(decl => contexts.map(task(decl, _))).toList
    }
    val body = (stubs ++ linearisedStubs).mkString("\n\n")
    val projectImports =
      (Set(LaunchImport, ContextImport) ++ config.region.map(_.contextType)).toList.sorted.map(i => s"import $i")
    val suppressions =
      if (config.suppressed.isEmpty) ""
      else config.suppressed.map(rule => s"\"$rule\"").mkString("@SuppressWarnings(Array(", ", ", "))\n")
    s"""package ${config.packageName}
       |
       |${projectImports.mkString("\n")}
       |
       |import scala.annotation.compileTimeOnly
       |
       |${suppressions}object ${config.objectName} {
       |
       |$body
       |}
       |""".stripMargin
  }

  private val SampleProfiles = List(
    "Int"    -> "0",
    "Long"   -> "0L",
    "Float"  -> "0.0f",
    "Double" -> "0.0"
  )

  private def sampleZero(tpe: p.Type, profile: Map[String, (String, String)]): String = tpe match {
    case p.Type.Var(name, _) => profile(name)._2
    case p.Type.Unit0        => "()"
    case p.Type.Bool1        => "false"
    case p.Type.IntS32       => "0"
    case p.Type.IntS64       => "0L"
    case p.Type.Float32      => "0.0f"
    case p.Type.Float64      => "0.0"
    case other               => fail(s"no Scala sample value for $other")
  }

  private def sampleTypeName(tpe: p.Type, profile: Map[String, (String, String)]): String = tpe match {
    case p.Type.Var(name, _) => profile(name)._1
    case other               => ScalaInterfaceCodeGen.tpe(other)
  }

  private def indexParameters(rank: Int): String = List.fill(rank)("_: Long").mkString(", ")

  private def call(indent: String, prefix: String, args: List[String]): String = {
    val inline = s"$indent$prefix(${args.mkString(", ")})"
    if (inline.length <= 120) inline else s"$indent$prefix(\n${args.map(s"$indent  " + _).mkString(",\n")}\n$indent)"
  }

  private def sampleArgument(tpe: p.Type, profile: Map[String, (String, String)]): String = tpe match {
    case p.Type.Exec(_, args, rtn) =>
      val parameters = args.map(arg => s"_: ${sampleTypeName(arg, profile)}")
      s"(${parameters.mkString(", ")}) => ${sampleZero(rtn, profile)}"
    case other => sampleZero(other, profile)
  }

  def compileTest(interfaceDef: p.Interface, config: ScalaConfig, objectName: String): String = {
    val decls = declarations(interfaceDef)
    identifier(objectName, "object")
    val contexts = None :: config.region.map(region => Some(simpleName(region.contextType))).toList
    val calls = for {
      decl <- decls
      profile <- decl.tpeVars match {
        case Nil => List(Map.empty[String, (String, String)])
        case vars =>
          vars
            .foldRight(List(List.empty[(String, (String, String))])) { (variable, tails) =>
              for {
                prim <- SampleProfiles
                tail <- tails
              } yield (variable.name -> prim) :: tail
            }
            .map(_.toMap)
      }
      context <- contexts
    } yield {
      val shown   = decl.tpeVars.map(variable => s"${variable.name}=${profile(variable.name)._1}")
      val label   = (shown ++ context.map(_ => ContextParameter)).mkString(": ")
      val comment = s"      // ${decl.name.last}${if (label.isEmpty) "" else s": $label"}"
      val args = Option.when(context.isDefined)(ContextParameter).toList ++ decl.args.map(arg =>
        sampleArgument(arg.named.tpe, profile)
      )
      s"$comment\n${call("      ", s"${config.objectName}.${decl.name.last}", args)}"
    }
    val linearised = config.region.toList.flatMap { _ =>
      val indexedCalls = for {
        decl <- decls
        if isIndexed(decl)
        profile = decl.tpeVars.map(variable => variable.name -> ("Int", "0")).toMap
        rank    <- Ranks
        context <- contexts
      } yield {
        val args =
          Option.when(context.isDefined)(ContextParameter).toList ++ List.fill(rank)("0L") ++ decl.args.tail.map { arg =>
            arg.named.tpe match {
              case callable if isIndexCallable(callable) =>
                val rtn = callable match { case p.Type.Exec(_, _, rtn) => rtn; case other => other }
                s"(${indexParameters(rank)}) => ${sampleZero(rtn, profile)}"
              case other => sampleArgument(other, profile)
            }
          }
        s"      // ${decl.name.last}: rank $rank\n${call("      ", s"${config.objectName}.${decl.name.last}", args)}"
      }
      val taskCalls = for {
        decl <- decls
        if isTask(decl)
        context <- contexts
      } yield {
        val args = Option.when(context.isDefined)(ContextParameter).toList :+ "() => ()"
        s"      // task\n      ${config.objectName}.task(${args.mkString(", ")})"
      }
      indexedCalls ++ taskCalls
    }
    val parameter = config.region.fold("")(region => s"$ContextParameter: ${simpleName(region.contextType)}")
    val argument  = config.region.fold("")(_ => ContextParameter)
    val parts = (calls ++ linearised).grouped(CallsPerPart).toList.zipWithIndex.map { (group, index) =>
      s"""  private object Part$index {
         |    def compile($parameter): Unit = CompileTest.erase {
         |${group.mkString("\n\n")}
         |    }
         |  }""".stripMargin
    }
    val dispatch = parts.indices.map(index => s"    Part$index.compile($argument)").mkString("\n")
    val imports  = config.region.fold("")(region => s"import ${region.contextType}\n\n")
    s"""package ${config.packageName}
       |
       |${imports}object $objectName {
       |  def compile($parameter): Unit = {
       |$dispatch
       |  }
       |
       |${parts.mkString("\n\n")}
       |}
       |""".stripMargin
  }
}
