package polyregion.ast

import polyregion.ast.PolyAST as p

private object CppInterfaceCodeGen {
  import InterfaceCodeGenSupport.*

  private val FallbackMarker = p.Conventions.InterfaceFallbackAnnotation
  private val ContextMarker  = p.Conventions.InterfaceContextAnnotation

  private val Keywords = Set(
    "alignas",
    "alignof",
    "and",
    "and_eq",
    "asm",
    "auto",
    "bitand",
    "bitor",
    "bool",
    "break",
    "case",
    "catch",
    "char",
    "char16_t",
    "char32_t",
    "class",
    "compl",
    "const",
    "constexpr",
    "const_cast",
    "continue",
    "decltype",
    "default",
    "delete",
    "do",
    "double",
    "dynamic_cast",
    "else",
    "enum",
    "explicit",
    "export",
    "extern",
    "false",
    "float",
    "for",
    "friend",
    "goto",
    "if",
    "inline",
    "int",
    "long",
    "mutable",
    "namespace",
    "new",
    "noexcept",
    "not",
    "not_eq",
    "nullptr",
    "operator",
    "or",
    "or_eq",
    "private",
    "protected",
    "public",
    "register",
    "reinterpret_cast",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "static_assert",
    "static_cast",
    "struct",
    "switch",
    "template",
    "this",
    "thread_local",
    "throw",
    "true",
    "try",
    "typedef",
    "typeid",
    "typename",
    "union",
    "unsigned",
    "using",
    "virtual",
    "void",
    "volatile",
    "wchar_t",
    "while",
    "xor",
    "xor_eq"
  )

  def identifier(value: String, what: String): String = {
    targetIdentifier(value, s"C++ $what", Keywords)
    if (value.startsWith("_")) fail(s"C++ $what identifier `$value` is reserved") else value
  }

  def pascalCase(name: String): String =
    name.split('_').view.filter(_.nonEmpty).map(word => word.head.toUpper +: word.tail).mkString

  def tpe(value: p.Type): String = value match {
    case p.Type.Float16           => fail("Float16 has no exact C++17 interfaceDef projection")
    case p.Type.Float32           => "float"
    case p.Type.Float64           => "double"
    case p.Type.IntU8             => "std::uint8_t"
    case p.Type.IntU16            => "std::uint16_t"
    case p.Type.IntU32            => "std::uint32_t"
    case p.Type.IntU64            => "std::uint64_t"
    case p.Type.IntS8             => "std::int8_t"
    case p.Type.IntS16            => "std::int16_t"
    case p.Type.IntS32            => "std::int32_t"
    case p.Type.IntS64            => "std::int64_t"
    case p.Type.Bool1             => "bool"
    case p.Type.Unit0             => "void"
    case p.Type.Var(name, _)      => identifier(name, "type variable")
    case p.Type.Struct(name, Nil) => s"::${name.fqn.map(identifier(_, "type")).mkString("::")}"
    case p.Type.Struct(name, args) =>
      s"::${name.fqn.map(identifier(_, "type")).mkString("::")}<${args.map(tpe(_)).mkString(", ")}>"
    case p.Type.Ptr(comp, _)  => s"${tpe(comp)} *"
    case p.Type.Arr(_, _, _)  => fail("C++ array types require a parameter declarator")
    case p.Type.Nothing       => fail("PolyAST Nothing has no C++ interfaceDef projection")
    case p.Type.Exec(_, _, _) => fail("callable types are projected as named C++ template parameters")
    case p.Type.FnRef(name)   => fail(s"function reference `${name.fqn.mkString(".")}` has no C++ projection")
  }

  private def parameter(arg: p.Arg): String = arg.named.tpe match {
    case p.Type.Exec(_, _, _) => s"${pascalCase(arg.named.symbol)} ${arg.named.symbol}"
    case p.Type.Ptr(comp, _) =>
      val component = arg.boundary.map(_.access) match {
        case Some(p.Arg.Access.Read) => s"const ${tpe(comp)}"
        case _                       => tpe(comp)
      }
      s"$component *${arg.named.symbol}"
    case p.Type.Arr(comp, length, _) => s"${tpe(comp)} (&${arg.named.symbol})[$length]"
    case other                       => s"${tpe(other)} ${arg.named.symbol}"
  }

  private def callableCheck(arg: p.Arg): List[String] = arg.named.tpe match {
    case p.Type.Exec(tpeVars, _, _) if tpeVars.nonEmpty =>
      fail(s"generic callable argument `${arg.named.symbol}` is not supported yet")
    case p.Type.Exec(_, args, rtn) =>
      val invokeArgs =
        (s"${pascalCase(arg.named.symbol)} &" :: args.map(arg => "const " + tpe(arg) + " &")).mkString(", ")
      List(
        s"static_assert(std::is_same_v<std::invoke_result_t<$invokeArgs>, ${tpe(rtn)}>, \"callable signature mismatch\");"
      )
    case _ => Nil
  }

  private def declaration(
      interfaceDef: p.Interface,
      annotationMacro: String,
      fallbackMacro: String,
      implementationMacro: String,
      decl: p.FunctionDecl,
      withContext: Boolean
  ): String = {
    decl.rtn match {
      case p.Type.Ptr(_, _) | p.Type.Arr(_, _, _) => fail(s"interface return type is not supported yet: ${decl.rtn}")
      case _                                      => ()
    }
    val callableTemplates = decl.args.collect {
      case arg if arg.named.tpe.isExec =>
        s"class ${pascalCase(arg.named.symbol)}"
    }
    val templates = decl.tpeVars.map(variable => s"class ${variable.name}") ++ callableTemplates
    if (templates.distinct.size != templates.size)
      fail(s"declaration `${decl.name.fqn.mkString(".")}` has colliding C++ template parameters")
    val template   = if (templates.nonEmpty) s"template <${templates.mkString(", ")}> //\n" else ""
    val contextArg = Option.when(withContext)(ContextParameter).toList
    val forwarded  = (decl.name.last :: (contextArg ++ decl.args.map(_.named.symbol))).mkString(", ")
    val body = (decl.args.flatMap(callableCheck(_)) :+ s"$implementationMacro($forwarded);")
      .map(s => s"  $s")
      .mkString("\n")
    val parameters = contextArg.map(name => s"void *$name") ++ decl.args.map(parameter(_))
    val markers =
      s"""$annotationMacro("${marker(interfaceDef, decl)}")""" +
        (if (withContext) s""" $annotationMacro("$ContextMarker")""" else "")
    s"""$template$markers $fallbackMacro //
       |inline ${tpe(decl.rtn)} ${decl.name.last}(${parameters.mkString(", ")}) {
       |$body
       |}""".stripMargin
  }

  def apply(interfaceDef: p.Interface, contextOverloads: Boolean): String = {
    val decls = declarations(interfaceDef)
    validatePortableOverloads(decls, "C++")
    if (contextOverloads) validateContextName(decls)
    interfaceDef.name.fqn.foreach(identifier(_, "namespace"))
    decls.foreach { decl =>
      identifier(decl.name.last, "function")
      decl.tpeVars.foreach(variable => identifier(variable.name, "type variable"))
      decl.args.foreach(arg => identifier(arg.named.symbol, "parameter"))
      decl.args
        .collect {
          case arg if arg.named.tpe.isExec =>
            pascalCase(arg.named.symbol)
        }
        .foreach(identifier(_, "callable template"))
    }
    val macroPrefix         = s"POLYREGION_${interfaceDef.name.fqn.mkString("_").toUpperCase(java.util.Locale.ROOT)}"
    val annotationMacro     = s"${macroPrefix}_ANNOTATE"
    val implementationMacro = s"${macroPrefix}_IMPLEMENT"
    val fallbackMacro       = s"${macroPrefix}_FALLBACK"
    val body = decls
      .flatMap(decl =>
        (false :: Option.when(contextOverloads)(true).toList).map(withContext =>
          declaration(interfaceDef, annotationMacro, fallbackMacro, implementationMacro, decl, withContext)
        )
      )
      .mkString("\n\n")
    s"""#pragma once
       |
       |#include <cstdint>
       |#include <type_traits>
       |
       |#if defined(__clang__)
       |#define $annotationMacro(value) [[clang::annotate(value)]]
       |#else
       |#define $annotationMacro(value)
       |#endif
       |
       |#pragma push_macro("$implementationMacro")
       |#ifdef $implementationMacro
       |#define $fallbackMacro $annotationMacro("$FallbackMarker")
       |#else
       |#define $fallbackMacro
       |#if defined(_MSC_VER) && !defined(__clang__)
       |#define $implementationMacro(function, ...) (__debugbreak(), __assume(0))
       |#else
       |#define $implementationMacro(function, ...) __builtin_trap()
       |#endif
       |#endif
       |
       |namespace ${interfaceDef.name.fqn.mkString("::")} {
       |
       |$body
       |
       |} // namespace ${interfaceDef.name.fqn.mkString("::")}
       |
       |#undef $fallbackMacro
       |#undef $annotationMacro
       |
       |#pragma pop_macro("$implementationMacro")
       |""".stripMargin
  }
}
