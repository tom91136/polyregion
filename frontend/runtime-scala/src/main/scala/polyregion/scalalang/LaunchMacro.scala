package polyregion.scalalang

import cats.syntax.all.*
import polyregion.ast.ScalarTypes.JvmPrim
import polyregion.ast.{PolyAST as p, *}
import polyregion.bytecode.ReflectedArrays
import polyregion.jvm.marshal.{Marshal, TypeLayout}
import polyregion.jvm.runtime as rt
import polyregion.launch.{Assembly, CompileOptions, LoweredCallable, Operand}

import java.util.concurrent.atomic.AtomicLong
import scala.quoted.*
import scala.util.chaining.*

object LaunchMacro {

  private val Counter = AtomicLong(0)

  case class Argument(expr: Expr[Any], kind: Kind)

  enum Kind {
    case Callable
    case Scalar(prim: JvmPrim)
    case Array(element: JvmPrim, reflected: Boolean)
  }

  private def prims(using q: Quotes): List[(q.reflect.TypeRepr, JvmPrim)] = {
    import q.reflect.*
    ScalarTypes.JvmPrims.map(prim => Symbol.requiredClass(s"scala.${prim.name.capitalize}").typeRef -> prim)
  }

  private def reflected(using q: Quotes): List[(q.reflect.TypeRepr, JvmPrim)] = {
    import q.reflect.*
    ReflectedArrays.Elements.toList.flatMap { (qualified, element) =>
      ScalarTypes.jvmPrimOf(element).map(Symbol.requiredClass(qualified).typeRef -> _)
    }
  }

  private def classify(using q: Quotes)(expr: Expr[Any]): Result[Argument] = {
    import q.reflect.*
    val tpe = expr.asTerm.tpe.widen.dealias.simplified
    def array(of: TypeRepr) = prims.collectFirst {
      case (repr, prim) if TypeRepr.of[Array].appliedTo(repr) =:= of => Kind.Array(prim, reflected = false)
    }
    if (tpe.typeSymbol.fullName.startsWith("scala.Function")) Argument(expr, Kind.Callable).success
    else
      prims
        .collectFirst { case (repr, prim) if tpe <:< repr => Kind.Scalar(prim) }
        .orElse(array(tpe))
        .orElse(
          reflected.collectFirst { case (repr, element) if tpe <:< repr => Kind.Array(element, reflected = true) }
        )
        .map(Argument(expr, _))
        .toRight(CompilerException(s"launch argument of type ${tpe.show} is not supported"))
  }

  def generate[R: Type](identity: Expr[String], context: Expr[rt.Context], args: Expr[Seq[Any]])(using
      q: Quotes
  ): Expr[R] = {
    val Q = Quoted(q)
    import q.reflect.*
    val result = for {
      qualified <- identity.value.toRight(CompilerException("launch identity is not a constant"))
      launched  <- Assembly.Identity.parse(qualified)
      exprs <- args match {
        case Varargs(xs) => xs.toList.success
        case _           => "launch arguments are not a literal sequence".fail
      }
      arguments <- exprs.traverse(expr => classify(expr))
      options   <- CompileOptions.fromSettings(CompileOptions.macroSettings).leftMap(CompilerException(_))
      generated <- build[R](using Q)(launched, context, arguments, options)
    } yield generated
    result.fold(
      error => report.errorAndAbort(Option(error.getMessage).getOrElse(error.toString)),
      generated => generated
    )
  }

  private def build[R: Type](using
      q: Quoted
  )(
      identity: Assembly.Identity,
      context: Expr[rt.Context],
      arguments: List[Argument],
      options: CompileOptions
  ): Result[Expr[R]] = {
    given Quotes  = q.underlying
    val id        = Counter.getAndIncrement()
    val entryName = s"__polyregion_scala_launch_${id}_${System.nanoTime().toHexString}"
    val log       = RenderedLog("")
    for {
      operands <- arguments.zipWithIndex.traverse {
        case (Argument(_, Kind.Scalar(prim)), _)      => Operand.Scalar(prim).success
        case (Argument(_, Kind.Array(element, _)), _) => Operand.Array(element).success
        case (Argument(expr, Kind.Callable), index) =>
          compileCallable(log, options, s"${entryName}_callable$index", expr).map(Operand.Callable(_))
      }
      result  <- returnType(Type.of[R])
      bundles <- Assembly.link(options, entryName, identity, operands, result)
    } yield emit[R](context, entryName, arguments.zip(operands), bundles, result)
  }

  private def returnType(using q: Quotes)(tpe: Type[?]): Result[Option[JvmPrim]] = {
    import q.reflect.*
    val repr = TypeRepr.of(using tpe).widen.dealias
    if (repr =:= TypeRepr.of[Unit]) None.success
    else
      prims
        .collectFirst { case (r, prim) if repr =:= r => prim }
        .map(Some(_))
        .toRight(CompilerException(s"launch result type ${repr.show} is not supported"))
  }

  case class Lambda(entry: p.Function, program: p.Program, captured: List[(p.Named, Argument)])

  // linking wants a definition for every parent, and a trait without fields has none
  private def withParents(defs: List[p.StructDef]): List[p.StructDef] = {
    val known = defs.map(_.name).toSet
    defs ::: defs
      .flatMap(_.parents.filterNot(parent => known.contains(parent.name)))
      .distinctBy(_.name)
      .map(parent =>
        p.StructDef(parent.name, parent.args.indices.toList.map[p.Type.Var](i => p.Type.Var(s"T$i")), Nil, Nil)
      )
  }

  def lower(using q: Quoted)(log: Log, options: CompileOptions, expr: Expr[Any]): Result[Lambda] =
    Compiler.compileExpr(log, expr, StdLibMirrors.Tables, options, callable = true).flatMap { (captures, _, programs) =>
      for {
        program <-
          if (programs.map(_._2).distinct.size == 1) programs.head._2.success
          else "a launch callable resolves interface calls differently per target, which is not supported".fail
        entry <- program.entry.toRight(CompilerException("callable has no entry"))
        objects = entry.moduleCaptures.map(_.named.tpe.repr).mkString("`", "`, `", "`")
        _ <-
          if (entry.moduleCaptures.nonEmpty)
            s"a launched function cannot read the variables or private vals of another object, bind them to local vals before the launch: $objects".fail
          else ().success
        captured <- captures.traverse { (named, term) =>
          classify(using q.underlying)(term.asExpr).flatMap {
            case Argument(_, Kind.Callable) => s"callable capture of type ${term.tpe.show} is not supported".fail
            case value                      => (named -> value).success
          }
        }
      } yield Lambda(entry, program.copy(defs = withParents(program.defs)), captured)
    }

  private def compileCallable(using
      Quoted
  )(
      log: Log,
      options: CompileOptions,
      symbol: String,
      expr: Expr[Any]
  ): Result[LoweredCallable[Argument]] =
    lower(log, options, expr).flatMap { case Lambda(entry, program, captured) =>
      val named = captured.map(_._1)
      for {
        environment <- Option
          .when(named.nonEmpty)(p.StructDef(p.Sym(s"${symbol}_env"), Nil, named, Nil))
          .traverse(LoweredCallable.Environment.of(_, Nil, options, captured))
        receiver = environment
          .map(e => p.Arg(p.Named("this", p.Type.Ptr(p.Type.Struct(e.definition.name, Nil), p.Type.Space.Global))))
        loads = environment.toList.flatMap { e =>
          val self = p.Named("this", p.Type.Ptr(p.Type.Struct(e.definition.name, Nil), p.Type.Space.Global))
          named.map(capture =>
            p.Stmt.Var(
              capture,
              Some(
                p.Expr.Alias(p.Term.Select(self, List(p.PathStep.Deref, p.PathStep.Field(capture.symbol)), capture.tpe))
              )
            )
          )
        }
      } yield LoweredCallable(
        entry.copy(
          decl = entry.decl
            .copy(name = p.Sym(symbol), receiver = receiver, termCaptures = Nil, affinity = p.Function.Affinity.Host),
          body = loads ::: entry.body,
          visibility = p.Function.Visibility.Internal,
          convention = p.CallConvention.RegularCall
        ),
        program.functions,
        environment,
        program.defs,
        result = None,
        layouts = Nil,
        codecs = Nil
      )
    }

  @SuppressWarnings(Array("bonsai:as-instance-of"))
  private def emit[R: Type](using
      Quotes
  )(
      context: Expr[rt.Context],
      entryName: String,
      arguments: List[(Argument, Operand[Argument])],
      bundles: List[Assembly.Linked],
      result: Option[JvmPrim]
  ): Expr[R] = {
    val entry   = Expr(entryName)
    val layouts = TypeLayout.encodeAll(java.util.List.of())
    val bundleExprs = bundles.map { case Assembly.Linked(program, bytes, bundle) =>
      val chunks = polyregion.jvm.Binary.encode(bytes).toList.map(Expr(_))
      '{
        LaunchRuntime.bundle(
          ${ Expr(program) },
          ${ Expr.ofList(chunks) }.toArray,
          ${ Expr(bundle.remoteModules.isEmpty) }
        )
      }
    }
    def staged(marshal: Expr[Marshal]): List[Expr[LaunchRuntime.Arg]] = arguments.flatMap {
      case (Argument(expr, Kind.Scalar(prim)), _) =>
        Some('{ LaunchRuntime.scalar($marshal, ${ Expr(prim.code) }, $expr) })
      case (Argument(expr, Kind.Array(_, false)), _) =>
        Some('{ LaunchRuntime.array($marshal, ${ expr.asExprOf[Array[?]] }) })
      case (Argument(expr, Kind.Array(_, true)), _) =>
        Some('{ LaunchRuntime.reflected(${ expr.asExprOf[rt.ReflectedArray] }) })
      case (Argument(_, Kind.Callable), operand) =>
        operand.callable.flatMap(_.environment).map(environment(marshal, _))
    }
    '{
      val ctx     = $context
      val site    = LaunchRuntime.site($entry, ${ Expr.ofList(bundleExprs) }.toArray, ${ Expr(layouts) })
      val marshal = LaunchRuntime.marshal(site, ctx)
      try {
        val args = ${ Expr.ofList(staged('marshal)) }
        ${
          result match {
            case None =>
              '{
                LaunchRuntime.invoke(ctx, site, marshal, args.toArray)
                ().asInstanceOf[R]
              }
            case Some(prim) =>
              '{
                val cell = LaunchRuntime.cell(marshal, ${ Expr(prim.code) })
                LaunchRuntime.invoke(ctx, site, marshal, (args :+ cell).toArray)
                cell.read.asInstanceOf[R]
              }
          }
        }
      } finally marshal.close()
    }
  }

  private def environment(using
      Quotes
  )(
      marshal: Expr[Marshal],
      env: LoweredCallable.Environment[Argument]
  ): Expr[LaunchRuntime.Arg] =
    env.fields
      .foldLeft('{ LaunchRuntime.environment($marshal, ${ Expr(env.size) }) }) {
        case (builder, (offset, Argument(value, kind))) =>
          val at = Expr(offset)
          kind match {
            case Kind.Scalar(prim)    => '{ $builder.scalar($at, ${ Expr(prim.code) }, $value) }
            case Kind.Array(_, false) => '{ $builder.array($at, ${ value.asExprOf[Array[?]] }) }
            case Kind.Array(_, true)  => '{ $builder.reflected($at, ${ value.asExprOf[rt.ReflectedArray] }) }
            case Kind.Callable        => builder
          }
      }
      .pipe(builder => '{ $builder.done })
}
