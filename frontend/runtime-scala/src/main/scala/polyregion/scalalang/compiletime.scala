package polyregion.scalalang

import cats.syntax.all.*
import polyregion.ast.pass.{CellReferences, Devirtualise}
import polyregion.ast.{PolyAST as p, *}
import polyregion.jvm.twin.{Layout, Marshal}
import polyregion.javalang.TwinEmitter
import polyregion.jvm.{compiler as ct, runtime as rt}
import polyregion.twin.StructLayouts
import polyregion.scalalang as srt

import java.nio.file.Paths
import java.nio.{ByteBuffer, ByteOrder}
import java.util.concurrent.atomic.{AtomicLong, AtomicReference}
import scala.annotation.{compileTimeOnly, tailrec}
import scala.collection.immutable.VectorMap
import scala.collection.mutable.ArrayBuffer
import scala.jdk.CollectionConverters.*
import scala.quoted.*
import scala.util.Try

@compileTimeOnly("This class only exists at compile-time to expose offload methods")
@SuppressWarnings(Array("bonsai:data-clump"))
object compiletime {
  import Env.debug

  inline def showExpr(inline x: Any): Any = ${ showExprImpl('x) }
  def showExprImpl(x: Expr[Any])(using q: Quotes): Expr[Any] = {
    import q.reflect.*
    given Printer[Tree] = Printer.TreeAnsiCode
    println(x.show)
//    pprint.pprintln(x.asTerm) // term => AST

    implicit val Q = Quoted(q)
    val is = Q.collectTree(x.asTerm) {
      case s: Q.Select => s :: Nil
      case s: Q.Ident  => s :: Nil
      case _           => Nil
    }
    println("===")
    println(s"IS=${is
        .filter(x => x.symbol.isDefDef || true)
        .reverse
        .map(x => x -> x.tpe.dealias.widenTermRefByName.simplified)
        .map((x, tpe) => s"-> $x : ${x.show} `${x.symbol.fullName}` : ${tpe.show}\n\t${tpe}")
        .mkString("\n")}")
    println("===")
    x
  }

  inline def showTpe[B]: Unit = ${ showTpeImpl[B] }
  def showTpeImpl[B: Type](using q: Quotes): Expr[Unit] = {
    import q.reflect.*
    println(">>" + TypeRepr.of[B].typeSymbol.tree.show)
    println(">>" + TypeRepr.of[B].widenTermRefByName.dealias.typeSymbol.tree.show)
//    import pprint.*
//    pprint.pprintln(TypeRepr.of[B].typeSymbol)
    '{}
  }

  private case class ReifiedConfig(name: String, target: ct.Target, arch: String, opt: ct.Opt)

  private def reifiedConfigs(compiler: ct.Compiler, config: LaunchConfig): Result[List[ReifiedConfig]] =
    config.targets.traverse { case LaunchConfig.DeviceTarget(name, arch) =>
      Either
        .catchNonFatal(compiler.targetByName(name))
        .map(target => ReifiedConfig(name, target, arch, config.opt))
    }

  private inline def checked(e: Result[Expr[Unit]]): Expr[Unit] = e match {
    case Left(e)  => throw e
    case Right(x) => x
  }

  private def binaryChunksExpr(bytes: Array[Byte])(using q: Quotes): Expr[Array[String]] = {
    val chunks = polyregion.jvm.Binary.encode(bytes).toList.map(Expr(_))
    '{ ${ Expr.ofList(chunks) }.toArray }
  }

  private def binaryExpr(bytes: Array[Byte])(using q: Quotes): Expr[Array[Byte]] =
    '{ polyregion.jvm.Binary.decode(${ binaryChunksExpr(bytes) }) }

  inline def offload0(inline ctx: rt.Context, inline cb: Callback[Unit])(
      inline f: Any
  ): Unit = ${ generate0('ctx, 'f, 'cb) }
  private def generate0(using
      q: Quotes
  )(ctx: Expr[rt.Context], f: Expr[Any], cb: Expr[Callback[Unit]]) =
    checked(generate(using Quoted(q))(ctx, f, '{ rt.Dim3(1, 1, 1) }, cb))

  inline def offload1(
      inline ctx: rt.Context,
      inline rangeX: Range,
      inline cb: Callback[Unit]
  )(
      inline f: Any
  ): Unit = ${ generate1('ctx, 'f, 'rangeX, 'cb) }
  private def generate1(using
      q: Quotes
  )(ctx: Expr[rt.Context], f: Expr[Any], rangeX: Expr[Range], cb: Expr[Callback[Unit]]) =
    checked(generate(using Quoted(q))(ctx, f, '{ rt.Dim3($rangeX.size, 1, 1) }, cb))

  inline def offload2(
      inline ctx: rt.Context,
      inline rangeX: Range,
      inline rangeY: Range,
      inline cb: Callback[Unit]
  )(inline f: Any): Unit = ${ generate2('ctx, 'f, 'rangeX, 'rangeY, 'cb) }
  private def generate2(using
      q: Quotes
  )(
      ctx: Expr[rt.Context],
      f: Expr[Any],
      rangeX: Expr[Range],
      rangeY: Expr[Range],
      cb: Expr[Callback[Unit]]
  ) = checked(
    generate(using Quoted(q))(ctx, f, '{ rt.Dim3($rangeX.size, $rangeY.size, 1) }, cb)
  )

  inline def offload3(
      inline ctx: rt.Context,
      inline rangeX: Range,
      inline rangeY: Range,
      inline rangeZ: Range,
      inline cb: Callback[Unit]
  )(inline f: Any): Unit = ${ generate3('ctx, 'f, 'rangeX, 'rangeY, 'rangeZ, 'cb) }
  private def generate3(using
      q: Quotes
  )(
      ctx: Expr[rt.Context],
      f: Expr[Any],
      rangeX: Expr[Range],
      rangeY: Expr[Range],
      rangeZ: Expr[Range],
      cb: Expr[Callback[Unit]]
  ) = checked(
    generate(using Quoted(q))(
      ctx,
      f,
      '{ rt.Dim3($rangeX.size, $rangeY.size, $rangeZ.size) },
      cb
    )
  )

  private val ProgramCounter = AtomicLong(0)
  private final case class HostInfo(name: String, mutable: Set[String])
  private final case class StructInfo[R](sdef: p.StructDef, repr: R, host: HostInfo)

  private def binaryName(using q: Quoted)(sym: q.Symbol): String = {
    val owner      = sym.maybeOwner
    val ownerFlags = owner.flags
    val ownerName  = owner.fullName
    val base       = sym.name.stripSuffix("$")
    val self       = if (sym.flags.is(q.Flags.Module)) "$" else ""
    if (owner.isNoSymbol) base + self
    else if (ownerFlags.is(q.Flags.Package))
      (if (ownerName.startsWith("<")) base else s"$ownerName.$base") + self
    else if (sym.isClassDef && ownerFlags.is(q.Flags.Module)) {
      val o = binaryName(using q)(owner)
      (if (o.endsWith("$")) o + base else s"$o$$$base") + self
    } else binaryName(using q)(owner) + "$" + base + self
  }

  private def jvmDescriptor(using q: Quoted)(tpe: q.TypeRepr): String = {
    val t   = tpe.widenTermRefByName.dealias.simplified
    val sym = t.typeSymbol
    val desc =
      if (sym == q.defn.IntClass) "I"
      else if (sym == q.defn.LongClass) "J"
      else if (sym == q.defn.ShortClass) "S"
      else if (sym == q.defn.ByteClass) "B"
      else if (sym == q.defn.CharClass) "C"
      else if (sym == q.defn.BooleanClass) "Z"
      else if (sym == q.defn.FloatClass) "F"
      else if (sym == q.defn.DoubleClass) "D"
      else if (sym == q.defn.ArrayClass) "[" + jvmDescriptor(t.typeArgs.head)
      else "L" + binaryName(sym).replace('.', '/') + ";"
    if (desc.exists(c => c == '<' || c == '>' || c.isWhitespace)) "" else desc
  }

  private def memberDescriptor(using q: Quoted)(repr: q.TypeRepr, name: String): String = {
    given Quotes = q.underlying
    repr.typeSymbol.declarations
      .find(_.name == name)
      .map(_.tree)
      .map {
        case q.ValDef(_, tpt, _)    => jvmDescriptor(tpt.tpe)
        case q.DefDef(_, _, ret, _) => jvmDescriptor(ret.tpe)
        case _                      => ""
      }
      .getOrElse("")
  }

  private def descriptorOfClass(cls: Class[?]): String =
    if (cls == java.lang.Integer.TYPE) "I"
    else if (cls == java.lang.Long.TYPE) "J"
    else if (cls == java.lang.Short.TYPE) "S"
    else if (cls == java.lang.Byte.TYPE) "B"
    else if (cls == java.lang.Character.TYPE) "C"
    else if (cls == java.lang.Boolean.TYPE) "Z"
    else if (cls == java.lang.Float.TYPE) "F"
    else if (cls == java.lang.Double.TYPE) "D"
    else if (cls.isArray) "[" + descriptorOfClass(cls.getComponentType)
    else "L" + cls.getName.replace('.', '/') + ";"

  private def publicHost(using q: Quoted)(sym: q.Symbol): Boolean =
    !sym.flags.is(q.Flags.Private) && !sym.flags.is(q.Flags.Protected) && !sym.flags.is(q.Flags.Local)

  /** The struct graph reachable from the captures, with each node's host class information. */
  private def structGraph(using
      q: Quoted
  )(
      lut: Map[p.Sym, p.StructDef],
      captures: List[(p.Named, Option[p.StructDef], q.Term)],
      tags: Map[p.Sym, Int]
  ): Map[p.Sym, StructInfo[q.TypeRepr]] = {
    def go(sdef: p.StructDef, repr: q.TypeRepr, added: Set[p.Sym]): List[(p.Sym, StructInfo[q.TypeRepr])] = {
      val added0 = added + sdef.name
      def descend(name: p.Sym, member: String) =
        if (added0.contains(name)) Nil
        else lut.get(name).toList.flatMap(target => go(target, q.TermRef(repr, member), added0))
      def descendArrayElement(name: p.Sym) =
        if (added0.contains(name)) Nil
        else {
          val elem = repr.widenTermRefByName match {
            case q.AppliedType(_, head :: _) => Some(head)
            case _                           => None
          }
          (lut.get(name), elem) match {
            case (Some(target), Some(elemRepr)) => go(target, elemRepr, added0)
            case _                              => Nil
          }
        }
      def candidates =
        if (Dispatch.isRoot(sdef, tags))
          Dispatch.candidateReprs(repr, tags).flatMap { (name, candidate) =>
            lut.get(name).filterNot(d => added0.contains(d.name)).toList.flatMap(d => go(d, candidate, added0))
          }
        else Nil
      val widened      = repr.widenTermRefByName
      val host         = widened.typeSymbol
      val mutableNames = host.declaredFields.filter(_.flags.is(q.Flags.Mutable)).map(_.name).toSet
      val info         = StructInfo(sdef, widened, HostInfo(binaryName(host), mutableNames))
      info.sdef.members.flatMap {
        case p.Named(member, p.Type.Struct(name, _), _)                          => descend(name, member)
        case p.Named(_, p.Type.Ptr(p.Type.Struct(name, _), _), _)                => descendArrayElement(name)
        case p.Named(_, p.Type.Ptr(p.Type.Ptr(p.Type.Struct(name, _), _), _), _) => descendArrayElement(name)
        case _                                                                   => Nil
      } ::: candidates ::: List(sdef.name -> info)
    }
    captures.flatMap {
      case (_, Some(sdef), term) => go(sdef, term.tpe, Set.empty)
      case _                     => Nil
    }.toMap
  }

  private def constructFactories(using
      q: Quoted
  )(
      graph: Map[p.Sym, StructInfo[q.TypeRepr]],
      layouts: Seq[Layout]
  ): List[(String, Expr[polyregion.jvm.twin.TwinFactory])] = {
    given Quotes = q.underlying
    val byName   = layouts.map(l => l.name -> l).toMap
    graph.toList.flatMap { case (name, StructInfo(sdef, repr, _)) =>
      byName.get(name.fqcn).flatMap { layout =>
        val tpe = repr.widenTermRefByName
        val sym = tpe.typeSymbol
        val params = sym.primaryConstructor.tree match {
          case q.DefDef("<init>", ps, _, None) => ps.collect { case q.TermParamClause(xs) => xs }.flatten
          case _                               => Nil
        }
        val members = Devirtualise.hostMembers(sdef)
        val fields  = layout.fields
        if (
          params.nonEmpty && params.size == members.size && fields.size == members.size &&
          !sym.flags.is(q.Flags.Trait) && fields.forall(f => f.kind != Layout.Kind.ARRAY)
        ) {
          val create: Expr[polyregion.jvm.twin.TwinFactory] = '{
            new polyregion.jvm.twin.TwinFactory {
              def create(m: Marshal, src: ByteBuffer, at: Int): AnyRef = ${
                val mExpr: Expr[Marshal]      = 'm
                val srcExpr: Expr[ByteBuffer] = 'src
                val atExpr: Expr[Int]         = 'at
                val args = params.zip(members).zip(fields).map { case ((param, member), field) =>
                  val offset = '{ $atExpr + ${ Expr(field.offset) } }
                  param.tpt.tpe.asType match {
                    case '[t] =>
                      field.kind match {
                        case Layout.Kind.PRIM =>
                          Pickler.readPrim(srcExpr, offset, member.tpe).asExprOf[t].asTerm
                        case Layout.Kind.STRUCT =>
                          '{
                            $mExpr
                              .twins()
                              .construct($mExpr, ${ Expr(field.element) }, $srcExpr, $offset)
                              .asInstanceOf[t]
                          }.asTerm
                        case Layout.Kind.ARRAY => '{ null.asInstanceOf[t] }.asTerm
                      }
                  }
                }
                q.Apply(q.Select.unique(q.New(q.TypeIdent(sym)), "<init>"), args).asExpr
              }.asInstanceOf[AnyRef]
            }
          }
          Some(layout.name -> create)
        } else None
      }
    }
  }

  private def hostFields(using
      q: Quoted
  )(
      info: StructInfo[q.TypeRepr],
      layout: Layout
  ): Map[String, TwinEmitter.HostField] = {
    val host    = info.repr.typeSymbol
    val owner   = binaryName(host)
    val cls     = if (host.flags.is(q.Flags.Module)) host.moduleClass else host
    val decls   = cls.declarations.toList
    val members = (decls ++ cls.methodMembers.toList).distinct
    def getterOf(name: String): Option[(q.Symbol, String)] =
      members.collectFirst {
        case sym
            if sym.name == name && !sym.flags.is(q.Flags.JavaDefined) && !sym.flags.is(q.Flags.Private) &&
              !sym.flags.is(q.Flags.Protected) =>
          val flags = sym.flags
          val accessor = sym.tree match {
            case q.ValDef(_, _, _) =>
              host.flags.is(q.Flags.Module) || flags.is(q.Flags.CaseAccessor) ||
              flags.is(q.Flags.FieldAccessor) || flags.is(q.Flags.ParamAccessor)
            case q.DefDef(_, ps, _, _) =>
              ps.collect { case q.TermParamClause(xs) => xs }.flatten.isEmpty
            case _ => false
          }
          if (!accessor) None
          else {
            val desc = sym.tree match {
              case v: q.ValDef => jvmDescriptor(v.tpt.tpe)
              case d: q.DefDef => jvmDescriptor(d.returnTpt.tpe)
            }
            Option(desc).filter(_.nonEmpty).map(sym -> _)
          }
      }.flatten
    def setterOf(name: String): Option[(q.Symbol, String)] =
      decls.collectFirst {
        case sym
            if sym.name == name && sym.isDefDef && !sym.flags.is(q.Flags.Private) &&
              !sym.flags.is(q.Flags.Protected) =>
          sym.tree match {
            case q.DefDef(_, ps, _, _) =>
              val params = ps.collect { case q.TermParamClause(xs) => xs }.flatten
              Option
                .when(params.size == 1)(jvmDescriptor(params.head.tpt.tpe))
                .filter(_.nonEmpty)
                .map(sym -> _)
            case _ => None
          }
      }.flatten
    layout.fields.map { f =>
      val symbolGetter = getterOf(f.name).map { case (sym, d) =>
        sym.name.replace("_=", "_$eq") -> d
      }
      val moduleGetter =
        if (symbolGetter.nonEmpty || !host.flags.is(q.Flags.Module)) None
        else
          Try(Class.forName(owner, false, Thread.currentThread().getContextClassLoader)).toOption.flatMap { cls =>
            cls.getMethods
              .find { m =>
                m.getName == f.name && m.getParameterCount == 0 &&
                !java.lang.reflect.Modifier.isStatic(m.getModifiers) && m.getReturnType != java.lang.Void.TYPE
              }
              .map(m => m.getName -> descriptorOfClass(m.getReturnType))
          }
      val getter = symbolGetter.orElse(moduleGetter)
      val setter = setterOf(f.name + "_=")
      val desc   = getter.map(_._2).getOrElse(f.descriptor)
      f.name -> TwinEmitter.HostField(
        owner = owner,
        name = f.name,
        descriptor = desc,
        reachable = false,
        readOnly = f.readOnly,
        accessor = getter.fold("")(_._1),
        mutator = if (f.readOnly) "" else setter.fold("")(_._1.name.replace("_=", "_$eq"))
      )
    }.toMap
  }

  private def emittedTwins(using
      q: Quoted
  )(
      graph: Map[p.Sym, StructInfo[q.TypeRepr]],
      layouts: Seq[Layout]
  ): List[TwinEmitter.Emitted] = {
    val byClass = layouts.map(l => l.className -> l).toMap
    graph.values.toList.flatMap { info =>
      byClass.get(info.host.name).flatMap { layout =>
        val reshape = layout.fields.exists(_.name == "length_") && layout.fields.exists(_.name == "data")
        if (reshape) None
        else {
          val fields     = hostFields(using q)(info, layout)
          val accessible = publicHost(info.repr.typeSymbol)
          val issues     = TwinEmitter.ungeneratable(layout, fields, accessible)
          if (issues.nonEmpty)
            q.report.info(
              s"Cannot generate a twin for ${info.host.name}: ${issues.mkString("; ")}; using the reflective twin",
              q.Position.ofMacroExpansion
            )
          val label = info.host.name.replaceAll("[^A-Za-z0-9_$]", "_")
          TwinEmitter.emit(
            s"polyregion.generated.Twin$$$label",
            layout,
            fields,
            hostPublic = accessible
          )
        }
      }
    }
  }

  private def scratchWrites(compilation: ct.Compilation): List[(String, Int, Long)] =
    if (compilation.scratch.isEmpty) Nil
    else {
      val capture = compilation.layouts
        .find(_.name == p.Conventions.TermCaptureStruct)
        .getOrElse(throw RuntimeException("arena scratch has no capture layout"))
      compilation.scratch.toList.map { entry =>
        val Array(name, tpe) = entry.split("\\|", 2)
        val offset = capture.members
          .find(_.name == name)
          .map(_.offsetInBytes.toInt)
          .getOrElse(throw RuntimeException(s"arena scratch member $name is absent from the capture layout"))
        val stride = compilation.layouts
          .find(_.name == tpe)
          .map(_.sizeInBytes)
          .getOrElse(throw RuntimeException(s"arena scratch element $tpe has no layout"))
        (name, offset, stride)
      }
    }

  private def captureWrites(using
      q: Quoted
  )(
      ctx: Expr[rt.Context],
      marshal: Expr[Marshal],
      fnValues: Expr[ByteBuffer],
      captures: List[(p.Named, Option[p.StructDef], q.Term)],
      captureLayout: Layout
  ): List[Expr[Any]] = {
    given Quotes = q.underlying
    val fields   = captureLayout.fields.map(field => field.name -> field).toMap
    val stmts = captures.map { case (name, structDef, ref) =>
      val offset = fields
        .get(name.symbol)
        .fold(q.report.errorAndAbort(s"Capture ${name.repr} is absent from the capture layout"))(_.offset)
      val expr = ((name.tpe, structDef): @scala.unchecked) match {
        case (p.Type.Ptr(_, _), None) =>
          q.report.errorAndAbort(s"Top level arrays at parameter boundary is illegal: name=${name.repr}")
        case (p.Type.Struct(_, _), None) =>
          q.report.errorAndAbort(
            s"Struct type without definition at parameter boundary is illegal: name=${name.repr}"
          )
        case (p.Type.Struct(_, _), Some(sdef)) =>
          (ref.asExpr: @scala.unchecked) match {
            case '{ $r: u } =>
              val layoutName = Expr(sdef.name.fqcn)
              Pickler.writePrim(
                fnValues,
                Expr(offset),
                p.Type.IntS64,
                '{ $marshal.instance($r.asInstanceOf[AnyRef], $layoutName) }
              )
          }
        case (t, None) =>
          (ref.asExpr: @scala.unchecked) match {
            case '{ $r: u } => Pickler.writePrim(fnValues, Expr(offset), t, r)
          }
        case (t, _) => q.report.errorAndAbort(s"Unexpected type ${t.repr} at parameter boundary: ${name.repr}")
      }
      expr
    }
    stmts
  }

  @SuppressWarnings(Array("bonsai:invariant-in-loop"))
  private def generate(using
      q: Quoted
  )(
      ctx: Expr[rt.Context],
      f: Expr[Any],
      dim: Expr[rt.Dim3],
      cb: Expr[Callback[Unit]]
  ) = {
    val log = RenderedLog("")
    val result = for {
      config <- LaunchConfig.fromSettings(LaunchConfig.macroSettings(using q.underlying)).leftMap(CompilerException(_))
      jit = config.jit

      (captures, monoMap, programs) <- Compiler.compileExpr(log, f, StdLibMirrors.Tables, config)
      prog0 = programs.head._2

      tags = Dispatch.tagsFrom(prog0)

      capturesWithStructDefs <- captures.traverse {
        case (n @ p.Named(_, p.Type.Struct(name, _), _), term) =>
          prog0.defs
            .find(_.name == name)
            .failIfEmpty(s"Missing structure def from capture args ${n.repr}")
            .map(d => (n, Some(d), term))
        case (n @ p.Named(_, tpe, _), term) => (n, None, term).success
      }

      entry0 <- prog0.entry.failIfEmpty("compiled expression has no program entry")
      entry           = entry0.copy(decl = entry0.decl.copy(name = p.Sym(s"lambda${ProgramCounter.getAndIncrement()}")))
      prog: p.Program = prog0.copy(entry = Some(entry))
      programFor      = programs.map((name, program) => name -> program.copy(entry = Some(entry))).toMap

      _ = debug(log.render(1).mkString("\n"))
      _ = debug(entry.repr)
      _ = debug(prog.functions.map(_.repr).mkString("\n"))

      serialisedAsts <- programFor.toList.traverse((name, program) =>
        Either.catchNonFatal(name -> MsgPack.encode(CodeGen.programVersioned(program)))
      )
      serialisedAstFor = serialisedAsts.toMap
      compiler         = ct.Compiler.create()
      configs <- reifiedConfigs(compiler, config)

      compilations <-
        if (jit) Nil.success
        else
          configs.traverse(c =>
            Either
              .catchNonFatal(
                compiler.compile(
                  serialisedAstFor(c.name),
                  emitAssembly = true,
                  ct.Options.of(c.target, c.arch),
                  c.opt.value
                )
              )
              .map(c -> _)
          )
      perConfigLayouts <-
        if (jit)
          configs.traverse(c =>
            Either.catchNonFatal {
              val structDefsAst = MsgPack.encode(CodeGen.structDefsVersioned(programFor(c.name).defs))
              c -> compiler.layoutOf(structDefsAst, ct.Options.of(c.target, c.arch))
            }
          )
        else compilations.map((c, comp) => c -> comp.layouts).success

    } yield {

      compilations.foreach { (config, c) =>
        debug(s"Config=${config}")
        debug(s"Program=${c.program.length}")
        debug(s"Messages=\n  ${c.messages}")
        debug(s"Features=\n  ${c.features.toList}")
        debug(s"Elapsed=\n${c.events.sortBy(_.epochMillis).mkString("\n")}")
        debug(s"Captures=\n${capturesWithStructDefs}")
      }

      given Quotes = q.underlying

      val fnName     = Expr(entry.name.fqcn)
      val moduleName = Expr(s"${entry0.name.fqcn}@${ProgramCounter.getAndIncrement()}")
      val (captureTpeOrdinals, captureTpeSizes) = capturesWithStructDefs.map { (name, _, _) =>
        val tpe = Pickler.tpeAsRuntimeTpe(name.tpe)
        tpe.value -> tpe.sizeInBytes
      }.unzip

      val modulesExpr: Expr[Array[rt.ModuleImage]] =
        if (jit) {
          val distinctAsts = configs.map(c => serialisedAstFor(c.name).toList).distinct
          val astsExpr     = Expr.ofList(distinctAsts.map(a => binaryExpr(a.toArray)))
          val jitConfigs = Expr(
            configs.map(c =>
              (c.target.name, c.arch, c.opt.value, distinctAsts.indexOf(serialisedAstFor(c.name).toList))
            )
          )
          '{
            val jitCompiler = ct.Compiler.create()
            val asts        = $astsExpr.toIndexedSeq
            $jitConfigs.map { case (targetName, arch, opt, ast) =>
              val target = ct.Target.valueOf(targetName)
              val comp   = jitCompiler.compile(asts(ast), emitAssembly = false, ct.Options.of(target, arch), opt)
              rt.ModuleImage($moduleName, target, comp.features, comp.program)
            }.toArray
          }
        } else
          '{
            Array[rt.ModuleImage](${
              Varargs(compilations.map { (config, compilation) =>
                val imageExpr = binaryExpr(compilation.program)
                '{
                  rt.ModuleImage(
                    $moduleName,
                    ct.Target.valueOf(${ Expr(config.target.name) }),
                    ${ Expr(compilation.features.toList) }.toArray,
                    $imageExpr
                  )
                }
              })
            }*)
          }

      val arenaTpeOrdinalsExpr = Expr(Array[Byte](rt.Type.PTR.value))
      val captureStructSym     = p.Sym(p.Conventions.TermCaptureStruct)
      val captureStructDef = p.StructDef(
        captureStructSym,
        Nil,
        capturesWithStructDefs.map { case (named, _, _) =>
          named.tpe match {
            case s: p.Type.Struct => named.copy(tpe = p.Type.Ptr(s, p.Type.Space.Global))
            case _                => named
          }
        },
        Nil
      )
      val legacyCaptureLayout = {
        val fields = captureTpeSizes.scan(0)(_ + _).zip(capturesWithStructDefs).map { case (offset, (named, _, _)) =>
          new Layout.Field(
            named.symbol,
            "",
            Layout.Kind.PRIM,
            offset,
            Pickler.tpeAsRuntimeTpe(named.tpe).sizeInBytes,
            "",
            false
          )
        }
        new Layout("legacy_capture", "", captureTpeSizes.sum, 8, -1, -1, fields.toArray)
      }

      val code = '{

        val cb_ : Callback[Unit] = $cb

        lazy val modules = $modulesExpr

        var marshal: Marshal            = null
        var residents: Residents.Launch = null

        val outcome: Either[Throwable, Unit] =
          try {
            val found = $ctx.select(modules)
            if (found < 0)
              Left(
                polyregion.scalalang.LaunchRuntime.refusal(
                  s"The context does not accept any of the following binaries: ${modules.map(_.target).mkString(",")}",
                  found
                )
              )
            else {

              val fnTpeOrdinals    = ${ Expr(captureTpeOrdinals.toArray) }
              val arenaTpeOrdinals = $arenaTpeOrdinalsExpr

              ${
                q.Match(
                  'found.asTerm,
                  perConfigLayouts.zipWithIndex.map { case ((config, configLayouts), i) =>
                    val configDefs = programFor(config.name).defs
                    val lut        = configDefs.map(s => s.name -> s).toMap
                    val layouts0   = configLayouts.map(l => p.Sym(l.name) -> l).toMap
                    val graph      = structGraph(lut, capturesWithStructDefs, tags)
                    graph.values.foreach { info =>
                      info.sdef.members.foreach {
                        case p.Named(member, p.Type.Ptr(p.Type.Struct(name, _), _), _) =>
                          val hostArray =
                            try {
                              val owner = info.repr.widenTermRefByName.typeSymbol
                              val sym   = owner.fieldMember(member)
                              !owner.isNoSymbol && !sym.isNoSymbol &&
                              info.repr
                                .memberType(sym)
                                .widenTermRefByName
                                .dealias
                                .simplified
                                .typeSymbol == q.defn.ArrayClass
                            } catch case _: Throwable => false
                          if (hostArray && lut.get(name).exists(_.members.nonEmpty))
                            q.report.errorAndAbort(
                              s"Array member `$member` of `${info.sdef.name.fqcn}` holds struct elements, " +
                                "only arrays of primitives and arrays of such arrays can be captured"
                            )
                        case _ =>
                      }
                    }
                    val hostNames = graph.view.mapValues(_.host).toMap
                    val descriptorsByName = graph.values.flatMap { info =>
                      info.sdef.members.map(m => (info.sdef.name, m.symbol) -> memberDescriptor(info.repr, m.symbol))
                    }.toMap
                    def kernelWrites(sd: p.StructDef, field: String): Boolean = sd.members.exists {
                      case p.Named(n, p.Type.Ptr(_, _), _) => n == field
                      case _                               => false
                    }
                    val sharedElements = CellReferences.sharedElements(configDefs)
                    val layouts = configDefs.flatMap { sd =>
                      layouts0.get(sd.name).map { l =>
                        StructLayouts.of(
                          sd.copy(members = Devirtualise.hostMembers(sd)),
                          l,
                          className = hostNames.get(sd.name).fold("")(_.name),
                          tag = tags.get(sd.name),
                          nameOf = _.fqcn,
                          descriptors = field => descriptorsByName.getOrElse((sd.name, field), ""),
                          readOnly = field => !hostNames.get(sd.name).exists(_.mutable.contains(field)),
                          readbackWritable = field => kernelWrites(sd, field),
                          needsCells = sharedElements(sd.name)
                        )
                      }
                    }
                    val compilation = compilations.find(_._1 == config).map(_._2)
                    val scratch     = compilation.toList.flatMap(c => scratchWrites(c))
                    val arenaAbi    = compilation.exists(_.entryArgs.contains(p.Conventions.ArenaRoot))
                    val scratchNamed = compilation.toList.flatMap { c =>
                      c.scratch.toList.map { entry =>
                        val Array(name, tpe) = entry.split("\\|", 2)
                        p.Named(name, p.Type.Ptr(p.Type.Struct(p.Sym(tpe), Nil), p.Type.Space.Global))
                      }
                    }
                    val configCaptureDef = captureStructDef.copy(members = captureStructDef.members ::: scratchNamed)
                    val captureLayout = layouts0.get(captureStructSym).map { raw =>
                      StructLayouts.of(configCaptureDef, raw, nameOf = _.fqcn)
                    }
                    val imageLayout = captureLayout.getOrElse(legacyCaptureLayout)
                    val imageSize   = imageLayout.size
                    val candidateTags = graph.values.toList.flatMap { info =>
                      if (!Dispatch.isRoot(info.sdef, tags)) Nil
                      else
                        Dispatch.candidateReprs(info.repr, tags).map { (name, repr) =>
                          binaryName(using q)(repr.typeSymbol) -> tags(name)
                        }
                    }.distinct
                    val candidateTagsExpr = Expr.ofList(candidateTags.map { case (cls, tag) =>
                      '{ (${ Expr(cls) }, ${ Expr(tag) }) }
                    })
                    val layoutsExpr  = Expr(polyregion.jvm.twin.Layout.encodeAll((layouts :+ imageLayout).asJava))
                    val emitted      = emittedTwins(using q)(graph, layouts)
                    val twinNames    = Expr(emitted.map(_.fqcn).toArray)
                    val twinBytes    = Expr.ofList(emitted.map(e => binaryChunksExpr(e.bytes)))
                    val factoryPairs = constructFactories(graph, layouts)
                    val factoriesExpr = Expr.ofList(factoryPairs.map { case (layoutName, factory) =>
                      '{ (${ Expr(layoutName) }, $factory) }
                    })
                    q.CaseDef(
                      q.Literal(q.IntConstant(i)),
                      None,
                      q.Block(
                        Nil,
                        '{
                          import scala.jdk.CollectionConverters.*
                          val layoutText = $layoutsExpr
                          val twins = polyregion.jvm.twin.Twins.decodeGenerated(
                            layoutText,
                            $twinNames,
                            ${ twinBytes }.toArray
                          )
                          ${ factoriesExpr }.foreach { case (layoutName, factory) =>
                            twins.addFactory(layoutName, factory)
                          }
                          ${ candidateTagsExpr }.foreach { case (className, tag) =>
                            twins.addTag(className, tag)
                          }
                          residents = Residents.launch($ctx)
                          ${
                            if arenaAbi then
                              '{
                                marshal = Marshal.inPlace($ctx, twins, Platforms.directBufferFromPointer(_, _))
                              }
                            else
                              '{
                                marshal = Marshal(
                                  $ctx.queue,
                                  twins,
                                  Platforms.directBufferFromPointer(_, _),
                                  residents.residentPointer
                                )
                              }
                          }
                          val fnValues =
                            ByteBuffer
                              .allocateDirect(${ Expr(imageSize) })
                              .order(ByteOrder.nativeOrder)
                          ${
                            Expr.block(
                              captureWrites(ctx, 'marshal, 'fnValues, capturesWithStructDefs, imageLayout),
                              '{ () }
                            )
                          }
                          val scratchBuffers = ${
                            if scratch.isEmpty then '{ Array.empty[ByteBuffer] }
                            else {
                              val totalStride = Expr(scratch.map(_._3).sum)
                              val offsets     = Expr(scratch.map(_._2).toArray)
                              val strides     = Expr(scratch.map(_._3).toArray)
                              '{
                                val dimValue = $dim
                                if dimValue.x == 0 || dimValue.y == 0 || dimValue.z == 0 then
                                  throw new IllegalArgumentException("arena scratch needs a non-empty launch range")
                                val scratchItems = java.math.BigInteger
                                  .valueOf(dimValue.x)
                                  .multiply(java.math.BigInteger.valueOf(dimValue.y))
                                  .multiply(java.math.BigInteger.valueOf(dimValue.z))
                                val scratchBytes = scratchItems.multiply(java.math.BigInteger.valueOf($totalStride))
                                if scratchBytes.bitLength > 31 then
                                  throw new IllegalArgumentException(
                                    s"arena scratch needs $scratchBytes bytes for $scratchItems items"
                                  )
                                val scratchOffsets = $offsets
                                val scratchStrides = $strides
                                val buffers        = new Array[ByteBuffer](scratchOffsets.length)
                                var scratchIndex   = 0
                                while scratchIndex < scratchOffsets.length do {
                                  val bytes = scratchItems
                                    .multiply(java.math.BigInteger.valueOf(scratchStrides(scratchIndex)))
                                    .intValue
                                  buffers(scratchIndex) = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder)
                                  rt.Context.recordHost(buffers(scratchIndex))
                                  fnValues
                                    .putLong(scratchOffsets(scratchIndex), rt.Context.addressOf(buffers(scratchIndex)))
                                  scratchIndex += 1
                                }
                                buffers
                              }
                            }
                          }
                          val fnBytes = new Array[Byte](${ Expr(imageSize) })
                          fnValues.duplicate().get(fnBytes)
                          if (sys.env.contains(Env.PolyregionDebug)) {
                            println("Dispatch tid=" + Thread.currentThread.getId)
                            println(s"fnTpeOrdinals=${fnTpeOrdinals.toList}")
                            println(s"fnValues.array=0x${fnBytes.map(byte => f"$byte%02x").mkString(" ")}")
                          }
                          ${
                            if arenaAbi then
                              '{
                                require(
                                  fnValues.capacity() == ${ Expr(imageSize) },
                                  "capture image size differs from its layout"
                                )
                                polyregion.scalalang.Loaders.under(new AnyRef {}.getClass.getClassLoader)(
                                  $ctx.launchMarshalled(
                                    Array(modules(found)),
                                    $moduleName,
                                    $fnName,
                                    arenaTpeOrdinals,
                                    fnBytes,
                                    rt.Policy($dim),
                                    layoutText,
                                    ${ Expr(imageLayout.name) },
                                    0,
                                    fnValues
                                  )
                                )
                              }
                            else
                              '{
                                polyregion.scalalang.Loaders.under(new AnyRef {}.getClass.getClassLoader)(
                                  $ctx.launch(
                                    Array(modules(found)),
                                    $moduleName,
                                    $fnName,
                                    fnTpeOrdinals,
                                    fnBytes,
                                    rt.Policy($dim)
                                  )
                                )
                              }
                          }
                          marshal.settle()
                          residents.read()
                          rt.Context.reachable(scratchBuffers)
                          var scratchRelease = 0
                          while scratchRelease < scratchBuffers.length do {
                            $ctx.releaseHost(scratchBuffers(scratchRelease))
                            scratchRelease += 1
                          }
                          if (sys.env.contains(Env.PolyregionDebug))
                            println("Kernel completed, tid=" + Thread.currentThread.getId + " cb=" + cb_)
                          Right(())
                        }.asTerm
                      )
                    )
                  } :+ q.CaseDef(q.Wildcard(), None, '{ ??? }.asTerm)
                ).asExprOf[Either[Throwable, Unit]]
              }
            }
          } catch {
            case e: Throwable => Left(e)
          }

        val released =
          try {
            if (marshal != null) marshal.close()
            Right(())
          } catch { case e: Throwable => Left(e) }
          finally if (residents != null) residents.fence()

        cb_((outcome, released) match {
          case (Left(failure), Left(closing)) => failure.addSuppressed(closing); outcome
          case (Left(_), _)                   => outcome
          case _                              => released
        })
      }
      given q.Printer[q.Tree] = q.Printer.TreeAnsiCode
      debug("Code=" + code.asTerm.show)
      compiler.close()
      code
    }
    result
  }
}
