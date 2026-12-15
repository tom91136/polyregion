package polyregion.javalang

import cats.syntax.all.*
import com.sun.source.tree.{ExpressionTree, MethodInvocationTree, MethodTree, ParenthesizedTree, Tree, TypeCastTree}
import com.sun.tools.javac.code.{Flags, Symbol as JSymbol, Symtab, Type as JType}
import com.sun.tools.javac.processing.JavacProcessingEnvironment
import com.sun.tools.javac.util.{List as JList, Names, Position}
import com.sun.tools.javac.tree.{JCTree, TreeInfo, TreeMaker, TreeScanner}
import polyregion.ast.ScalarTypes.JvmPrim
import polyregion.ast.pass.*
import polyregion.ast.{PolyAST as p, *}
import polyregion.javalang.LaunchDescriptor.Source
import polyregion.launch.Assembly.{Identity, entryNameOf}
import polyregion.launch.{Assembly, ClassEmitter, CompileOptions, LoweredCallable, Operand}

import javax.lang.model.`type`.{ArrayType, DeclaredType, TypeKind, TypeMirror}
import javax.lang.model.element.{ElementKind, TypeElement}
import scala.annotation.tailrec
import scala.collection.mutable
import scala.jdk.CollectionConverters.*

object LaunchSites {

  import LoweredCallable.*

  private val ContextType = "polyregion.jvm.runtime.Context"

  private enum Parameter {
    case Context
    case Value(operand: Operand[Nothing])
    case Callable
  }

  case class Site(
      call: JCTree.JCMethodInvocation,
      stub: JSymbol.MethodSymbol,
      identity: String,
      within: Option[JSymbol.MethodSymbol]
  )

  case class LinearisedSite(
      call: JCTree.JCMethodInvocation,
      stub: JSymbol.MethodSymbol,
      identity: String,
      rank: Int,
      map: Int,
      within: Option[JSymbol.MethodSymbol]
  )

  private class StubScanner(
      within: Option[JSymbol.MethodSymbol],
      sites: mutable.ListBuffer[Site],
      references: mutable.ListBuffer[Site],
      linearised: mutable.ListBuffer[LinearisedSite]
  ) extends TreeScanner {
    override def visitApply(a: JCTree.JCMethodInvocation): Unit = {
      TreeInfo.symbol(a.meth) match {
        case stub: JSymbol.MethodSymbol =>
          InterfaceStub.identityOf(stub).foreach(id => sites += Site(a, stub, id, within))
          InterfaceStub.linearisedOf(stub).foreach { (id, rank, map) =>
            linearised += LinearisedSite(a, stub, id, rank, map, within)
          }
        case _ =>
      }
      TreeSymbols.dynamicSym(a).flatMap(TreeSymbols.metafactoryImpl(_)).foreach { impl =>
        InterfaceStub.identityOf(impl).foreach(id => references += Site(a, impl, id, within))
      }
      super.visitApply(a)
    }
  }

  case class Collected(sites: List[Site], references: List[Site], linearised: List[LinearisedSite])

  def collect(scope: Tree): Collected = scope match {
    case cls: JCTree.JCClassDecl =>
      val sites      = mutable.ListBuffer.empty[Site]
      val references = mutable.ListBuffer.empty[Site]
      val linearised = mutable.ListBuffer.empty[LinearisedSite]
      cls.defs.asScala.foreach {
        case m: JCTree.JCMethodDecl => m.accept(StubScanner(Option(m.sym), sites, references, linearised))
        case _: JCTree.JCClassDecl  =>
        case member                 => member.accept(StubScanner(None, sites, references, linearised))
      }
      Collected(sites.toList, references.toList, linearised.toList)
    case _ => Collected(Nil, Nil, Nil)
  }

  @tailrec
  private def peel(tree: ExpressionTree): ExpressionTree = tree match {
    case par: ParenthesizedTree => peel(par.getExpression)
    case cast: TypeCastTree     => peel(cast.getExpression)
    case other                  => other
  }

  def lambdaOf(tree: ExpressionTree): Option[(MethodInvocationTree, JSymbol.MethodSymbol)] =
    peel(tree) match {
      case mi: MethodInvocationTree =>
        TreeSymbols.dynamicSym(mi).flatMap(TreeSymbols.metafactoryImpl(_)).map(mi -> _)
      case _ => None
    }

  private def callablesIn(call: JCTree.JCMethodInvocation): List[JSymbol.MethodSymbol] =
    call.getArguments.asScala.toList.flatMap(lambdaOf(_).map(_._2))

  def callables(site: Site): List[JSymbol.MethodSymbol] = callablesIn(site.call)

  def callables(site: LinearisedSite): List[JSymbol.MethodSymbol] = callablesIn(site.call)

  private def classify(tpe: TypeMirror): Result[Parameter] = {
    val unsupported = CompilerException(s"launch argument of type `$tpe` is not supported")
    def arrayOf(element: Option[JvmPrim]) =
      element.map(prim => Parameter.Value(Operand.Array(prim))).toRight(unsupported)
    tpe match {
      case array: ArrayType => arrayOf(JavaTyper.PrimOfKind.get(array.getComponentType.getKind))
      case declared: DeclaredType =>
        declared.asElement match {
          case elem: TypeElement =>
            val name = elem.getQualifiedName.toString
            if (name == ContextType) Parameter.Context.success
            else if (JavaTyper.reflectedArray(declared))
              arrayOf(JavaTyper.reflectedElement(declared).flatMap(ScalarTypes.jvmPrimOf(_)))
            else
              ScalarTypes
                .jvmPrimOfBoxed(name)
                .map(prim => Parameter.Value(Operand.Scalar(prim)))
                .orElse(Option.when(elem.getKind == ElementKind.INTERFACE)(Parameter.Callable))
                .toRight(unsupported)
          case _ => Left(unsupported)
        }
      case other =>
        JavaTyper.PrimOfKind
          .get(other.getKind)
          .map(prim => Parameter.Value(Operand.Scalar(prim)))
          .toRight(unsupported)
    }
  }

  private def resultOf(tpe: TypeMirror): Result[Option[JvmPrim]] =
    if (tpe.getKind == TypeKind.VOID) None.success
    else
      JavaTyper.PrimOfKind
        .get(tpe.getKind)
        .map(Some(_))
        .toRight(CompilerException(s"launch result of type `$tpe` is not supported"))

  private case class Argument(tree: ExpressionTree, parameter: Parameter)

  private def argumentsOf(site: Site): Result[List[Argument]] = {
    val params  = site.stub.getParameters.asScala.toList.map(_.asType)
    val actuals = site.call.getArguments.asScala.toList
    for {
      parameters <- params.traverse(classify(_))
      _ <-
        if (parameters.sizeCompare(actuals) == 0) ().success
        else s"`${site.stub.name}` takes ${parameters.size} arguments, the call passes ${actuals.size}".fail
    } yield actuals.zip(parameters).collect {
      case (tree, parameter) if parameter != Parameter.Context => Argument(tree, parameter)
    }
  }

  private def partOf(argument: Argument): Result[String] = argument match {
    case Argument(_, Parameter.Value(Operand.Array(element))) => s"[${element.code}".success
    case Argument(_, Parameter.Value(Operand.Scalar(prim)))   => prim.code.toString.success
    case Argument(tree, Parameter.Callable) =>
      lambdaOf(tree)
        .toRight(CompilerException("a launch callable must be a lambda expression or a static method reference"))
        .flatMap { (_, impl) =>
          if (impl.isStatic || (impl.flags & Flags.SYNTHETIC) != 0)
            s"@${impl.owner.flatName.toString.replace('.', '/')}.${impl.name}".success
          else s"a launch callable cannot bind a receiver, `${impl.owner}.${impl.name}` is an instance method".fail
        }
    case _ => "".success
  }

  def nameOf(site: Site): Result[String] =
    for {
      arguments <- argumentsOf(site)
      parts     <- arguments.traverse(partOf(_))
    } yield CompiledLaunch.nameOf(site.identity, parts.asJava)

  private def captureSource(tpe: p.Type, index: Int, mode: Mode): Option[Source] = tpe match {
    case p.Type.Ptr(_, _) if mode == Mode.Region => Some(Source.reference(index))
    case other                                   => sourceOf(other, index)
  }

  private def staticFieldOf(arg: p.Arg, owner: String, name: String): Result[String] = arg.named.tpe match {
    case p.Type.Ptr(component, _) if ScalarTypes.jvmPrimOf(component).isDefined => s"$owner#$name".success
    case other =>
      s"Unsupported static field `$owner.$name` of type `${other.repr}`; only primitives can travel to the device".fail
  }

  def lowerCallable(
      sources: TreeRemapper.Sources,
      options: CompileOptions,
      symbol: String,
      tree: MethodTree,
      impl: JSymbol.MethodSymbol,
      captured: Int,
      mode: Mode
  ): Result[LoweredCallable[Source]] =
    for {
      _ <-
        if (mode == Mode.Region || impl.isStatic) ().success
        else inexpressible("a launch callable cannot use `this`")
      region   <- TreeRemapper.compileRegion(sources, tree, byReference = mode == Mode.Region)
      raw      <- CapturedClasses.withFieldStructs(region.program, sources.classTable, region.outerRefs)
      rawEntry <- raw.entry.failIfEmpty(s"launch callable `$symbol` has no entry")
      routed = if (mode == Mode.Region) routeReturnThroughCapture(rawEntry) else rawEntry
      optimised <- optimise(
        region.tags,
        region.dispatch,
        region.owners,
        raw,
        routed,
        symbol,
        PluginEntry.defaultLog
      )
      (monoToPoly, optimisedProgram) = optimised
      program                        = uniquelyNamed(optimisedProgram)
      result <- LoweredCallable.resultOf(rawEntry.rtn)
      entry  <- program.entry.failIfEmpty(s"launch callable `$symbol` lost its entry")
      codecs <-
        if (mode == Mode.Region && program.defs.nonEmpty)
          CapturedClasses.codecsOf(sources, program, monoToPoly, region.tags, symbol)
        else EmittedCodecs(Nil, Nil).success
      (results, plain) = entry.decl.termCaptures.partition(_.named.symbol == ResultCapture)
      origins <- plain.traverse { arg =>
        region.captures
          .find(_.name == arg.named.symbol)
          .map(arg -> _.capture)
          .toRight(CompilerException(s"launch callable parameter `${arg.named.symbol}` has no source"))
      }
      _ <-
        if (entry.moduleCaptures.isEmpty && entry.decl.args.isEmpty) ().success
        else s"launch callable `$symbol` captures modules".fail
      bound <- origins.traverse { (arg, capture) =>
        def env(source: Option[Source]): Result[Either[EnvField, Param]] =
          source
            .map(s => Left(EnvField(arg.named, s)))
            .toRight(
              Inexpressible(
                s"launch callable capture `${arg.named.symbol}` of type `${arg.named.tpe.repr}` is not supported"
              )
            )
        capture match {
          case TreeRemapper.Capture.Arg(i) if mode == Mode.Function    => Right(Param(arg, i)).success
          case TreeRemapper.Capture.Length(i) if mode == Mode.Function => Right(Param(arg, i)).success
          case TreeRemapper.Capture.StaticField(owner, name) if mode == Mode.Function =>
            staticFieldOf(arg, owner, name).map { source =>
              val marked = arg.copy(named = arg.named.copy(origin = p.Origin(source = Some(source))))
              Right(Param(marked, Int.MaxValue))
            }
          case TreeRemapper.Capture.Arg(i) if mode == Mode.Region || i < captured =>
            env(captureSource(arg.named.tpe, i, mode))
          case TreeRemapper.Capture.Arg(i) => Right(Param(arg, i)).success
          case TreeRemapper.Capture.Length(i) if mode == Mode.Region || i < captured =>
            env(captureSource(arg.named.tpe, i, mode).map(_ => Source.length(i)))
          case TreeRemapper.Capture.RowLengths(i) if mode == Mode.Region => env(Some(Source.rowLengths(i)))
          case TreeRemapper.Capture.StaticField(owner, name) if mode == Mode.Region =>
            staticFieldOf(arg, owner, name).flatMap(field => env(Some(Source.staticField(field))))
          case other => inexpressible(s"launch callable `${impl.name}` uses an unsupported capture $other")
        }
      }
      kept =
        if (mode == Mode.Function) bound.filter {
          case Right(param) => !param.arg.named.symbol.startsWith("#len")
          case _            => true
        }
        else bound
      inputs = Inputs(kept.collect { case Left(field) => field }, kept.collect { case Right(param) => param })
      callable <- LoweredCallable.of(
        options,
        symbol,
        mode,
        entry,
        program,
        result,
        codecs,
        inputs,
        results
      )
    } yield callable

  private def lambdaTree(
      sources: TreeRemapper.Sources,
      tree: ExpressionTree,
      expected: String
  ): Result[(MethodTree, JSymbol.MethodSymbol, Int)] =
    lambdaOf(tree)
      .toRight(CompilerException(s"a launch callable must be $expected"))
      .flatMap { (call, impl) =>
        treeOf(sources, impl).map((_, impl, call.getArguments.size))
      }

  @SuppressWarnings(Array("bonsai:unspecialised-function"))
  private def compileLaunch(
      sources: TreeRemapper.Sources,
      options: CompileOptions,
      fqcn: String,
      identity: String,
      returned: TypeMirror,
      leading: List[Operand[Source]],
      arguments: List[Argument],
      lambdaAt: Int => Result[(MethodTree, JSymbol.MethodSymbol, Int)]
  ): Result[ClassEmitter.Emitted] =
    for {
      parsed <- Identity.parse(identity)
      result <- resultOf(returned)
      operands <- arguments.zipWithIndex.traverse {
        case (Argument(_, Parameter.Value(operand)), _) => operand.success
        case (_, i) =>
          lambdaAt(i)
            .flatMap((lambda, impl, captured) =>
              lowerCallable(
                sources,
                options,
                s"${entryNameOf(fqcn)}_callable${leading.size + i}",
                lambda,
                impl,
                captured,
                Mode.Callable
              )
            )
            .map(Operand.Callable(_))
      }
      emitted <- ClassEmitter.compile(
        Assembly(options, fqcn, parsed, leading ::: operands, result, None, sources.sourceFile),
        classOf[CompiledLaunch]
      )
    } yield emitted

  def compile(
      sources: TreeRemapper.Sources,
      options: CompileOptions,
      site: Site,
      fqcn: String
  ): Result[ClassEmitter.Emitted] =
    argumentsOf(site).flatMap { arguments =>
      compileLaunch(
        sources,
        options,
        fqcn,
        site.identity,
        site.stub.getReturnType,
        Nil,
        arguments,
        i => lambdaTree(sources, arguments(i).tree, "a lambda expression")
      )
    }

  private def wrapperOf(
      sources: TreeRemapper.Sources,
      callable: ExpressionTree,
      rank: Int
  ): Result[(MethodTree, JSymbol.MethodSymbol, Int)] =
    sources.env match {
      case javac: JavacProcessingEnvironment =>
        Either.catchNonFatal {
          val context      = javac.getContext
          val make         = TreeMaker.instance(context).at(Position.NOPOS)
          val names        = Names.instance(context)
          val (site, impl) = lambdaOf(callable).get
          if (!impl.isStatic) throw IllegalArgumentException("a launch callable cannot use `this`")
          val captured = site.getArguments.size
          val longTpe  = Symtab.instance(context).longType
          val paramTypes = impl.`type`.getParameterTypes.asScala.toList.take(captured) ++
            List.fill(rank)(longTpe) ++ List(longTpe)
          val resultType = impl.getReturnType
          val wrapperType = JType.MethodType(
            JList.from(paramTypes.asJava),
            resultType,
            JList.nil[JType](),
            impl.owner.enclClass()
          )
          val wrapper = JSymbol.MethodSymbol(
            Flags.STATIC | Flags.SYNTHETIC,
            names.fromString(impl.name.toString),
            wrapperType,
            impl.owner
          )
          val params = paramTypes.zipWithIndex.map((tpe, i) => make.Param(names.fromString(s"p$i"), tpe, wrapper))
          wrapper.params = JList.from(params.map(_.sym).asJava)
          def ident(at: Int): JCTree.JCExpression = make.Ident(params(at).sym): JCTree.JCExpression
          def binary(tag: JCTree.Tag, left: JCTree.JCExpression, right: JCTree.JCExpression): JCTree.JCExpression = {
            val tree = make.Binary(tag, left, right)
            tree.`type` = longTpe
            tree
          }
          val index = ident(params.size - 1)
          val indices = RegionIndices.axes(rank).map { axis =>
            val quot = axis.quotient match {
              case Nil => index
              case extents =>
                val divisor = extents
                  .map(extent => ident(captured + extent))
                  .reduceLeft((left, right) => binary(JCTree.Tag.MUL, left, right))
                binary(JCTree.Tag.DIV, index, divisor)
            }
            axis.modulus.fold(quot)(extent => binary(JCTree.Tag.MOD, quot, ident(captured + extent)))
          }
          val arguments = params.indices.take(captured).map(ident(_)).toList ++ indices
          val call      = make.App(make.QualIdent(impl), JList.from(arguments.asJava))
          val stmt =
            if (resultType.getKind == TypeKind.VOID) make.Exec(call) else make.Return(call)
          val tree = make.MethodDef(wrapper, make.Block(0, JList.of[JCTree.JCStatement](stmt))): MethodTree
          (tree, wrapper, captured + rank)
        }
      case _ => "linearised region call needs the javac processing environment".fail
    }

  def compileLinearised(
      sources: TreeRemapper.Sources,
      options: CompileOptions,
      site: LinearisedSite
  ): Result[ClassEmitter.Emitted] = {
    val declared     = site.stub.getParameters.asScala.toList
    val contextFirst = declared.headOption.exists(p => classify(p.asType).toOption.contains(Parameter.Context))
    val offset       = site.rank + (if (contextFirst) 1 else 0)
    for {
      parameters <- declared.drop(offset).map(_.asType).traverse(classify(_))
      arguments = site.call.getArguments.asScala.toList.drop(offset).zip(parameters).map(Argument(_, _))
      wrapper <- wrapperOf(sources, arguments(site.map).tree, site.rank)
      parts   <- arguments.traverse(partOf(_))
      emitted <- compileLaunch(
        sources,
        options,
        CompiledLaunch.nameOf(site.identity, ("J" :: parts).asJava),
        site.identity,
        site.stub.getReturnType,
        ScalarTypes.jvmPrimOf(p.Type.IntS64).map(Operand.Scalar(_)).toList,
        arguments,
        i =>
          if (i == site.map) wrapper.success
          else lambdaTree(sources, arguments(i).tree, "a lambda expression or a static method reference")
      )
    } yield emitted
  }

  def treeOf(sources: TreeRemapper.Sources, impl: JSymbol.MethodSymbol): Result[MethodTree] =
    sources.localTrees.get(impl).fold(forwarderOf(sources, impl))(_.success)

  private def forwarderOf(sources: TreeRemapper.Sources, impl: JSymbol.MethodSymbol): Result[MethodTree] =
    sources.env match {
      case javac: JavacProcessingEnvironment =>
        Either.catchNonFatal {
          val context = javac.getContext
          val make    = TreeMaker.instance(context).at(Position.NOPOS)
          val names   = Names.instance(context)
          val forwarder =
            JSymbol.MethodSymbol(
              Flags.STATIC | Flags.SYNTHETIC,
              names.fromString(s"${impl.name}$$ref"),
              impl.`type`,
              impl.owner
            )
          val params = impl.`type`.getParameterTypes.asScala.toList.zipWithIndex.map((tpe, i) =>
            make.Param(names.fromString(s"p$i"), tpe, forwarder)
          )
          forwarder.params = JList.from(params.map(_.sym).asJava)
          val args = params.map(param => make.Ident(param.sym): JCTree.JCExpression)
          val call = make.App(make.QualIdent(impl), JList.from(args.asJava))
          val stmt = if (impl.getReturnType.getKind == TypeKind.VOID) make.Exec(call) else make.Return(call)
          val body = make.Block(0, JList.of[JCTree.JCStatement](stmt))
          make.MethodDef(forwarder, body): MethodTree
        }
      case _ => s"launch callable `${impl.name}` has no source: write it as a lambda expression".fail
    }

  def compileRegion(
      sources: TreeRemapper.Sources,
      options: CompileOptions,
      entry: MethodTree,
      fqcn: String
  ): Result[ClassEmitter.Emitted] = {
    val symbol = s"${entryNameOf(fqcn)}_callable0"
    entry match {
      case decl: JCTree.JCMethodDecl =>
        val impl = decl.sym
        for {
          _        <- if (options.roots.nonEmpty) ().success else "polyregion.library.path is not set".fail
          callable <- lowerCallable(sources, options, symbol, entry, impl, impl.params.size, Mode.Region)
          emitted <- Assembly
            .ofRegion(options, fqcn, callable, sources.sourceFile)
            .flatMap(ClassEmitter.compile(_, classOf[CompiledRegion]))
        } yield emitted
      case _ => s"region `$fqcn` is not a method".fail
    }
  }
}
