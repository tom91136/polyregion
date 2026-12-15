package polyregion.javalang

import cats.syntax.all.*
import com.sun.source.tree.Tree
import com.sun.tools.javac.code.{Symbol as JSymbol, Type as JType}
import com.sun.tools.javac.processing.JavacProcessingEnvironment
import com.sun.tools.javac.tree.{JCTree, TreeScanner}
import com.sun.tools.javac.util.List as JList
import polyregion.ast.*
import polyregion.javalang.StreamChain.{Decoded, Function, Parsed}
import polyregion.launch.LoweredCallable.Mode
import polyregion.launch.{ClassEmitter, CompileOptions}
import polyregion.stream.*
import polyregion.stream.Chain.Terminal

import scala.collection.mutable
import scala.jdk.CollectionConverters.*

object StreamSites {

  private val StreamsClass = "polyregion.javalang.Streams"

  case class Site(decoded: Decoded, within: Option[JSymbol.MethodSymbol], home: JSymbol.ClassSymbol)

  private class Finder(home: JSymbol.ClassSymbol, within: Option[JSymbol.MethodSymbol], sites: mutable.ListBuffer[Site])
      extends TreeScanner {

    override def visitClassDef(tree: JCTree.JCClassDecl): Unit = ()

    override def visitApply(a: JCTree.JCMethodInvocation): Unit =
      StreamChain.decode(a) match {
        case Some(decoded) =>
          sites += Site(decoded, within, home)
          decoded.parsed match {
            case Left(_) => super.visitApply(a)
            case Right(parsed) =>
              val captures = parsed.functions.collect { case Function.Inline(_, _, args) => args }.flatten
              (captures ::: parsed.source ::: parsed.neutral.toList ::: parsed.context.toList).foreach(_.accept(this))
          }
        case None => super.visitApply(a)
      }
  }

  def collect(scope: Tree): List[Site] = scope match {
    case cls: JCTree.JCClassDecl =>
      val sites = mutable.ListBuffer.empty[Site]
      cls.defs.asScala.foreach { member =>
        val within = member match {
          case m: JCTree.JCMethodDecl => Option(m.sym)
          case _                      => None
        }
        member.accept(Finder(cls.sym, within, sites))
      }
      sites.toList
    case _ => Nil
  }

  private class Synth(env: JavacProcessingEnvironment) {
    private val context = env.getContext
    val make          = com.sun.tools.javac.tree.TreeMaker.instance(context).at(com.sun.tools.javac.util.Position.NOPOS)
    private val names = com.sun.tools.javac.util.Names.instance(context)
    private val syms  = com.sun.tools.javac.code.Symtab.instance(context)
    val types         = com.sun.tools.javac.code.Types.instance(context)

    def objectArray(elements: List[JCTree.JCExpression]): JCTree.JCNewArray = {
      val array =
        make.NewArray(make.Type(syms.objectType), JList.nil[JCTree.JCExpression](), JList.from(elements.asJava))
      array.`type` = JType.ArrayType(syms.objectType, syms.arrayClass)
      array
    }

    def method(
        cls: String,
        name: String,
        test: JSymbol.MethodSymbol => Boolean = _ => true
    ): Result[JSymbol.MethodSymbol] =
      Option(env.getElementUtils.getTypeElement(cls))
        .collect { case c: JSymbol.ClassSymbol => c }
        .toRight(CompilerException(s"`$cls` is not on the compile classpath"))
        .flatMap(
          _.members()
            .getSymbolsByName(names.fromString(name))
            .asScala
            .collectFirst { case m: JSymbol.MethodSymbol if test(m) => m }
            .toRight(CompilerException(s"`$cls.$name` is not on the compile classpath"))
        )

    def call(m: JSymbol.MethodSymbol, args: List[JCTree.JCExpression]): JCTree.JCExpression =
      make.App(make.QualIdent(m), JList.from(args.asJava))
  }

  case class Compiled(
      key: String,
      shape: String,
      classes: List[ClassEmitter.Emitted],
      runtime: Boolean = false
  )

  def compile(
      sources: TreeRemapper.Sources,
      options: CompileOptions,
      parsed: Parsed
  ): Result[Compiled] = {
    val chain       = parsed.chain
    val provisional = StepPrograms.provisionalKey(chain)
    val inline      = parsed.functions.collect { case fn: Function.Inline => fn }
    if (inline.isEmpty && parsed.functions.nonEmpty) Compiled(provisional, chain.shape, Nil, runtime = true).success
    else if (inline.size != parsed.functions.size) "a stream chain cannot mix stored and inline steps".fail
    else
      for {
        bindings <- inline.traverse { case Function.Inline(lam, impl, _) =>
          LaunchSites
            .treeOf(sources, impl)
            .flatMap(
              LaunchSites.lowerCallable(sources, options, lam.symbol, _, impl, 0, Mode.Function)
            )
            .map(StepPrograms.Binding(lam, _))
        }
        lowered <- StepPrograms.lower(options, provisional, chain, bindings)
        key = StepPrograms.finalKey(provisional, lowered)
        classes <- lowered.traverse(
          _.assembly(options, key, sources.sourceFile).flatMap(ClassEmitter.compile(_, classOf[CompiledLaunch]))
        )
      } yield Compiled(key, chain.shape, classes)
  }

  private def boxed(synth: Synth, tree: JCTree.JCExpression): Result[JCTree.JCExpression] =
    if (Option(tree.`type`).exists(_.isPrimitive)) {
      val box = synth.types.boxedClass(tree.`type`)
      synth
        .method(
          box.flatName.toString,
          "valueOf",
          m =>
            m.`type`.getParameterTypes.size == 1 && synth.types.isSameType(m.`type`.getParameterTypes.head, tree.`type`)
        )
        .map(valueOf => synth.call(valueOf, List(tree)))
    } else tree.success

  private def entryOf(chain: Chain): String = {
    def elem = chain.elem match {
      case 'I' => "Int"
      case 'J' => "Long"
      case _   => "Double"
    }
    chain.terminal match {
      case Terminal.Total(_) | Terminal.Fold(_)      => s"run$elem"
      case Terminal.Count                            => "runLong"
      case Terminal.Extremum(_) | Terminal.Reduce(_) => s"runOptional$elem"
      case Terminal.Average                          => "runOptionalDouble"
      case Terminal.ToArray | Terminal.Sorted        => s"run${elem}Array"
      case Terminal.SortedBy(_)                      => s"run${elem}Array"
      case Terminal.Matches(_, _)                    => "runBoolean"
      case Terminal.ForEach(_) | Terminal.SetAll(_)  => "runVoid"
      case Terminal.Prefix(_) | Terminal.SortInPlace => "runVoid"
    }
  }

  def rewrite(sources: TreeRemapper.Sources, site: Site, parsed: Parsed, compiled: Compiled): Result[Unit] =
    sources.env match {
      case javac: JavacProcessingEnvironment =>
        val synth = Synth(javac)
        import synth.make
        val chain = parsed.chain
        for {
          source  <- if (chain.source.isRange) parsed.source.traverse(boxed(synth, _)) else parsed.source.success
          neutral <- parsed.neutral.toList.traverse(boxed(synth, _))
          captures <-
            if (compiled.runtime)
              synth
                .method(StreamsClass, "stored", _.`type`.getParameterTypes.size == 1)
                .map(m =>
                  List(
                    synth.call(
                      m,
                      List(synth.objectArray(parsed.functions.collect { case Function.Stored(_, tree) => tree }))
                    )
                  )
                )
            else
              parsed.functions.collect { case Function.Inline(_, _, args) => args }.flatten.traverse(boxed(synth, _))
          context <- parsed.context.fold(
            synth
              .method("polyregion.jvm.runtime.Context", "current", _.`type`.getParameterTypes.isEmpty)
              .map(synth.call(_, Nil))
          )(_.success)
          leading = if (chain.contextFirst) context :: source else source :+ context
          entry <- synth.method(StreamsClass, entryOf(chain), _.`type`.getParameterTypes.size == 4)
        } yield {
          site.decoded.root.meth = make.QualIdent(entry)
          site.decoded.root.typeargs = JList.nil[JCTree.JCExpression]()
          site.decoded.root.args = JList.of[JCTree.JCExpression](
            make.ClassLiteral(site.home),
            make.Literal(compiled.key),
            make.Literal(compiled.shape),
            synth.objectArray(leading ::: neutral ::: captures)
          )
        }
      case _ => "stream chains need the javac processing environment".fail
    }
}
