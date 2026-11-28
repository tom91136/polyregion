package polyregion.javalang

import cats.syntax.all.*
import com.sun.source.tree.Tree
import com.sun.tools.javac.code.{Symbol as JSymbol, Type as JType}
import com.sun.tools.javac.processing.JavacProcessingEnvironment
import com.sun.tools.javac.tree.{JCTree, TreeScanner}
import com.sun.tools.javac.util.List as JList
import polyregion.ast.{PolyAST as p, given, *}
import polyregion.javalang.LaunchCore.{Callable, Mode}
import polyregion.javalang.StreamChain.Decoded
import polyregion.javalang.StreamProgram.*
import polyregion.scalalang.LaunchConfig

import scala.collection.mutable
import scala.jdk.CollectionConverters.*

object StreamSites {

  private val OpsClass     = "polyregion.javalang.Ops"
  private val StreamsClass = "polyregion.javalang.Streams"

  case class Site(decoded: Decoded, within: Option[JSymbol.MethodSymbol], home: JSymbol.ClassSymbol)

  private class Finder(home: JSymbol.ClassSymbol, within: Option[JSymbol.MethodSymbol], sites: mutable.ListBuffer[Site])
      extends TreeScanner {

    override def visitClassDef(tree: JCTree.JCClassDecl): Unit = ()

    override def visitApply(a: JCTree.JCMethodInvocation): Unit =
      StreamChain.decode(a) match {
        case Some(decoded) =>
          sites += Site(decoded, within, home)
          decoded.chain.foreach { chain =>
            chain.lams
              .flatMap(lam => decoded.lambdas.get(lam.symbol).fold(List.empty[JCTree.JCExpression])(_._2))
              .foreach(_.accept(this))
            decoded.source.foreach(_.accept(this))
            decoded.context.foreach(_.accept(this))
          }
          if (decoded.chain.isLeft) super.visitApply(a)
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
    val context = env.getContext
    val make    = com.sun.tools.javac.tree.TreeMaker.instance(context).at(com.sun.tools.javac.util.Position.NOPOS)
    val names   = com.sun.tools.javac.util.Names.instance(context)
    val syms    = com.sun.tools.javac.code.Symtab.instance(context)
    val types   = com.sun.tools.javac.code.Types.instance(context)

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

    def symbolOf(impl: JSymbol.MethodSymbol): String = impl.owner match {
      case cls: JSymbol.ClassSymbol => s"${JavaTyper.structName(cls)}.${impl.name}"
      case _                        => impl.name.toString
    }
  }

  case class Compiled(
      key: String,
      shape: String,
      classes: List[(String, Offloader.Executable)],
      runtime: Boolean = false
  )

  def compile(
      sources: TreeRemapper.Sources,
      config: LaunchConfig,
      site: Site,
      chain: Chain
  ): Result[Compiled] = {
    val stored = site.decoded.stored
    if (stored.nonEmpty && chain.lams.exists(lam => !stored.contains(lam.symbol)))
      "a stream chain cannot mix stored and inline steps".fail
    else if (stored.nonEmpty) {
      val id = StreamProgram.identify(chain)
      Compiled(id.key, id.shape, Nil, runtime = true).success
    } else
      sources.env match {
        case javac: JavacProcessingEnvironment =>
          val synth       = new Synth(javac)
          val shape       = shapeOf(chain)
          val provisional = provisionalKey(chain, shape)
          val lowerLam = (lam: Lam, _: String, _: Int) =>
            for {
              impl <- site.decoded.lambdas
                .get(lam.symbol)
                .fold[Result[(JSymbol.MethodSymbol, List[JCTree.JCExpression])]](
                  s"no lambda for `${lam.symbol}`".fail
                )(_.success)
              tree <- LaunchSites.treeOf(sources, impl._1)
              callable <- LaunchSites.lowerCallable(
                sources,
                config,
                lam.symbol,
                0,
                tree,
                impl._1,
                0,
                Mode.Helper,
                Some(lam.symbol)
              )
            } yield StreamProgram.helper(callable)
          val lowerHelper = (name: String, entryName: String, index: Int, mode: Mode) =>
            for {
              impl <- synth.method(OpsClass, name)
              tree <- LaunchSites.treeOf(sources, impl)
              lowered <- LaunchSites.lowerCallable(
                sources,
                config,
                if (mode == Mode.Helper) s"helper_$name" else entryName,
                index,
                tree,
                impl,
                0,
                mode
              )
              result <-
                if (mode == Mode.Helper) stageHelper(lowered, p.Sym(synth.symbolOf(impl))) else lowered.success
            } yield result
          for {
            lowered <- compose(chain, config, provisional, lowerLam, lowerHelper)
            key = finalKey(provisional, lowered)
            classes <- lowered.traverse { (step, args) =>
              val fqcn = Streams.siteName(key, step.role)
              LaunchSites.compileStep(config, fqcn, step.identity, args, step.result.map(prim(_))).map(fqcn -> _)
            }
          } yield Compiled(key, shape, classes)
        case _ => "stream chains need the javac processing environment".fail
      }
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

  private def entryOf(chain: Chain): String = chain.terminal match {
    case Terminal.Sum | Terminal.ReduceId(_)              => chain.elem.toString.toLowerCase
    case Terminal.Count                                   => "j"
    case Terminal.Min | Terminal.Max | Terminal.Reduce(_) => "o" + chain.elem.toString.toLowerCase
    case Terminal.Average                                 => "od"
    case Terminal.ToArray                                 => chain.elem.toString.toLowerCase + "a"
    case Terminal.Matches(_, _)                           => "z"
    case _                                                => "v"
  }

  def rewrite(sources: TreeRemapper.Sources, site: Site, chain: Chain, compiled: Compiled): Result[Unit] =
    sources.env match {
      case javac: JavacProcessingEnvironment =>
        val synth = new Synth(javac)
        import synth.make
        for {
          src <- site.decoded.source match {
            case array :: Nil if !chain.source.isRange => List(array).success
            case lo :: hi :: Nil                       => List(lo, hi).traverse(boxed(synth, _))
            case _                                     => Nil.success
          }
          extras <- site.decoded.neutral.fold(List.empty[JCTree.JCExpression].success)(boxed(synth, _).map(List(_)))
          tail <-
            if (compiled.runtime) {
              val callables = chain.lams.map(lam => site.decoded.stored(lam.symbol))
              val array = {
                val a = make.NewArray(
                  make.Type(synth.syms.objectType),
                  JList.nil[JCTree.JCExpression](),
                  JList.from(callables.asJava)
                )
                a.`type` = JType.ArrayType(synth.syms.objectType, synth.syms.arrayClass)
                a
              }
              synth
                .method(StreamsClass, "stored", _.`type`.getParameterTypes.size == 1)
                .map(m => List(synth.call(m, List(array))))
            } else
              chain.lams
                .flatMap(lam => site.decoded.lambdas.get(lam.symbol).fold(List.empty[JCTree.JCExpression])(_._2))
                .traverse(boxed(synth, _))
          context <- site.decoded.context.fold(
            synth
              .method("polyregion.jvm.runtime.Context", "current", _.`type`.getParameterTypes.isEmpty)
              .map(synth.call(_, Nil))
          )(_.success)
          values =
            if (chain.contextFirst) context :: src ::: extras ::: tail
            else src ::: context :: extras ::: tail
          entry <- synth.method(StreamsClass, entryOf(chain), _.`type`.getParameterTypes.size == 4)
          array = {
            val a = make.NewArray(
              make.Type(synth.syms.objectType),
              JList.nil[JCTree.JCExpression](),
              JList.from(values.asJava)
            )
            a.`type` = JType.ArrayType(synth.syms.objectType, synth.syms.arrayClass)
            a
          }
        } yield {
          site.decoded.root.meth = make.QualIdent(entry)
          site.decoded.root.typeargs = JList.nil[JCTree.JCExpression]()
          site.decoded.root.args = JList.of[JCTree.JCExpression](
            make.ClassLiteral(site.home),
            make.Literal(compiled.key),
            make.Literal(compiled.shape),
            array
          )
        }
      case _ => "stream chains need the javac processing environment".fail
    }
}
