package polyregion.javalang

import cats.syntax.all.*
import com.sun.source.tree.Tree
import com.sun.tools.javac.code.{Symbol as JSymbol, Type as JType}
import com.sun.tools.javac.processing.JavacProcessingEnvironment
import com.sun.tools.javac.tree.{JCTree, TreeScanner}
import com.sun.tools.javac.util.List as JList
import polyregion.ast.*
import polyregion.javalang.LaunchCore.Mode
import polyregion.javalang.LaunchSites.StepArg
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
            chain.lams.flatMap(_.args).foreach(_.accept(this))
            chain.source match {
              case Source.Array(array, _)         => array.accept(this)
              case Source.Range(lo = lo, hi = hi) => lo.accept(this); hi.accept(this)
            }
            chain.context.foreach(_.accept(this))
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

  case class Compiled(key: String, shape: String, classes: List[(String, Offloader.Executable)])

  def compile(
      sources: TreeRemapper.Sources,
      config: LaunchConfig,
      chain: Chain,
      home: JSymbol.ClassSymbol
  ): Result[Compiled] =
    sources.env match {
      case javac: JavacProcessingEnvironment =>
        val synth       = Synth(javac)
        val ops         = (name: String) => synth.method(OpsClass, name)
        val frame       = Frame(synth, home, chain, ops)
        val shape       = shapeOf(chain)
        val provisional = provisionalKey(chain, shape)
        for {
          steps <- plan(chain)
          lowered <- steps.traverse { step =>
            val fqcn      = Streams.siteName(provisional, step.role)
            val entryName = LaunchCore.normalise(fqcn.substring(fqcn.lastIndexOf('.') + 1))
            step.args.zipWithIndex
              .traverse {
                case (Arg.Scalar(kind), _) => StepArg.Scalar(prim(kind)).success
                case (Arg.Array(kind), _)  => StepArg.Array(prim(kind)).success
                case (Arg.Forward(name), i) =>
                  for {
                    impl     <- ops(name)
                    tree     <- LaunchSites.treeOf(sources, impl)
                    callable <- LaunchSites.lowerCallable(sources, config, entryName, i, tree, impl, 0, Mode.Site)
                  } yield StepArg.Fn(callable)
                case (Arg.Fn(spec), i) =>
                  for {
                    built <- program(frame, s"stream_${step.role}_$i", spec)
                    (decl, msym, captured) = built
                    callable <- LaunchSites.lowerCallable(
                      sources,
                      config,
                      entryName,
                      i,
                      decl,
                      msym,
                      captured,
                      Mode.Site
                    )
                  } yield StepArg.Fn(callable)
              }
              .map(step -> _)
          }
          key = finalKey(provisional, lowered)
          classes <- lowered.traverse { (step, args) =>
            val fqcn = Streams.siteName(key, step.role)
            LaunchSites.compileStep(config, fqcn, step.identity, args, step.result.map(prim(_))).map(fqcn -> _)
          }
        } yield Compiled(key, shape, classes)
      case _ => "stream chains need the javac processing environment".fail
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
    case Terminal.Sum | Terminal.ReduceId(_, _)           => chain.elem.toString.toLowerCase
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
        val synth = Synth(javac)
        import synth.make
        for {
          src <- chain.source match {
            case Source.Array(array, _)     => List(array).success
            case Source.Range(lo, hi, _, _) => List(lo, hi).traverse(boxed(synth, _))
          }
          extras <- chain.terminal match {
            case Terminal.ReduceId(identity, _) => boxed(synth, identity).map(List(_))
            case _                              => Nil.success
          }
          captured <- chain.lams.flatMap(_.args).traverse(boxed(synth, _))
          context <- chain.context.fold(
            synth
              .method("polyregion.jvm.runtime.Context", "current", _.`type`.getParameterTypes.isEmpty)
              .map(synth.call(_, Nil))
          )(_.success)
          values =
            if (chain.contextFirst) context :: src ::: extras ::: captured
            else src ::: context :: extras ::: captured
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
          chain.root.meth = make.QualIdent(entry)
          chain.root.typeargs = JList.nil[JCTree.JCExpression]()
          chain.root.args = JList.of[JCTree.JCExpression](
            make.ClassLiteral(site.home),
            make.Literal(compiled.key),
            make.Literal(compiled.shape),
            array
          )
        }
      case _ => "stream chains need the javac processing environment".fail
    }
}
