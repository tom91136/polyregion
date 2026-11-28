package polyregion.javalang

import com.sun.tools.javac.code.{Symbol as JSymbol, Type as JType}
import com.sun.tools.javac.tree.{JCTree, TreeInfo}
import polyregion.ast.*

import scala.collection.mutable
import scala.jdk.CollectionConverters.*

object StreamChain {
  import polyregion.javalang.StreamProgram.*

  case class Decoded(
      root: JCTree.JCMethodInvocation,
      via: Via,
      chain: Result[Chain],
      source: List[JCTree.JCExpression],
      neutral: Option[JCTree.JCExpression],
      lambdas: Map[String, (JSymbol.MethodSymbol, List[JCTree.JCExpression])],
      context: Option[JCTree.JCExpression],
      stored: Map[String, JCTree.JCExpression]
  )

  private final class Recorder {
    val lambdas                           = mutable.Map.empty[String, (JSymbol.MethodSymbol, List[JCTree.JCExpression])]
    val stored                            = mutable.Map.empty[String, JCTree.JCExpression]
    var source: List[JCTree.JCExpression] = Nil
    var neutral: Option[JCTree.JCExpression] = None
    var context: Option[JCTree.JCExpression] = None
  }

  private val JdkKinds = Map(
    "java.util.stream.IntStream"    -> 'I',
    "java.util.stream.LongStream"   -> 'J',
    "java.util.stream.DoubleStream" -> 'D'
  )

  private val ParKinds = Map(
    "polyregion.javalang.ParInt"    -> 'I',
    "polyregion.javalang.ParLong"   -> 'J',
    "polyregion.javalang.ParDouble" -> 'D'
  )

  private val ArrayKinds = Map("int[]" -> 'I', "long[]" -> 'J', "double[]" -> 'D')

  private val SortKinds = ArrayKinds + ("float[]" -> 'F')

  private val PrimitiveKinds = Map("int" -> 'I', "long" -> 'J', "double" -> 'D')

  private val ParFactory = Map("ints" -> 'I', "longs" -> 'J', "doubles" -> 'D')

  private val ParClass = "polyregion.javalang.Par"

  private val ContextType = "polyregion.jvm.runtime.Context"

  private val Terminals = Set(
    "sum",
    "count",
    "min",
    "max",
    "average",
    "toArray",
    "anyMatch",
    "allMatch",
    "noneMatch",
    "forEach",
    "forEachOrdered",
    "reduce"
  )

  private val ArrayCalls = Map(
    "java.util.Arrays" -> Set("parallelSetAll", "parallelPrefix", "parallelSort"),
    ParClass           -> Set("setAll", "prefix", "sort")
  )

  private def methodOf(tree: JCTree.JCExpression): Option[JSymbol.MethodSymbol] = tree match {
    case a: JCTree.JCMethodInvocation =>
      TreeInfo.symbol(a.meth) match {
        case m: JSymbol.MethodSymbol => Some(m)
        case _                       => None
      }
    case _ => None
  }

  private def receiver(a: JCTree.JCMethodInvocation): Option[JCTree.JCExpression] = a.meth match {
    case select: JCTree.JCFieldAccess => Some(TreeInfo.skipParens(select.selected))
    case _                            => None
  }

  private def ownerOf(m: JSymbol.MethodSymbol): String = m.owner.flatName.toString

  private def typeName(tree: JCTree.JCExpression): String = Option(tree.`type`).fold("")(_.toString)

  private def serializable(tpe: JType): Boolean =
    tpe.tsym.flatName.toString == "java.io.Serializable" ||
      (tpe.tsym match {
        case cls: JSymbol.ClassSymbol =>
          cls.getInterfaces.asScala.exists(i => serializable(i.asInstanceOf[JType]))
        case _ => false
      })

  private def kindOfStream(tree: JCTree.JCExpression): Option[(Via, Char)] =
    Option(tree.`type`).map(_.tsym.flatName.toString).flatMap { name =>
      JdkKinds.get(name).map(Via.Jdk -> _).orElse(ParKinds.get(name).map(Via.Par -> _))
    }

  private def symbolOf(impl: JSymbol.MethodSymbol): String = impl.owner match {
    case cls: JSymbol.ClassSymbol => s"${JavaTyper.structName(cls)}.${impl.name}"
    case _                        => impl.name.toString
  }

  private def lam(tree: JCTree.JCExpression)(using recorder: Recorder): Result[Lam] =
    LaunchSites.lambdaOf(tree) match {
      case Some((call: JCTree.JCMethodInvocation, impl)) =>
        if (impl.isStatic) {
          val symbol = symbolOf(impl)
          val args   = call.args.asScala.toList
          recorder.lambdas(symbol) = (impl, args)
          Right(Lam(symbol, s"$symbol:${impl.`type`}", args.size, impl.`type`.getParameterTypes.size))
        } else s"a stream lambda cannot bind a receiver, `${impl.owner}.${impl.name}` is an instance method".fail
      case _ if Option(tree.`type`).exists(tpe => serializable(tpe)) =>
        val symbol = s"$$stored${recorder.stored.size}"
        recorder.stored(symbol) = tree
        Right(
          Lam(
            symbol = symbol,
            key = s"$symbol:stored",
            captured = 0,
            params = 1,
            stored = true
          )
        )
      case _ => "a stream operation must take a lambda expression or a static method reference".fail
    }

  private case class Spine(
      via: Via,
      source: Source,
      stages: List[Stage],
      context: Option[JCTree.JCExpression],
      parallel: Option[Boolean]
  )

  private def source(via: Via, source: Source, trees: List[JCTree.JCExpression])(using rec: Recorder): Result[Spine] = {
    rec.source = trees
    Right(Spine(via, source, Nil, None, None))
  }

  private def spine(tree: JCTree.JCExpression)(using Recorder): Result[Spine] = {
    val expr = TreeInfo.skipParens(tree)
    (expr, methodOf(expr)) match {
      case (a: JCTree.JCMethodInvocation, Some(m)) =>
        val owner = ownerOf(m)
        val name  = m.name.toString
        val args  = a.args.asScala.toList.map(TreeInfo.skipParens(_))
        (owner, name) match {
          case ("java.util.stream.IntStream", "range" | "rangeClosed") =>
            source(Via.Jdk, Source.Range('I', name == "rangeClosed"), List(args(0), args(1)))
          case ("java.util.stream.LongStream", "range" | "rangeClosed") =>
            source(Via.Jdk, Source.Range('J', name == "rangeClosed"), List(args(0), args(1)))
          case ("java.util.Arrays", "stream") if args.size == 1 =>
            ArrayKinds
              .get(typeName(args.head))
              .toRight(CompilerException("Arrays.stream is only lowered for int[], long[] and double[]"))
              .flatMap(k => source(Via.Jdk, Source.Array(k), List(args.head)))
          case (ParClass, "ints" | "longs" | "doubles") =>
            source(Via.Par, Source.Array(ParFactory(name)), List(args.head))
          case (ParClass, "range" | "rangeClosed") =>
            val kind = PrimitiveKinds.getOrElse(m.`type`.getParameterTypes.head.toString, 'I')
            source(Via.Par, Source.Range(kind, name == "rangeClosed"), List(args(0), args(1)))
          case _ =>
            (kindOfStream(expr), receiver(a)) match {
              case (Some((via, k)), Some(inner)) =>
                spine(inner).flatMap { up =>
                  name match {
                    case "parallel"   => Right(up.copy(parallel = Some(true)))
                    case "sequential" => Right(up.copy(parallel = Some(false)))
                    case "unordered"  => Right(up)
                    case "on" if via == Via.Par =>
                      if (up.context.isDefined) "a .par chain selects its context once".fail
                      else Right(up.copy(context = Some(args.head)))
                    case "map"    => lam(args.head).map(l => up.copy(stages = up.stages :+ Stage.Map(l, k, k)))
                    case "filter" => lam(args.head).map(l => up.copy(stages = up.stages :+ Stage.Filter(l, k)))
                    case "mapToInt" | "mapToLong" | "mapToDouble" =>
                      val to = name match {
                        case "mapToInt"  => 'I'
                        case "mapToLong" => 'J'
                        case _           => 'D'
                      }
                      lam(args.head).map(l => up.copy(stages = up.stages :+ Stage.Map(l, k, to)))
                    case "sorted" if args.isEmpty => Right(up.copy(stages = up.stages :+ Stage.Sorted(k)))
                    case other                    => s"`$other` is not a lowered stream operation".fail
                  }
                }
              case _ => s"`$owner.$name` is not a lowered stream source".fail
            }
        }
      case _ => "a stream chain must be a single expression".fail
    }
  }

  def decode(root: JCTree.JCMethodInvocation): Option[Decoded] =
    methodOf(root).flatMap { m =>
      given Recorder = new Recorder
      val owner      = ownerOf(m)
      val name       = m.name.toString
      val args       = root.args.asScala.toList.map(TreeInfo.skipParens(_))
      val chain: Option[Result[Chain]] =
        if (ArrayCalls.get(owner).exists(_.contains(name)))
          Some(arrays(m, args))
        else if (JdkKinds.contains(owner) && Terminals.contains(name))
          Some(terminal(root, m, args))
        else if (ParKinds.contains(owner) && Terminals.contains(name))
          Some(terminal(root, m, args))
        else if (ParKinds.contains(owner) || owner == ParClass)
          Some(s"`$owner.$name` is not part of a .par chain that ends in a terminal operation".fail)
        else None
      chain.map { result =>
        val via = if (owner == ParClass || ParKinds.contains(owner)) Via.Par else Via.Jdk
        Decoded(
          root,
          via,
          result,
          summon[Recorder].source,
          summon[Recorder].neutral,
          summon[Recorder].lambdas.toMap,
          summon[Recorder].context,
          summon[Recorder].stored.toMap
        )
      }
    }

  private def arrays(m: JSymbol.MethodSymbol, args: List[JCTree.JCExpression])(using rec: Recorder): Result[Chain] = {
    val name    = m.name.toString
    val via     = if (ownerOf(m) == ParClass) Via.Par else Via.Jdk
    val context = args.headOption.filter(typeName(_) == ContextType)
    val rest    = if (context.isDefined) args.tail else args
    val sorting = name == "parallelSort" || name == "sort"
    rec.context = context
    for {
      array <- rest.headOption.toRight(CompilerException(s"`$name` has no array"))
      kind <- (if (sorting) SortKinds else ArrayKinds)
        .get(typeName(array))
        .toRight(
          CompilerException(
            s"`$name` is only lowered for int[], long[], double[]${if (sorting) " and float[]" else ""}"
          )
        )
      _ <-
        if (rest.size == (if (sorting) 1 else 2)) Right(())
        else s"`$name` with a range or a comparator is not lowered".fail
      terminal <-
        if (sorting) Right(Terminal.SortInPlace)
        else if (name.endsWith("SetAll") || name == "setAll") lam(rest(1)).map(Terminal.SetAll(_))
        else lam(rest(1)).map(Terminal.Prefix(_))
    } yield {
      rec.source = List(array)
      Chain(via, Source.Array(kind), Nil, terminal, contextFirst = context.isDefined, parallel = true)
    }
  }

  private def terminal(
      root: JCTree.JCMethodInvocation,
      m: JSymbol.MethodSymbol,
      args: List[JCTree.JCExpression]
  )(using rec: Recorder): Result[Chain] = {
    val name = m.name.toString
    for {
      up <- receiver(root).toRight(CompilerException(s"`$name` has no receiver")).flatMap(spine(_))
      terminal <- (name, args) match {
        case ("sum", Nil)            => Right(Terminal.Sum)
        case ("count", Nil)          => Right(Terminal.Count)
        case ("min", Nil)            => Right(Terminal.Min)
        case ("max", Nil)            => Right(Terminal.Max)
        case ("average", Nil)        => Right(Terminal.Average)
        case ("toArray", Nil)        => Right(Terminal.ToArray)
        case ("anyMatch", List(p))   => lam(p).map(Terminal.Matches(Match.Any, _))
        case ("allMatch", List(p))   => lam(p).map(Terminal.Matches(Match.All, _))
        case ("noneMatch", List(p))  => lam(p).map(Terminal.Matches(Match.None, _))
        case ("forEach", List(f))    => lam(f).map(Terminal.ForEach(_))
        case ("forEachOrdered", _)   => "`forEachOrdered` keeps the encounter order and is not lowered".fail
        case ("reduce", List(_, op)) => lam(op).map(op0 => Terminal.ReduceId(op0))
        case ("reduce", List(op))    => lam(op).map(Terminal.Reduce(_))
        case _                       => s"`$name` is not a lowered stream terminal".fail
      }
    } yield {
      rec.context = up.context
      rec.neutral = (name, args) match {
        case ("reduce", List(identity, _)) => Some(identity)
        case _                             => None
      }
      Chain(up.via, up.source, up.stages, terminal, contextFirst = false, parallel = up.parallel.contains(true))
    }
  }
}
