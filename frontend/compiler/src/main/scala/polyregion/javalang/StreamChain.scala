package polyregion.javalang

import com.sun.tools.javac.code.{Symbol as JSymbol, Type as JType}
import com.sun.tools.javac.tree.{JCTree, TreeInfo}
import polyregion.ast.*
import polyregion.stream.*
import polyregion.stream.Chain.{Combiner, Lam, Quantifier, Source, Stage, Terminal}

import scala.jdk.CollectionConverters.*

object StreamChain {

  enum Via {
    case Jdk, Par
  }

  enum Function(val lam: Lam) {
    case Inline(of: Lam, impl: JSymbol.MethodSymbol, captures: List[JCTree.JCExpression]) extends Function(of)
    case Stored(of: Lam, tree: JCTree.JCExpression)                                       extends Function(of)
  }

  case class Parsed(
      chain: Chain,
      source: List[JCTree.JCExpression],
      functions: List[Function],
      neutral: Option[JCTree.JCExpression],
      context: Option[JCTree.JCExpression],
      parallel: Boolean
  )

  case class Decoded(root: JCTree.JCMethodInvocation, via: Via, parsed: Result[Parsed])

  private case class Partial(
      source: Source,
      trees: List[JCTree.JCExpression],
      functions: List[Function] = Nil,
      stages: List[Stage] = Nil,
      sorted: Boolean = false,
      context: Option[JCTree.JCExpression] = None,
      parallel: Boolean = false
  ) {
    def stage(tree: JCTree.JCExpression)(f: Lam => Stage): Result[Partial] =
      if (sorted) "`sorted` is only lowered as the last stage before `toArray`".fail
      else
        functionOf(tree, functions.size).map(fn => copy(functions = functions :+ fn, stages = stages :+ f(fn.lam)))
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
          cls.getInterfaces.asScala.exists(serializable(_))
        case _ => false
      })

  // the element kind after `tree`, so a mapping stage reads its result kind from it
  private def kindOfStream(tree: JCTree.JCExpression): Option[(Via, Char)] =
    Option(tree.`type`).map(_.tsym.flatName.toString).flatMap { name =>
      JdkKinds.get(name).map(Via.Jdk -> _).orElse(ParKinds.get(name).map(Via.Par -> _))
    }

  private def functionOf(tree: JCTree.JCExpression, position: Int): Result[Function] =
    LaunchSites.lambdaOf(tree) match {
      case Some((call: JCTree.JCMethodInvocation, impl)) =>
        if (impl.isStatic) {
          val symbol = JavaTyper.methodName(impl)
          val args   = call.args.asScala.toList
          val lam    = Lam(symbol, s"$symbol:${impl.`type`}", args.size, impl.`type`.getParameterTypes.size)
          Function.Inline(lam, impl, args).success
        } else s"a stream lambda cannot bind a receiver, `${impl.owner}.${impl.name}` is an instance method".fail
      case _ if Option(tree.`type`).exists(tpe => serializable(tpe)) =>
        val symbol = s"$$stored$position"
        Function.Stored(Lam(symbol, s"$symbol:stored", captured = 0, params = 1), tree).success
      case _ => "a stream operation must take a lambda expression or a static method reference".fail
    }

  private def chainUpTo(tree: JCTree.JCExpression): Result[Partial] = {
    val expr = TreeInfo.skipParens(tree)
    (expr, methodOf(expr)) match {
      case (a: JCTree.JCMethodInvocation, Some(m)) =>
        val owner = ownerOf(m)
        val name  = m.name.toString
        val args  = a.args.asScala.toList.map(TreeInfo.skipParens(_))
        (owner, name) match {
          case ("java.util.stream.IntStream", "range" | "rangeClosed") =>
            Partial(Source.Range('I', name == "rangeClosed"), args).success
          case ("java.util.stream.LongStream", "range" | "rangeClosed") =>
            Partial(Source.Range('J', name == "rangeClosed"), args).success
          case ("java.util.Arrays", "stream") if args.size == 1 =>
            ArrayKinds
              .get(typeName(args.head))
              .toRight(CompilerException("Arrays.stream is only lowered for int[], long[] and double[]"))
              .map(kind => Partial(Source.Array(kind), args))
          case (ParClass, "ints" | "longs" | "doubles") =>
            Partial(Source.Array(ParFactory(name)), args).success
          case (ParClass, "range" | "rangeClosed") =>
            val kind = PrimitiveKinds.getOrElse(m.`type`.getParameterTypes.head.toString, 'I')
            Partial(Source.Range(kind, name == "rangeClosed"), args).success
          case _ =>
            (kindOfStream(expr), receiver(a)) match {
              case (Some((via, kind)), Some(inner)) =>
                chainUpTo(inner).flatMap { up =>
                  name match {
                    case "parallel"   => up.copy(parallel = true).success
                    case "sequential" => up.copy(parallel = false).success
                    case "unordered"  => up.success
                    case "on" if via == Via.Par =>
                      if (up.context.isDefined) "a .par chain selects its context once".fail
                      else up.copy(context = Some(args.head)).success
                    case "filter"                                         => up.stage(args.head)(Stage.Filter(_))
                    case "map" | "mapToInt" | "mapToLong" | "mapToDouble" => up.stage(args.head)(Stage.Map(_, kind))
                    case "sorted" if args.isEmpty                         => up.copy(sorted = true).success
                    case other => s"`$other` is not a lowered stream operation".fail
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
      val owner = ownerOf(m)
      val name  = m.name.toString
      val args  = root.args.asScala.toList.map(TreeInfo.skipParens(_))
      val via   = if (owner == ParClass || ParKinds.contains(owner)) Via.Par else Via.Jdk
      val parsed: Option[Result[Parsed]] =
        if (ArrayCalls.get(owner).exists(_.contains(name))) Some(arrays(name, args))
        else if ((JdkKinds.contains(owner) || ParKinds.contains(owner)) && Terminals.contains(name))
          Some(terminal(root, name, args))
        else if (via == Via.Par)
          Some(s"`$owner.$name` is not part of a .par chain that ends in a terminal operation".fail)
        else None
      parsed.map(Decoded(root, via, _))
    }

  private def arrays(name: String, args: List[JCTree.JCExpression]): Result[Parsed] = {
    val (contexts, rest) = args.span(typeName(_) == ContextType)
    val sorting          = name == "parallelSort" || name == "sort"
    for {
      array <- rest.headOption.toRight(CompilerException(s"`$name` has no array"))
      kind <- (if (sorting) SortKinds else ArrayKinds)
        .get(typeName(array))
        .toRight(
          CompilerException(
            s"`$name` is only lowered for int[], long[], double[]${if (sorting) " and float[]" else ""}"
          )
        )
      function <- rest.tail match {
        case Nil if sorting         => None.success
        case List(step) if !sorting => functionOf(step, 0).map(Some(_))
        case _                      => s"`$name` with a range or a comparator is not lowered".fail
      }
      terminal = function.map(_.lam).fold(Terminal.SortInPlace) { lam =>
        if (name == "parallelSetAll" || name == "setAll") Terminal.SetAll(lam) else Terminal.Prefix(lam)
      }
    } yield Parsed(
      Chain(Source.Array(kind), Nil, terminal, contextFirst = contexts.nonEmpty),
      List(array),
      function.toList,
      None,
      contexts.headOption,
      parallel = true
    )
  }

  private def terminal(
      root: JCTree.JCMethodInvocation,
      name: String,
      args: List[JCTree.JCExpression]
  ): Result[Parsed] =
    for {
      up <- receiver(root).toRight(CompilerException(s"`$name` has no receiver")).flatMap(chainUpTo(_))
      plain = Parsed(
        Chain(up.source, up.stages, Terminal.ToArray),
        up.trees,
        up.functions,
        None,
        up.context,
        up.parallel
      )
      ending = (terminal: Terminal) => plain.copy(chain = plain.chain.copy(terminal = terminal))
      taking = (step: JCTree.JCExpression, terminal: Lam => Terminal) =>
        functionOf(step, up.functions.size).map(fn => ending(terminal(fn.lam)).copy(functions = up.functions :+ fn))
      _ <-
        if (up.sorted && name != "toArray") "`sorted` is only lowered as the last stage before `toArray`".fail
        else ().success
      parsed <- (name, args) match {
        case ("sum", Nil)                 => ending(Terminal.Total(Combiner.Sum)).success
        case ("count", Nil)               => ending(Terminal.Count).success
        case ("min", Nil)                 => ending(Terminal.Extremum(Combiner.Min)).success
        case ("max", Nil)                 => ending(Terminal.Extremum(Combiner.Max)).success
        case ("average", Nil)             => ending(Terminal.Average).success
        case ("toArray", Nil)             => ending(if (up.sorted) Terminal.Sorted else Terminal.ToArray).success
        case ("anyMatch", List(step))     => taking(step, Terminal.Matches(Quantifier.Any, _))
        case ("allMatch", List(step))     => taking(step, Terminal.Matches(Quantifier.All, _))
        case ("noneMatch", List(step))    => taking(step, Terminal.Matches(Quantifier.None, _))
        case ("forEach", List(step))      => taking(step, Terminal.ForEach(_))
        case ("forEachOrdered", _)        => "`forEachOrdered` keeps the encounter order and is not lowered".fail
        case ("reduce", List(zero, step)) => taking(step, Terminal.Fold(_)).map(_.copy(neutral = Some(zero)))
        case ("reduce", List(step))       => taking(step, Terminal.Reduce(_))
        case _                            => s"`$name` is not a lowered stream terminal".fail
      }
    } yield parsed
}
