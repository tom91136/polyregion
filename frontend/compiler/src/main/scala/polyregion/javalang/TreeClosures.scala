package polyregion.javalang

import com.sun.source.tree.*
import com.sun.tools.javac.code.Symbol as JSymbol
import polyregion.ast.PolyAST as p

import scala.annotation.tailrec
import scala.jdk.CollectionConverters.*

private object TreeClosures {

  import TreeExpressions.*
  import TreeScope.*
  import TreeSymbols.*

  // closureOf lowers captured arguments as it goes, so it cannot serve as a predicate
  @tailrec
  def isClosureTree(scope: Scope, t: ExpressionTree): Boolean = t match {
    case par: ParenthesizedTree   => isClosureTree(scope, par.getExpression)
    case tc: TypeCastTree         => isClosureTree(scope, tc.getExpression)
    case id: IdentifierTree       => symOf(id).exists(scope.closures.contains(_))
    case mi: MethodInvocationTree => dynamicSym(mi).flatMap(metafactoryImpl(_)).isDefined
    case _                        => false
  }

  @tailrec
  def closureOf(
      scope: Scope,
      t: ExpressionTree
  ): Option[Lower[Closure]] = t match {
    case par: ParenthesizedTree => closureOf(scope, par.getExpression)
    case tc: TypeCastTree       => closureOf(scope, tc.getExpression)
    case id: IdentifierTree     => symOf(id).flatMap(scope.closures.get(_)).map(Lower.pure(_))
    case mi: MethodInvocationTree =>
      dynamicSym(mi).flatMap(metafactoryImpl(_)).map { impl =>
        argValues(scope, mi.getArguments.asScala.toList).map(Closure(impl, _))
      }
    case _ => None
  }

  // no implementation is visible for a functional value made outside the region, the JVM spins its class at run time
  def capturedClosures(
      localTrees: Map[JSymbol.MethodSymbol, MethodTree],
      entry: MethodTree
  ): Map[JSymbol, Closure] = {
    val entrySym = methodDeclSym(entry)
    // $deserializeLambda$ holds a second call site per lambda, unrelated to where the value was made
    val trees = localTrees.values.filter(_.getName.toString != "$deserializeLambda$").toList
    val sites = trees.flatMap { m =>
      LambdaOutliner.collectTree(m) {
        case mi: MethodInvocationTree if dynamicSym(mi).flatMap(metafactoryImpl(_)).contains(entrySym) => mi :: Nil
        case _                                                                                         => Nil
      }
    }
    sites match {
      case site :: Nil =>
        val actuals = site.getArguments.asScala.toList.drop(if (entrySym.isStatic) 0 else 1)
        val params  = entry.getParameters.asScala.toList
        if (actuals.sizeCompare(params) != 0) Map.empty
        else
          params
            .zip(actuals)
            .flatMap {
              case (param, id: IdentifierTree) => symOf(id).flatMap(soleClosureWrite(trees, _)).map(declOf(param) -> _)
              case _                           => None
            }
            .toMap
      case _ => Map.empty
    }
  }

  private def soleClosureWrite(trees: List[MethodTree], v: JSymbol): Option[Closure] = v match {
    case _: JSymbol.VarSymbol =>
      val writes = trees.flatMap { m =>
        LambdaOutliner.collectTree(m) {
          case d: VariableTree if declOf(d) == v                     => Option(d.getInitializer).toList
          case a: AssignmentTree if symOf(a.getVariable).contains(v) => a.getExpression :: Nil
          case _                                                     => Nil
        }
      }
      writes match {
        case (mi: MethodInvocationTree) :: Nil if mi.getArguments.isEmpty =>
          dynamicSym(mi).flatMap(metafactoryImpl(_)).map(Closure(_, Nil))
        case _ => None
      }
    case _ => None
  }

  def argValues(
      scope: Scope,
      args: List[? <: ExpressionTree]
  ): Lower[List[Either[p.Term, Closure]]] = lowerAll(args) { a =>
    closureOf(scope, a) match {
      case Some(r) => r.map(Right(_))
      case None    => mapTerm(scope, a).map(Left(_))
    }
  }
}
