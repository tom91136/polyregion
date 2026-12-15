package polyregion.javalang

import cats.syntax.all.*
import com.sun.source.tree.*
import com.sun.tools.javac.code.Symbol as JSymbol
import com.sun.tools.javac.tree.JCTree
import polyregion.ast.{PolyAST as p, *}
import polyregion.bytecode.ClassLayouts

import javax.lang.model.`type`.DeclaredType
import javax.lang.model.element.TypeElement
import scala.collection.immutable.ListSet
import scala.jdk.CollectionConverters.*

private object TreeObjects {

  import TreeCalls.*
  import TreeExpressions.*
  import TreeScope.*
  import TreeStatements.*
  import TreeSymbols.*
  import TreeTerms.*

  private def zeroFields(
      scope: Scope,
      elem: TypeElement,
      root: p.Named,
      path: List[p.PathStep] = Nil
  ): Lower[Unit] =
    lowerEach(JavaTyper.structFields(elem)) { (name, mirror) =>
      JavaTyper.typer(mirror).lower.flatMap { tpe =>
        val steps               = path :+ p.PathStep.Field(name)
        val slot: p.Term.Select = p.Term.Select(root, steps, tpe)
        tpe match {
          case p.Type.Ptr(c, s) =>
            emit(p.Stmt.Mut(slot, p.Expr.Alias(p.Term.NullPtrConst(c, s, p.Region.Opaque))))
          case p.Type.Struct(_, _) =>
            mirror match {
              case d: DeclaredType =>
                d.asElement match {
                  case e: TypeElement => zeroFields(scope, e, root, steps)
                  case _              => s"Cannot clear the field `$name` of ${tpe.repr}".fail.lower
                }
              case _ => s"Cannot clear the field `$name` of ${tpe.repr}".fail.lower
            }
          case _ =>
            zeroOf(tpe).lower.flatMap(z => emit(p.Stmt.Mut(slot, p.Expr.Alias(z))))
        }
      }
    }

  def construct(scope: Scope, jc: JCTree.JCNewClass): Lower[p.Expr] =
    for {
      tpe <- JavaTyper.typer(jcType(jc)).lower
      struct <- (tpe match {
        case s: p.Type.Struct => s.success
        case other            => s"Cannot allocate ${other.repr} with `new`".fail
      }).lower
      ctor <- Option(jc.constructor)
        .collect { case m: JSymbol.MethodSymbol => m }
        .failIfEmpty(s"`$jc` names no resolved constructor")
        .lower
      elem <- (ctor.owner match {
        case c: JSymbol.ClassSymbol => Some(c)
        case _                      => None
      }).failIfEmpty(s"`${fullName(ctor)}` is not owned by a class").lower
      _ <- superFieldsOf(scope, elem).lower
      tree <- scope.inputs
        .treeOf(ctor)
        .orElse(scope.inputs.ctorOf(elem, jc.args.size))
        .failIfEmpty(s"No constructor body available for `${elem.flatName}`, so `new` cannot be lowered")
        .lower
      args <- lowerAll(jc.args.asScala.toList)(a => mapTerm(scope, a))
      self = p.Named(scope.uniqueName("new$"), struct)
      _ <- emit(p.Stmt.Var(self, None))
      witness = Findings(witnessed = ListSet(elem))
      _ <- found(witness)
      _ <- zeroFields(scope, elem, self)
      _ <- inlineCtor(scope.copy(known = scope.known |+| witness), ctor, tree, self, args)
    } yield selectExpr(Nil, self)

  // an enum constant travels as its ordinal, so the state `Enum` declares never reaches a layout
  private val EnumOrObject = Set("java.lang.Object", "java.lang.Enum")

  def superclassOf(inputs: Inputs, c: TypeElement): Result[Option[TypeElement]] =
    Option(c.getSuperclass)
      .flatMap(t => Option(inputs.types.asElement(t)))
      .collect { case s: TypeElement if !EnumOrObject(s.getQualifiedName.toString) => s }
      .success

  def stateFrom(inputs: Inputs, from: TypeElement): Result[Option[TypeElement]] =
    ClassLayouts.stateAlong(from)(c => JavaTyper.stateFields(c).nonEmpty.success)(superclassOf(inputs, _))

  def stateAbove(inputs: Inputs, elem: TypeElement): Result[Option[TypeElement]] =
    superclassOf(inputs, elem).flatMap(_.fold(Option.empty[TypeElement].success)(stateFrom(inputs, _)))

  def stateNames(c: TypeElement): String = JavaTyper.stateFields(c).map(_.getSimpleName).mkString(", ")

  private def superFieldsOf(scope: Scope, elem: JSymbol.ClassSymbol): Result[Unit] =
    stateAbove(scope.inputs, elem).flatMap {
      case Some(sup) =>
        (s"Cannot allocate `${elem.flatName}`: its supertype `${sup.getQualifiedName}` carries instance " +
          s"state (${stateNames(sup)}), which this layout has no room for").fail
      case None => ().success
    }

  private def inlineCtor(
      scope: Scope,
      ctor: JSymbol.MethodSymbol,
      tree: MethodTree,
      self: p.Named,
      args: List[p.Term]
  ): Lower[Unit] = {
    val params = tree.getParameters.asScala.toList
    val stmts  = tree.getBody.getStatements.asScala.toList
    if (scope.isInlining(ctor)) s"`${fullName(ctor)}` constructs itself".fail.lower
    else if (params.size != args.size)
      s"`${fullName(ctor)}` takes ${params.size} argument(s) but ${args.size} were supplied".fail.lower
    else {
      val inner = scope.copy(inlining = scope.inlining + ctor, receiver = Some(self))
      for {
        bound <- bindInlineParams(inner, params, args.map(Left(_)))
        _     <- mapStmts(bound, stmts)
      } yield ()
    }
  }
}
