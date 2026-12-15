package polyregion.ast.pass

import polyregion.ast.Traversal.*
import polyregion.ast.{Log, PolyAST as p, *}
import polyregion.ast.pass.TypeOps.pathType
import polyregion.ast.pass.TypeOps.width

// XXX keep this header when editing the pass: update it, do not remove it
// makes the physical type of every source lvalue explicit. a Select is first typed as its declared storage;
// consumers that intentionally view equal-width scalar bits through another type receive an explicit BitCast.
// Boolean views use numeric Cast because their source representation is a truth value, not a bit pattern
// examples:
//   struct S { i32 bits }; select(s.bits): f32  ->  bitcast(select(s.bits): i32, f32)
//   select(s.value): i32 = rhs, value: f32     ->  select(s.value): f32 = bitcast(rhs, f32)
// edge cases:
//   differently-sized or aggregate views     ->  rejected instead of guessed by the source renderer
//   reinterpretation in a while condition    ->  recomputed on every iteration
//   reinterpretation in a for-range bound    ->  an error
//   erased callable member (FnRef)           ->  left alone, its byte is never read as a value
@SuppressWarnings(Array("bonsai:duplicate-code"))
object SourceSelectionLegalise extends ProgramPass {

  override def phase: p.Pass.Phase = p.Pass.Phase.PostMono

  override def apply(program: p.Program, log: Log): p.Program = {
    val definitions = program.defs.map(definition => definition.name -> definition).toMap

    def storageType(select: p.Term.Select): p.Type = pathType(definitions, select.root.tpe, select.steps)

    def legalise(function: p.Function): p.Function = {
      val fresh = StmtBinders.freshNamer(function, "#source_view_")

      def sameStorage(storage: p.Type, view: p.Type): Boolean = {
        def erase(t: p.Type): p.Type = t match {
          case p.Type.Ptr(component, _)    => p.Type.Ptr(erase(component), p.Type.Space.Private)
          case p.Type.Arr(component, n, _) => p.Type.Arr(erase(component), n, p.Type.Space.Private)
          case other                       => other
        }
        erase(storage) == erase(view)
      }

      def conversion(value: p.Term, from: p.Type, to: p.Type): p.Expr = (from, to) match {
        case _ if from == p.Type.Bool1 || to == p.Type.Bool1       => p.Expr.Cast(value, to)
        case (p.Type.Ptr(_, _), _) if sameStorage(from, to)        => p.Expr.Cast(value, to)
        case (p.Type.Arr(_, _, _), _) if sameStorage(from, to)     => p.Expr.Alias(value)
        case _ if width(from).nonEmpty && width(from) == width(to) => p.Expr.BitCast(value, to)
        case _ => throw IllegalArgumentException(s"source selection cannot view ${from.repr} as ${to.repr}")
      }

      def lowerSelect(term: p.Term): (p.Term, List[p.Stmt]) = term match {
        // SourceStorageLegalise reserves a byte for callable members in physical aggregates, while calls retain the
        // logical FnRef solely to select their statically known callee. The byte is never read as a runtime value.
        case select: p.Term.Select if select.tpe.isFnRef => (select, Nil)
        case select: p.Term.Select =>
          val storage = storageType(select)
          if (storage == select.tpe) (select, Nil)
          else if (sameStorage(storage, select.tpe)) (select.copy(tpe = storage), Nil)
          else {
            val result = fresh(select.tpe)
            val view   = conversion(select.copy(tpe = storage), storage, select.tpe)
            (p.Term.Select(result, Nil, result.tpe), List(p.Stmt.Var(result, Some(view))))
          }
        case other => (other, Nil)
      }

      def lowerTerm(term: p.Term): (p.Term, List[p.Stmt]) = {
        val (lowered, prefix) = term.modifyCollect[p.Term, List[p.Stmt]](lowerSelect(_))
        (lowered, prefix.flatten)
      }

      def lowerExpr(expression: p.Expr): (p.Expr, List[p.Stmt]) = {
        val (lowered, prefix) = expression.modifyCollect[p.Term, List[p.Stmt]](lowerSelect(_))
        (lowered, prefix.flatten)
      }

      def storeExpr(expression: p.Expr, from: p.Type, to: p.Type): (p.Expr, List[p.Stmt]) =
        lowerExpr(expression) match {
          case (lowered, prefix) if from == to => (lowered, prefix)
          case (p.Expr.Alias(term), prefix)    => (conversion(term, from, to), prefix)
          case (lowered, prefix) =>
            val temporary = fresh(from)
            val value     = p.Term.Select(temporary, Nil, from)
            (conversion(value, from, to), prefix :+ p.Stmt.Var(temporary, Some(lowered)))
        }

      def lowerBlock(body: List[p.Stmt]): List[p.Stmt] = body.flatMap {
        case variable @ p.Stmt.Var(_, Some(expression), _) =>
          val (lowered, prefix) = lowerExpr(expression)
          prefix :+ variable.copy(expr = Some(lowered))
        case mutation @ p.Stmt.Mut(name, expression) if name.tpe.isFnRef =>
          val (lowered, prefix) = lowerExpr(expression)
          prefix :+ mutation.copy(expr = lowered)
        case mutation @ p.Stmt.Mut(name, expression) =>
          val storage           = storageType(name)
          val (lowered, prefix) = storeExpr(expression, name.tpe, storage)
          prefix :+ mutation.copy(name = name.copy(tpe = storage), expr = lowered)
        case update @ p.Stmt.Update(lhs, index, value) =>
          val storage = storageType(lhs)
          if (storage != lhs.tpe)
            throw IllegalArgumentException(s"source update target cannot view ${storage.repr} as ${lhs.tpe.repr}")
          val (loweredIndex, indexPrefix) = lowerTerm(index)
          val (loweredValue, valuePrefix) = lowerTerm(value)
          indexPrefix ::: valuePrefix :::
            update.copy(lhs = lhs.copy(tpe = storage), idx = loweredIndex, value = loweredValue) :: Nil
        case loop @ p.Stmt.While(condition, loopBody) =>
          val (lowered, prefix) = lowerTerm(condition)
          val inner             = lowerBlock(loopBody)
          if (prefix.isEmpty) List(loop.copy(cond = lowered, body = inner))
          else
            List(
              loop.copy(
                cond = p.Term.Bool1Const(true),
                body = prefix :+ p.Stmt.Cond(lowered, inner, List(p.Stmt.Break))
              )
            )
        case loop @ p.Stmt.ForRange(induction, lb, ub, step, loopBody) =>
          val (loweredLb, lbPrefix)     = lowerTerm(lb)
          val (loweredUb, ubPrefix)     = lowerTerm(ub)
          val (loweredStep, stepPrefix) = lowerTerm(step)
          if (lbPrefix.nonEmpty || ubPrefix.nonEmpty || stepPrefix.nonEmpty)
            throw IllegalArgumentException("source selection reinterpretation in a for-range bound is unsupported")
          List(loop.copy(lbIncl = loweredLb, ubExcl = loweredUb, step = loweredStep, body = lowerBlock(loopBody)))
        case branch @ p.Stmt.Cond(condition, trueBr, falseBr) =>
          val (lowered, prefix) = lowerTerm(condition)
          prefix :+ branch.copy(cond = lowered, trueBr = lowerBlock(trueBr), falseBr = lowerBlock(falseBr))
        case returned @ p.Stmt.Return(value) =>
          val (lowered, prefix) = lowerExpr(value)
          prefix :+ returned.copy(value = lowered)
        case nested @ (p.Stmt.Annotated(_, _, _) | p.Stmt.Try(_, _, _)) =>
          StmtBinders.lowerNested(lowerBlock(_))(nested)
        case raised @ p.Stmt.Raise(value, _, cleanup) =>
          val (lowered, prefix) = lowerTerm(value)
          prefix :+ raised.copy(value = lowered, cleanup = lowerBlock(cleanup))
        case other => List(other)
      }

      function.copy(body = lowerBlock(function.body))
    }

    program.copy(entry = program.entry.map(legalise(_)), functions = program.functions.map(legalise(_)))
  }
}
