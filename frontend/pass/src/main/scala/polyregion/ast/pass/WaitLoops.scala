package polyregion.ast.pass

import scala.annotation.tailrec
import scala.collection.mutable

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*

// structural detector for work-items that wait on each other without a barrier. values read through volatile loads
// and atomics are tainted, transitively through assignments, memory stores and the conditions they control. a loop
// waits when its condition or one of its exits (a conditional break or return) depends on a tainted value
// exempt, since sequential lanes always make progress through them:
//   counters      atomic add or sub of a non-zero literal
//   retry loops   a compare-and-swap whose expected value is re-read from memory on every iteration
// examples:
//   while (volatile_load(flag) == 0) {}         ->  wait
//   while (cas(lock, 0, 1) != 0) {}             ->  wait
//   loop { old = *p; if cas(p, old, f(old)) == old { break } }  ->  no wait
//   i = atomic_add(next, 1); while i < n { ... }                ->  no wait
private object WaitLoops {

  private def counter(op: p.AtomicOp, value: p.Term): Boolean = op match {
    case p.AtomicOp.Add | p.AtomicOp.Sub => IntLiteral.isZero(value).contains(false)
    case _                               => false
  }

  private def definitions(root: p.Named, body: List[p.Stmt]): List[p.Expr] =
    body.flatMap(_.collectWhere[p.Stmt] {
      case p.Stmt.Var(n, Some(e), _) if n == root => e
      case p.Stmt.Mut(lhs, e) if lhs.root == root => e
    })

  private def freshIn(root: p.Named, body: List[p.Stmt], seen: Set[p.Named]): Boolean = {
    val defs = definitions(root, body)
    defs.nonEmpty && defs.forall(readsMemory(_, body, seen + root))
  }

  private def readsMemory(e: p.Expr, body: List[p.Stmt], seen: Set[p.Named]): Boolean = e match {
    case p.Expr.Index(_, _, _) => true
    case p.Expr.SpecOp(
          p.Spec.GpuVolatileLoad(_, _) | p.Spec.GpuAtomicRMW(_, _, _, _, _, _) | p.Spec.GpuAtomicCAS(_, _, _, _, _, _)
        ) =>
      true
    case _ =>
      e.collectWhere[p.Term] { case p.Term.Select(root, steps, _) => (root, steps) }
        .exists((root, steps) => steps.contains(p.PathStep.Deref) || (!seen(root) && freshIn(root, body, seen)))
  }

  private def retry(expected: p.Term, loop: Option[List[p.Stmt]]): Boolean = (expected, loop) match {
    case (p.Term.Select(root, _, _), Some(body)) => freshIn(root, body, Set.empty)
    case _                                       => false
  }

  private def source(e: p.Expr, loop: Option[List[p.Stmt]]): Boolean = e match {
    case p.Expr.SpecOp(p.Spec.GpuVolatileLoad(_, _))                => true
    case p.Expr.SpecOp(p.Spec.GpuAtomicRMW(op = op, value = value)) => !counter(op, value)
    case p.Expr.SpecOp(p.Spec.GpuAtomicCAS(expected = expected))    => !retry(expected, loop)
    case _                                                          => false
  }

  private def returns(body: List[p.Stmt]): Boolean = body.exists(ReturnUnwind.containsReturn(_))

  private def leaves(body: List[p.Stmt]): Boolean = body.exists {
    case p.Stmt.Break | p.Stmt.Return(_) => true
    case p.Stmt.Cond(_, t, f)            => leaves(t) || leaves(f)
    case p.Stmt.While(_, b)              => returns(b)
    case p.Stmt.ForRange(body = b)       => returns(b)
    case p.Stmt.Annotated(inner, _, _)   => leaves(List(inner))
    case _                               => false
  }

  @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
  def find(entry: p.Function): Option[Option[p.SourcePosition]] = {
    val tainted = mutable.Set.empty[p.Named]
    var changed = false

    def taint(n: p.Named): Unit = if (tainted.add(n)) changed = true

    val tainting: PartialFunction[p.Term, Unit] = { case p.Term.Select(root, _, _) if tainted(root) => () }
    def reads(t: p.Term): Boolean               = t.collectFirst_[p.Term](tainting).isDefined
    def readsExpr(e: p.Expr): Boolean           = e.collectFirst_[p.Term](tainting).isDefined

    def walk(stmts: List[p.Stmt], ctrl: Boolean, loop: Option[List[p.Stmt]]): Unit = stmts.foreach {
      case p.Stmt.Var(n, Some(e), _) => if (ctrl || source(e, loop) || readsExpr(e)) taint(n)
      case p.Stmt.Mut(lhs, e)        => if (ctrl || source(e, loop) || readsExpr(e)) taint(lhs.root)
      case p.Stmt.Update(lhs, idx, value) =>
        if (ctrl || reads(value)) taint(lhs.root)
      case p.Stmt.Cond(c, t, f) =>
        val next = ctrl || reads(c)
        walk(t, next, loop)
        walk(f, next, loop)
      case p.Stmt.While(c, b) => walk(b, ctrl || reads(c), Some(b))
      case p.Stmt.ForRange(i, lb, ub, st, b) =>
        val next = ctrl || reads(lb) || reads(ub) || reads(st)
        if (next) taint(i)
        walk(b, next, Some(b))
      case p.Stmt.Annotated(inner, _, _) => walk(List(inner), ctrl, loop)
      case _                             => ()
    }

    while ({
      changed = false
      walk(entry.body, ctrl = false, loop = None)
      changed
    }) ()

    def exits(body: List[p.Stmt]): Boolean = body.exists {
      case p.Stmt.Cond(c, t, f)          => (reads(c) && (leaves(t) || leaves(f))) || exits(t) || exits(f)
      case p.Stmt.Annotated(inner, _, _) => exits(List(inner))
      case _                             => false
    }

    def search(stmts: List[p.Stmt], pos: Option[p.SourcePosition]): Option[Option[p.SourcePosition]] =
      stmts.view.flatMap(visit(_, pos)).headOption

    @tailrec
    def visit(s: p.Stmt, pos: Option[p.SourcePosition]): Option[Option[p.SourcePosition]] = s match {
      case p.Stmt.Annotated(inner, at, _) => visit(inner, at.orElse(pos))
      case p.Stmt.While(c, b)             => if (reads(c) || exits(b)) Some(pos) else search(b, pos)
      case p.Stmt.ForRange(body = b)      => if (exits(b)) Some(pos) else search(b, pos)
      case p.Stmt.Cond(_, t, f)           => search(t, pos).orElse(search(f, pos))
      case _                              => None
    }

    search(entry.body, None)
  }
}
