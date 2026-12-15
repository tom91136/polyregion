package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*

private object GroupVocabulary {
  val U32: p.Type = p.Type.IntU32

  val Lanes: p.Named   = p.Named("#gf_lanes", U32)
  val GroupId: p.Named = p.Named("#gf_group", U32)
  val Base: p.Named    = p.Named("#gf_base", U32)
  val Groups: p.Named  = p.Named("#gf_groups", U32)
  val Global: p.Named  = p.Named("#gf_global", U32)
  val Lid: p.Named     = p.Named("#gf_lid", U32)

  def u32(v: Int): p.Term = p.Term.IntU32Const(v)

  def escapes(s: p.Stmt): Boolean = s match {
    case p.Stmt.Break | p.Stmt.Cont    => true
    case p.Stmt.Cond(_, t, f)          => t.exists(escapes(_)) || f.exists(escapes(_))
    case p.Stmt.Annotated(inner, _, _) => escapes(inner)
    case _                             => false
  }

  def uniformExpr(stable: p.Term => Boolean)(e: p.Expr): Boolean = e match {
    case p.Expr.Alias(t)       => stable(t)
    case p.Expr.IntrOp(op)     => op.terms.forall(stable)
    case p.Expr.MathOp(op)     => op.terms.forall(stable)
    case p.Expr.Cast(t, _)     => stable(t)
    case p.Expr.BitCast(t, _)  => stable(t)
    case p.Expr.SizeOf(_)      => true
    case p.Expr.OffsetOf(_, _) => true
    case p.Expr.SpecOp(
          op @ (_: p.Spec.GpuGroupIdx | _: p.Spec.GpuGroupSize | _: p.Spec.GpuLocalSize | _: p.Spec.GpuGlobalSize)
        ) =>
      op.terms.forall(stable)
    case _ => false
  }

  def params(entry: p.Function): List[p.Named] =
    entry.decl.flatParams.map(_.named)

  def renameRoots[A](a: A, env: Map[String, p.Named])(using
      Traversal[A, p.Term],
      Traversal[A, p.Expr]
  ): A = {
    def rooted(region: p.Region): p.Region = region match {
      case p.Region.Rooted(root) => env.get(root.symbol).fold(region)(p.Region.Rooted(_))
      case other                 => other
    }
    if (env.isEmpty) a
    else
      a.modifyAll[p.Term] {
        case s @ p.Term.Select(root, steps, tpe)      => env.get(root.symbol).fold(s)(p.Term.Select(_, steps, tpe))
        case p.Term.NullPtrConst(comp, space, region) => p.Term.NullPtrConst(comp, space, rooted(region))
        case other                                    => other
      }.modifyAll[p.Expr] {
        case p.Expr.RefTo(lhs, idx, comp, space, region) => p.Expr.RefTo(lhs, idx, comp, space, rooted(region))
        case p.Expr.Alloc(comp, size, space, region)     => p.Expr.Alloc(comp, size, space, rooted(region))
        case other                                       => other
      }
  }

  // whether a reference to `root` through `steps` names the variable's own storage rather than memory behind it
  def ownStorage(root: p.Named, steps: List[p.PathStep]): Boolean = root.tpe match {
    case p.Type.Ptr(_, _) => steps.isEmpty
    case _                => !steps.contains(p.PathStep.Deref)
  }

  def addressOfOwn(refTo: p.Expr.RefTo): Option[String] = refTo match {
    case p.Expr.RefTo(p.Term.Select(root, steps, _), idx, comp, _, _) =>
      (root.tpe, comp) match {
        case (p.Type.Ptr(pointee, _), p.Type.Ptr(other, _)) =>
          Option.when(steps.isEmpty && idx.isEmpty && pointee == other)(root.symbol)
        case (p.Type.Ptr(_, _), _) => None
        case _                     => Some(root.symbol)
      }
    case _ => None
  }

  case class Prepared(entry: p.Function, prologue: List[p.Stmt], body: List[p.Stmt], fresh: (String, p.Type) => p.Named)
}
