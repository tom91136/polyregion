package polyregion.ast.pass

import scala.annotation.tailrec

object Closure {

  def order[A](roots: Iterable[A])(next: A => Iterable[A]): List[A] = {
    @tailrec
    def loop(frontier: List[A], seen: Set[A], out: List[A]): List[A] = frontier match {
      case Nil                        => out.reverse
      case head :: tail if seen(head) => loop(tail, seen, out)
      case head :: tail               => loop(next(head).toList ::: tail, seen + head, head :: out)
    }
    loop(roots.toList, Set.empty, Nil)
  }

  def reachable[A](roots: Iterable[A])(next: A => Iterable[A]): Set[A] = order(roots)(next).toSet

  def reversePostOrder[A](roots: Iterable[A])(next: A => Iterable[A]): List[A] = {
    def visit(node: A, state: (Set[A], List[A])): (Set[A], List[A]) = {
      val (seen, out) = state
      if (seen(node)) state
      else
        next(node).foldLeft((seen + node, out)) { case (advanced, child) => visit(child, advanced) } match {
          case (reached, successors) => (reached, node :: successors)
        }
    }
    roots.foldLeft((Set.empty[A], List.empty[A])) { case (state, root) => visit(root, state) }._2
  }
}
