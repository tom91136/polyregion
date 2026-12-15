package polyregion.bytecode

import cats.Monoid
import cats.syntax.all.*
import cats.data.WriterT
import polyregion.ast.Result

// statements and facts accumulated while lowering, shared by the bytecode and Java tree front ends
object Lowering {

  type Of[W, A] = WriterT[Result, W, A]

  def pure[W: Monoid, A](a: A): Of[W, A] = WriterT[Result, W, A](Right((Monoid[W].empty, a)))

  def lift[W: Monoid, A](r: Result[A]): Of[W, A] = WriterT(r.map(a => (Monoid[W].empty, a)))

  def record[W: Monoid](w: W): Of[W, Unit] = WriterT[Result, W, Unit](Right((w, ())))

  def lowerEach[W: Monoid, A](xs: List[A])(f: A => Of[W, Unit]): Of[W, Unit] =
    WriterT(
      xs.foldLeft[Result[(W, Unit)]](Right((Monoid[W].empty, ()))) {
        case (Left(e), _)         => Left(e)
        case (Right((all, _)), x) => f(x).run.map { case (w, _) => (all |+| w, ()) }
      }
    )

  def lowerAll[W: Monoid, A, B](xs: List[A])(f: A => Of[W, B]): Of[W, List[B]] =
    WriterT(
      xs.foldLeft[Result[(W, List[B])]](Right((Monoid[W].empty, Nil))) {
        case (Left(e), _)           => Left(e)
        case (Right((all, out)), x) => f(x).run.map { case (w, b) => (all |+| w, b :: out) }
      }.map { case (all, out) => (all, out.reverse) }
    )
}
