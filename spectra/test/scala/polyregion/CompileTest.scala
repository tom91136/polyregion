package polyregion

import scala.quoted.*

object CompileTest {
  inline def erase[T](inline value: T): Unit = ${ eraseImpl('value) }

  private def eraseImpl[T: Type](value: Expr[T])(using Quotes): Expr[Unit] = '{ () }
}
