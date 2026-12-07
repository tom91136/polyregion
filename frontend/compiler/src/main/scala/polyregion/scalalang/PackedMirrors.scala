package polyregion.scalalang

import polyregion.ast.PolyAST as p

import scala.annotation.compileTimeOnly
import scala.quoted.*

@compileTimeOnly("This class only exists at compile-time for internal use")
object PackedMirrors {

  inline def derive[T <: Tuple](xs: T): List[p.Mirror] = {
    type Witnesses[Xs <: Tuple, Ys <: Tuple] <: Tuple = Xs match {
      case (MirrorWitness[x, y] *: ts) => Witnesses[ts, (x, y) *: Ys]
      case EmptyTuple                  => Ys
    }

    deriveTypes[Witnesses[T, EmptyTuple]]
  }

  private inline def deriveTypes[T <: Tuple]: List[p.Mirror] = ${ deriveTypesImpl[T] }

  private def deriveTypesImpl[T <: Tuple](using Quotes)(using Type[T]): Expr[List[p.Mirror]] =
    Mirror.derivePackedTypeMirrors[T](Compiler.MirrorBridge)
}
