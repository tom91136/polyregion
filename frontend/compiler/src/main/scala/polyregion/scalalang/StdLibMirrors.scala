package polyregion.scalalang

import polyregion.ast.{PolyAST as p, *}
import polyregion.scalalang.Buffer

import scala.Predef as _
import scala.collection.mutable

object StdLibMirrors {

  class Numeric[T]

  class RichInt(val x: Int) {
    def min(that: Int): Int = java.lang.Math.min(x, that)
    def max(that: Int): Int = java.lang.Math.max(x, that)
  }

  @SuppressWarnings(Array("scalafix:MutableExposure.exposed-mutable"))
  class ArrayOps[A](val xs: scala.Array[A]) {
    def size: Int = xs.length
  }

  class Predef {
    def intWrapper(x: Int): RichInt = RichInt(x)
    @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new"))
    def intArrayOps(xs: scala.Array[Int]): ArrayOps[Int] = new ArrayOps[Int](xs)
  }

  object MutableSeq {
    def onDim[T](N: Int): MutableSeq[T] = MutableSeq[T](N, intrinsics.array[T](N))
  }
  class MutableSeq[A](val length_ : Int, val data: intrinsics.TypedBuffer[A]) {
    def size: Int                  = length_
    def length: Int                = length_
    def apply(i: Int): A           = data.apply(i)
    def update(i: Int, x: A): Unit = data.update(i, x)
  }

  final def Mirrors: List[p.Mirror] = PackedMirrors.derive(
    (
      Mirror.apply[scala.collection.ArrayOps[?], ArrayOps[?]],
      Mirror.apply[Buffer[?], MutableSeq[?]],
      Mirror.apply[mutable.ListBuffer[?], MutableSeq[?]],
      Mirror.apply[mutable.ArrayBuffer[?], MutableSeq[?]],
      Mirror.apply[scala.math.Numeric[?], Numeric[?]],
      Mirror.apply[scala.runtime.RichInt, RichInt],
      Mirror.apply[scala.Predef.type, Predef]
    )
  )

  final def Tables: MirrorTables = MirrorTables(Functions, StructDefs)

  final def Functions: Map[p.Signature, (p.Function, Set[p.StructDef])] =
    Mirrors
      .flatMap(m => m.functions.map(f => f.signature -> (f, Set(m.structDef.copy(name = m.source)))))
      .toMap

  final def StructDefs: Map[p.Sym, p.StructDef] =
    Mirrors
      .map(x => x.source -> x.structDef.copy(name = x.source))
      .toMap
}
