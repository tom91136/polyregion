package polyregion.scalalang

import polyregion.ast.{PolyAST as p, *}
import polyregion.scalalang.Buffer

import scala.collection.mutable

object StdLibMirrors {

  class Numeric[T]

  class Range(val start: Int, val end: Int, val step: Int, val inclusive: Boolean, val isEmpty: Boolean) {
    private def hi: Long = if (inclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
    private def n: Long =
      if (isEmpty) 0L
      else if (step > 0) (hi - start.toLong) / step.toLong + 1L
      else (start.toLong - hi) / (-step.toLong) + 1L
    private def value(k: Long): Int = (start.toLong + k * step.toLong).toInt

    private def checkedLength: Int = {
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      n.toInt
    }

    @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new"))
    def by(step: Int): Range = {
      if (step == 0) intrinsics.raise[java.lang.IllegalArgumentException]("step cannot be 0.")
      val empty = (start > end && step > 0) || (start < end && step < 0) || (start == end && !inclusive)
      new Range(start, end, step, inclusive, empty)
    }

    def length: Int       = checkedLength
    def size: Int         = checkedLength
    def nonEmpty: Boolean = !isEmpty

    def contains(x: Int): Boolean =
      if (x == end && !inclusive) false
      else if (step > 0) {
        if (x < start || x > end) false else step == 1 || (x.toLong - start.toLong) % step.toLong == 0L
      } else {
        if (x < end || x > start) false else step == -1 || (start.toLong - x.toLong) % (-step.toLong) == 0L
      }

    def apply(idx: Int): Int = {
      val len = checkedLength
      if (idx < 0 || idx >= len) intrinsics.raise[java.lang.IndexOutOfBoundsException]("index out of bounds")
      value(idx.toLong)
    }

    def head: Int = {
      if (isEmpty) intrinsics.raise[java.util.NoSuchElementException]("head on empty Range")
      start
    }

    def last: Int = {
      if (isEmpty) intrinsics.raise[java.util.NoSuchElementException]("last on empty Range")
      value(n - 1L)
    }

    @SuppressWarnings(Array("bonsai:unspecialised-function", "scalafix:DisableSyntax.var"))
    def foreach[U](f: Int => U): Unit = {
      val count = n
      var k     = 0L
      while (k < count) {
        f(value(k))
        k += 1L
      }
    }

    @SuppressWarnings(Array("bonsai:unspecialised-function", "scalafix:DisableSyntax.var"))
    def foldLeft[B](z: B)(op: (B, Int) => B): B = {
      var acc   = z
      var k     = 0L
      val count = n
      while (k < count) {
        acc = op(acc, value(k))
        k += 1L
      }
      acc
    }

    def reduce[B >: Int](op: (B, B) => B): B = reduceLeft(op)

    @SuppressWarnings(Array("bonsai:unspecialised-function", "scalafix:DisableSyntax.var"))
    def reduceLeft[B >: Int](op: (B, Int) => B): B = {
      if (isEmpty) intrinsics.raise[java.lang.UnsupportedOperationException]("empty.reduceLeft")
      var acc: B = start
      var k      = 1L
      val count  = n
      while (k < count) {
        acc = op(acc, value(k))
        k += 1L
      }
      acc
    }

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def exists(p: Int => Boolean): Boolean = {
      var found = false
      var k     = 0L
      val count = n
      while (k < count && !found) {
        found = p(value(k))
        k += 1L
      }
      found
    }

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def forall(p: Int => Boolean): Boolean = {
      var all   = true
      var k     = 0L
      val count = n
      while (k < count && all) {
        all = p(value(k))
        k += 1L
      }
      all
    }

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def count(p: Int => Boolean): Int = {
      var found = 0
      var k     = 0L
      val count = n
      while (k < count) {
        if (p(value(k))) found += 1
        k += 1L
      }
      found
    }

    def sum[B >: Int](implicit num: scala.math.Numeric[B]): Int = {
      checkedLength
      if (isEmpty) 0
      else if (n == 1L) start
      else ((n * (start.toLong + (start.toLong + (n - 1L) * step.toLong))) / 2L).toInt
    }

    @SuppressWarnings(
      Array("bonsai:unspecialised-function", "scalafix:BannedSyntax.explicit-new", "scalafix:DisableSyntax.var")
    )
    def map[B](f: Int => B): IndexedSeq[B] = {
      val len   = checkedLength
      val out   = intrinsics.array[B](len)
      var k     = 0L
      val count = n
      while (k < count) {
        out.update(k.toInt, f(value(k)))
        k += 1L
      }
      new IndexedSeq[B](len, out)
    }

    @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new", "scalafix:DisableSyntax.var"))
    def filter(p: Int => Boolean): IndexedSeq[Int] = {
      val len   = checkedLength
      val out   = intrinsics.array[Int](len)
      var k     = 0L
      var m     = 0
      val count = n
      while (k < count) {
        val x = value(k)
        if (p(x)) { out.update(m, x); m += 1 }
        k += 1L
      }
      new IndexedSeq[Int](m, out)
    }
  }

  class IndexedSeq[A](val length_ : Int, val data: intrinsics.TypedBuffer[A]) {
    def length: Int       = length_
    def size: Int         = length_
    def isEmpty: Boolean  = length_ == 0
    def nonEmpty: Boolean = length_ != 0
    def apply(i: Int): A  = data.apply(i)
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def foreach[U](f: A => U): Unit = {
      var i = 0
      while (i < length_) { f(data.apply(i)); i += 1 }
    }
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def foldLeft[B](z: B)(op: (B, A) => B): B = {
      var acc = z
      var i   = 0
      while (i < length_) { acc = op(acc, data.apply(i)); i += 1 }
      acc
    }
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def exists(p: A => Boolean): Boolean = {
      var found = false
      var i     = 0
      while (i < length_ && !found) { found = p(data.apply(i)); i += 1 }
      found
    }
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def forall(p: A => Boolean): Boolean = {
      var all = true
      var i   = 0
      while (i < length_ && all) { all = p(data.apply(i)); i += 1 }
      all
    }
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def count(p: A => Boolean): Int = {
      var found = 0
      var i     = 0
      while (i < length_) { if (p(data.apply(i))) found += 1; i += 1 }
      found
    }
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def sum[B >: A](implicit num: scala.math.Numeric[B]): B = {
      var acc = intrinsics.zero[B]
      var i   = 0
      while (i < length_) { acc = intrinsics.add(acc, data.apply(i)); i += 1 }
      acc
    }
    @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new", "scalafix:DisableSyntax.var"))
    def map[B](f: A => B): IndexedSeq[B] = {
      val out = intrinsics.array[B](length_)
      var i   = 0
      while (i < length_) { out.update(i, f(data.apply(i))); i += 1 }
      new IndexedSeq[B](length_, out)
    }
    @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new", "scalafix:DisableSyntax.var"))
    def filter(p: A => Boolean): IndexedSeq[A] = {
      val out = intrinsics.array[A](length_)
      var i   = 0
      var m   = 0
      while (i < length_) {
        val x = data.apply(i)
        if (p(x)) { out.update(m, x); m += 1 }
        i += 1
      }
      new IndexedSeq[A](m, out)
    }
  }

  @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new"))
  class RichInt(val x: Int) {
    def until(end: Int): Range            = new Range(x, end, 1, inclusive = false, isEmpty = x >= end)
    def until(end: Int, step: Int): Range = until(end).by(step)
    def to(end: Int): Range               = new Range(x, end, 1, inclusive = true, isEmpty = x > end)
    def to(end: Int, step: Int): Range    = to(end).by(step)
    @SuppressWarnings(Array("bonsai:forwarded-static"))
    def min(that: Int): Int = java.lang.Math.min(x, that)
    @SuppressWarnings(Array("bonsai:forwarded-static"))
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
      Mirror.apply[scala.collection.immutable.Range, Range],
      Mirror.apply[scala.collection.immutable.IndexedSeq[?], IndexedSeq[?]],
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
