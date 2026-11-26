package polyregion.scalalang

import polyregion.ast.{PolyAST as p, *}
import polyregion.scalalang.intrinsics.TypedBuffer

import scala.Predef as _
import scala.annotation.targetName
import scala.quoted.{Expr, Quotes, Type}

object RangeMirror {

  class Range(val start: Int, val end: Int, val step: Int, val isInclusive: Boolean, val isEmpty: Boolean) {
    def by(step: Int): Range = {
      if (step == 0) intrinsics.raise[java.lang.IllegalArgumentException]("step cannot be 0.")
      new Range(
        start,
        end,
        step,
        isInclusive,
        (start > end && step > 0) || (start < end && step < 0) || (start == end && !isInclusive)
      )
    }

    def foreach[U](f: Int => U): Unit = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      var k = 0L
      while (k < n) {
        f((start.toLong + k * step.toLong).toInt)
        k += 1L
      }
    }

    def length: Int = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      n.toInt
    }

    def size: Int = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      n.toInt
    }

    def nonEmpty: Boolean = !isEmpty

    def contains(x: Int): Boolean =
      if (x == end && !isInclusive) false
      else if (step > 0) {
        if (x < start || x > end) false else step == 1 || (x.toLong - start.toLong) % step.toLong == 0L
      } else {
        if (x < end || x > start) false else step == -1 || (start.toLong - x.toLong) % (-step.toLong) == 0L
      }

    def apply(idx: Int): Int = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      if (idx < 0 || idx >= n) intrinsics.raise[java.lang.IndexOutOfBoundsException]("index out of bounds")
      (start.toLong + idx.toLong * step.toLong).toInt
    }

    def head: Int = {
      if (isEmpty) intrinsics.raise[java.util.NoSuchElementException]("head on empty Range")
      start
    }

    def last: Int = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (isEmpty) intrinsics.raise[java.util.NoSuchElementException]("last on empty Range")
      (start.toLong + (n - 1L) * step.toLong).toInt
    }

    def foldLeft[B](z: B)(op: (B, Int) => B): B = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      var acc = z
      var k   = 0L
      while (k < n) {
        acc = op(acc, (start.toLong + k * step.toLong).toInt)
        k += 1L
      }
      acc
    }

    def exists(p: Int => Boolean): Boolean = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      var found = false
      var k     = 0L
      while (k < n && !found) {
        found = p((start.toLong + k * step.toLong).toInt)
        k += 1L
      }
      found
    }

    def forall(p: Int => Boolean): Boolean = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      var all = true
      var k   = 0L
      while (k < n && all) {
        all = p((start.toLong + k * step.toLong).toInt)
        k += 1L
      }
      all
    }

    def count(p: Int => Boolean): Int = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      var found = 0
      var k     = 0L
      while (k < n) {
        if (p((start.toLong + k * step.toLong).toInt)) found += 1
        k += 1L
      }
      found
    }

    def reduce[B >: Int](op: (B, B) => B): B = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (isEmpty) intrinsics.raise[java.lang.UnsupportedOperationException]("empty.reduceLeft")
      var acc: B = start
      var k      = 1L
      while (k < n) {
        acc = op(acc, (start.toLong + k * step.toLong).toInt)
        k += 1L
      }
      acc
    }

    def reduceLeft[B >: Int](op: (B, Int) => B): B = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (isEmpty) intrinsics.raise[java.lang.UnsupportedOperationException]("empty.reduceLeft")
      var acc: B = start
      var k      = 1L
      while (k < n) {
        acc = op(acc, (start.toLong + k * step.toLong).toInt)
        k += 1L
      }
      acc
    }

    def map[B](f: Int => B): IndexedSeq[B] = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      val out = intrinsics.array[B](n.toInt)
      var k   = 0L
      while (k < n) {
        out.update(k.toInt, f((start.toLong + k * step.toLong).toInt))
        k += 1L
      }
      new IndexedSeq[B](n.toInt, out)
    }

    def filter(pred: Int => Boolean): IndexedSeq[Int] = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      val out = intrinsics.array[Int](n.toInt)
      var k   = 0L
      var m   = 0
      while (k < n) {
        val x = (start.toLong + k * step.toLong).toInt
        if (pred(x)) { out.update(m, x); m += 1 }
        k += 1L
      }
      new IndexedSeq[Int](m, out)
    }

    def sum[B >: Int](num: Numeric[B]): Int = {
      val hi: Long = if (isInclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      if (isEmpty) 0
      else if (n == 1L) start
      else ((n * (start.toLong + (start.toLong + (n - 1L) * step.toLong))) / 2L).toInt
    }
  }

  class Inclusive(val start: Int, val end: Int, val step: Int, val isEmpty: Boolean) {
    def by(step: Int): Range = {
      if (step == 0) intrinsics.raise[java.lang.IllegalArgumentException]("step cannot be 0.")
      new Range(start, end, step, isInclusive = true, (start > end && step > 0) || (start < end && step < 0))
    }

    def foreach[U](f: Int => U): Unit = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      var k = 0L
      while (k < n) {
        f((start.toLong + k * step.toLong).toInt)
        k += 1L
      }
    }

    def length: Int = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      n.toInt
    }

    def size: Int = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      n.toInt
    }

    def nonEmpty: Boolean = !isEmpty

    def contains(x: Int): Boolean =
      if (step > 0) {
        if (x < start || x > end) false else step == 1 || (x.toLong - start.toLong) % step.toLong == 0L
      } else {
        if (x < end || x > start) false else step == -1 || (start.toLong - x.toLong) % (-step.toLong) == 0L
      }

    def apply(idx: Int): Int = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      if (idx < 0 || idx >= n) intrinsics.raise[java.lang.IndexOutOfBoundsException]("index out of bounds")
      (start.toLong + idx.toLong * step.toLong).toInt
    }

    def head: Int = {
      if (isEmpty) intrinsics.raise[java.util.NoSuchElementException]("head on empty Range")
      start
    }

    def last: Int = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (isEmpty) intrinsics.raise[java.util.NoSuchElementException]("last on empty Range")
      (start.toLong + (n - 1L) * step.toLong).toInt
    }

    def foldLeft[B](z: B)(op: (B, Int) => B): B = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      var acc = z
      var k   = 0L
      while (k < n) {
        acc = op(acc, (start.toLong + k * step.toLong).toInt)
        k += 1L
      }
      acc
    }

    def exists(p: Int => Boolean): Boolean = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      var found = false
      var k     = 0L
      while (k < n && !found) {
        found = p((start.toLong + k * step.toLong).toInt)
        k += 1L
      }
      found
    }

    def forall(p: Int => Boolean): Boolean = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      var all = true
      var k   = 0L
      while (k < n && all) {
        all = p((start.toLong + k * step.toLong).toInt)
        k += 1L
      }
      all
    }

    def count(p: Int => Boolean): Int = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      var found = 0
      var k     = 0L
      while (k < n) {
        if (p((start.toLong + k * step.toLong).toInt)) found += 1
        k += 1L
      }
      found
    }

    def reduce[B >: Int](op: (B, B) => B): B = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (isEmpty) intrinsics.raise[java.lang.UnsupportedOperationException]("empty.reduceLeft")
      var acc: B = start
      var k      = 1L
      while (k < n) {
        acc = op(acc, (start.toLong + k * step.toLong).toInt)
        k += 1L
      }
      acc
    }

    def reduceLeft[B >: Int](op: (B, Int) => B): B = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (isEmpty) intrinsics.raise[java.lang.UnsupportedOperationException]("empty.reduceLeft")
      var acc: B = start
      var k      = 1L
      while (k < n) {
        acc = op(acc, (start.toLong + k * step.toLong).toInt)
        k += 1L
      }
      acc
    }

    def map[B](f: Int => B): IndexedSeq[B] = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      val out = intrinsics.array[B](n.toInt)
      var k   = 0L
      while (k < n) {
        out.update(k.toInt, f((start.toLong + k * step.toLong).toInt))
        k += 1L
      }
      new IndexedSeq[B](n.toInt, out)
    }

    def filter(pred: Int => Boolean): IndexedSeq[Int] = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      val out = intrinsics.array[Int](n.toInt)
      var k   = 0L
      var m   = 0
      while (k < n) {
        val x = (start.toLong + k * step.toLong).toInt
        if (pred(x)) { out.update(m, x); m += 1 }
        k += 1L
      }
      new IndexedSeq[Int](m, out)
    }

    def sum[B >: Int](num: Numeric[B]): Int = {
      val hi: Long = end.toLong
      val n: Long =
        if (isEmpty) 0L
        else if (step > 0) (hi - start.toLong) / step.toLong + 1L
        else (start.toLong - hi) / (-step.toLong) + 1L
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      if (isEmpty) 0
      else if (n == 1L) start
      else ((n * (start.toLong + (start.toLong + (n - 1L) * step.toLong))) / 2L).toInt
    }
  }

  class IndexedSeq[A](val length_ : Int, val data: intrinsics.TypedBuffer[A]) {
    def length: Int       = length_
    def size: Int         = length_
    def isEmpty: Boolean  = length_ == 0
    def nonEmpty: Boolean = length_ != 0

    def apply(i: Int): A = {
      if (i < 0 || i >= length_) intrinsics.raise[java.lang.IndexOutOfBoundsException]("index out of bounds")
      data(i)
    }

    def foreach[U](f: A => U): Unit = {
      var i = 0
      while (i < length_) {
        f(data(i))
        i += 1
      }
    }

    def foldLeft[B](z: B)(op: (B, A) => B): B = {
      var acc = z
      var i   = 0
      while (i < length_) {
        acc = op(acc, data(i))
        i += 1
      }
      acc
    }

    def exists(p: A => Boolean): Boolean = {
      var found = false
      var i     = 0
      while (i < length_ && !found) {
        found = p(data(i))
        i += 1
      }
      found
    }

    def forall(p: A => Boolean): Boolean = {
      var all = true
      var i   = 0
      while (i < length_ && all) {
        all = p(data(i))
        i += 1
      }
      all
    }

    def count(p: A => Boolean): Int = {
      var found = 0
      var i     = 0
      while (i < length_) {
        if (p(data(i))) found += 1
        i += 1
      }
      found
    }

    def sum[B >: A](num: Numeric[B]): B = {
      var acc: B = intrinsics.zero[B]
      var i      = 0
      while (i < length_) {
        acc = intrinsics.add[B](acc, data(i))
        i += 1
      }
      acc
    }

    def map[B](f: A => B): IndexedSeq[B] = {
      val out = intrinsics.array[B](length_)
      var i   = 0
      while (i < length_) {
        out.update(i, f(data(i)))
        i += 1
      }
      new IndexedSeq[B](length_, out)
    }

    def filter(pred: A => Boolean): IndexedSeq[A] = {
      val out = intrinsics.array[A](length_)
      var i   = 0
      var m   = 0
      while (i < length_) {
        val x = data(i)
        if (pred(x)) { out.update(m, x); m += 1 }
        i += 1
      }
      new IndexedSeq[A](m, out)
    }
  }

  class Numeric[T]

  class RichInt(val x: Int) {
    def min(that: Int)         = java.lang.Math.min(x, that)
    def max(that: Int)         = java.lang.Math.max(x, that)
    def until(end: Int): Range = new Range(x, end, 1, isInclusive = false, x >= end)
    def until(end: Int, step: Int): Range = {
      if (step == 0) intrinsics.raise[java.lang.IllegalArgumentException]("step cannot be 0.")
      new Range(x, end, step, isInclusive = false, (x > end && step > 0) || (x < end && step < 0) || x == end)
    }
    def to(end: Int): Inclusive = Inclusive(x, end, 1, x > end)
    def to(end: Int, step: Int): Inclusive = {
      if (step == 0) intrinsics.raise[java.lang.IllegalArgumentException]("step cannot be 0.")
      Inclusive(x, end, step, (x > end && step > 0) || (x < end && step < 0))
    }
  }

  class ArrayOps[A](val xs: scala.Array[A]) {
    def size: Int = xs.length
  }

  class Predef {
    def intWrapper(x: Int): RichInt                      = RichInt(x)
    def intArrayOps(xs: scala.Array[Int]): ArrayOps[Int] = new ArrayOps[Int](xs)
  }

//   object Array {
//     def ofDim[T](n1: Int)(implicit ev: ClassTag[T]): Array[T] = new Array[T](n1, intrinsics.array[T](n1))
//   }
//   class Array[T](val length: Int, val data: intrinsics.Arr[T]) extends SizedArr[T] {
// //    def length: Int                = data.length
//     def apply(i: Int): T           = data.apply(i)
//     def update(i: Int, x: T): Unit = data.update(i, x)
//   }

  object MutableSeq {
    def onDim[T](N: Int): MutableSeq[T] = new MutableSeq[T](N, intrinsics.array[T](N))
  }
  class MutableSeq[A](val length_ : Int, val data: intrinsics.TypedBuffer[A]) {
    def size: Int                  = length_
    def length: Int                = length_
    def apply(i: Int): A           = data.apply(i)
    def update(i: Int, x: A): Unit = data.update(i, x)
  }

  // trait Function0[+R] { def apply(): R }

  // trait Function1[-T1, +R] {
  //   def apply(v1: T1): R
  //   def compose[A](g: A => T1): A => R = { x => apply(g(x)) }
  //   def andThen[A](g: R => A): T1 => A = { x => g(apply(x)) }
  // }

  final def Mirrors: List[p.Mirror] = Mirror.derivePackedMirrors(
    (
      Mirror.apply[scala.collection.ArrayOps[?], ArrayOps[?]],
      Mirror.apply[polyregion.scalalang.Buffer[?], MutableSeq[?]],
      Mirror.apply[scala.collection.mutable.ListBuffer[?], MutableSeq[?]],
      Mirror.apply[scala.collection.mutable.ArrayBuffer[?], MutableSeq[?]],
      Mirror.apply[scala.collection.immutable.IndexedSeq[?], IndexedSeq[?]],
      Mirror.apply[scala.math.Numeric[?], Numeric[?]],
      Mirror.apply[scala.collection.immutable.Range, Range],
      Mirror.apply[scala.collection.immutable.Range.Inclusive, Inclusive],
      Mirror.apply[scala.runtime.RichInt, RichInt],
      Mirror.apply[scala.Predef.type, Predef]
    )
  )

  final def Tables: MirrorTables = MirrorTables(Functions, StructDefs)

  final def Functions: Map[p.Signature, (p.Function, Set[p.StructDef])] =
    Mirrors
      .flatMap(m => m.functions.map(f => f -> Set(m.structDef.copy(name = m.source))))
      .map { case (f, clsDeps) => f.signature -> (f, clsDeps) }
      .toMap

  final def StructDefs: Map[p.Sym, p.StructDef] =
    Mirrors
      .map(x => x.source -> x.structDef.copy(name = x.source))
      .toMap
}
