package polyregion.scalalang

import polyregion.ast.{PolyAST as p, *}
import polyregion.scalalang.Buffer

import scala.collection.mutable

object StdLibMirrors {

  class Numeric[T]

  class Ordering[T]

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

    def max[A1 >: Int](implicit ord: scala.math.Ordering[A1]): Int = {
      if (isEmpty) intrinsics.raise[java.lang.UnsupportedOperationException]("max of an empty collection")
      if (step > 0) last else start
    }

    def min[A1 >: Int](implicit ord: scala.math.Ordering[A1]): Int = {
      if (isEmpty) intrinsics.raise[java.lang.UnsupportedOperationException]("min of an empty collection")
      if (step > 0) start else last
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

  @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new", "scalafix:DisableSyntax.var"))
  class IndexedSeq[A](val length_ : Int, val data: intrinsics.TypedBuffer[A]) {
    def length: Int       = length_
    def size: Int         = length_
    def isEmpty: Boolean  = length_ == 0
    def nonEmpty: Boolean = length_ != 0
    def indices: Range    = new Range(0, length_, 1, false, length_ == 0)

    def apply(i: Int): A = {
      if (i < 0 || i >= length_) intrinsics.raise[java.lang.IndexOutOfBoundsException]("index out of range")
      data.apply(i)
    }

    def head: A = {
      if (length_ == 0) intrinsics.raise[java.util.NoSuchElementException]("head of empty sequence")
      data.apply(0)
    }
    def last: A = {
      if (length_ == 0) intrinsics.raise[java.util.NoSuchElementException]("last of empty sequence")
      data.apply(length_ - 1)
    }
    def tail: IndexedSeq[A] = {
      if (length_ == 0) intrinsics.raise[java.lang.UnsupportedOperationException]("tail of empty sequence")
      val out = intrinsics.array[A](length_ - 1)
      var i   = 1
      while (i < length_) { out.update(i - 1, data.apply(i)); i += 1 }
      new IndexedSeq[A](length_ - 1, out)
    }
    def foreach[U](f: A => U): Unit = {
      var i = 0
      while (i < length_) { f(data.apply(i)); i += 1 }
    }
    def foldLeft[B](z: B)(op: (B, A) => B): B = {
      var acc = z
      var i   = 0
      while (i < length_) { acc = op(acc, data.apply(i)); i += 1 }
      acc
    }
    def foldRight[B](z: B)(op: (A, B) => B): B = {
      var acc = z
      var i   = length_ - 1
      while (i >= 0) { acc = op(data.apply(i), acc); i -= 1 }
      acc
    }
    def reduce[B >: A](op: (B, B) => B): B = reduceLeft(op)
    def reduceLeft[B >: A](op: (B, A) => B): B = {
      if (length_ == 0) intrinsics.raise[java.lang.UnsupportedOperationException]("reduce of an empty collection")
      var acc: B = data.apply(0)
      var i      = 1
      while (i < length_) { acc = op(acc, data.apply(i)); i += 1 }
      acc
    }
    def exists(p: A => Boolean): Boolean = {
      var found = false
      var i     = 0
      while (i < length_ && !found) { found = p(data.apply(i)); i += 1 }
      found
    }
    def forall(p: A => Boolean): Boolean = {
      var all = true
      var i   = 0
      while (i < length_ && all) { all = p(data.apply(i)); i += 1 }
      all
    }
    def count(p: A => Boolean): Int = {
      var found = 0
      var i     = 0
      while (i < length_) { if (p(data.apply(i))) found += 1; i += 1 }
      found
    }
    def contains[A1 >: A](elem: A1): Boolean = {
      var found = false
      var i     = 0
      while (i < length_ && !found) { found = data.apply(i) == elem; i += 1 }
      found
    }
    def indexOf[B >: A](elem: B): Int = {
      var at = -1
      var i  = 0
      while (i < length_ && at < 0) { if (data.apply(i) == elem) at = i; i += 1 }
      at
    }
    def sum[B >: A](implicit num: scala.math.Numeric[B]): B = {
      var acc = intrinsics.zero[B]
      var i   = 0
      while (i < length_) { acc = intrinsics.add(acc, data.apply(i)); i += 1 }
      acc
    }
    def product[B >: A](implicit num: scala.math.Numeric[B]): B = {
      var acc = intrinsics.one[B]
      var i   = 0
      while (i < length_) { acc = intrinsics.mul(acc, data.apply(i)); i += 1 }
      acc
    }
    def max[B >: A](implicit ord: scala.math.Ordering[B]): A = {
      if (length_ == 0) intrinsics.raise[java.lang.UnsupportedOperationException]("max of an empty collection")
      var acc = data.apply(0)
      var i   = 1
      while (i < length_) { acc = intrinsics.max(acc, data.apply(i)); i += 1 }
      acc
    }
    def min[B >: A](implicit ord: scala.math.Ordering[B]): A = {
      if (length_ == 0) intrinsics.raise[java.lang.UnsupportedOperationException]("min of an empty collection")
      var acc = data.apply(0)
      var i   = 1
      while (i < length_) { acc = intrinsics.min(acc, data.apply(i)); i += 1 }
      acc
    }
    def minBy[B](f: A => B)(implicit ord: scala.math.Ordering[B]): A = {
      if (length_ == 0) intrinsics.raise[java.lang.UnsupportedOperationException]("minBy of an empty collection")
      var best = data.apply(0)
      var key  = f(best)
      var i    = 1
      while (i < length_) {
        val x = data.apply(i)
        val k = f(x)
        if (intrinsics.lt(k, key)) { best = x; key = k }
        i += 1
      }
      best
    }
    def maxBy[B](f: A => B)(implicit ord: scala.math.Ordering[B]): A = {
      if (length_ == 0) intrinsics.raise[java.lang.UnsupportedOperationException]("maxBy of an empty collection")
      var best = data.apply(0)
      var key  = f(best)
      var i    = 1
      while (i < length_) {
        val x = data.apply(i)
        val k = f(x)
        if (intrinsics.lt(key, k)) { best = x; key = k }
        i += 1
      }
      best
    }
    def map[B](f: A => B): IndexedSeq[B] = {
      val out = intrinsics.array[B](length_)
      var i   = 0
      while (i < length_) { out.update(i, f(data.apply(i))); i += 1 }
      new IndexedSeq[B](length_, out)
    }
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
    def zipWithIndex: IndexedSeq[(A, Int)] = {
      val out = intrinsics.array[(A, Int)](length_)
      var i   = 0
      while (i < length_) { out.update(i, new Tuple2[A, Int](data.apply(i), i)); i += 1 }
      new IndexedSeq[(A, Int)](length_, out)
    }
  }

  class ListSeq[A](override val length_ : Int, override val data: intrinsics.TypedBuffer[A])
      extends IndexedSeq[A](length_, data) {
    override def last: A = {
      if (length_ == 0) intrinsics.raise[java.util.NoSuchElementException]("last of an empty list")
      data.apply(length_ - 1)
    }
  }

  class MutableSeq[A](override val length_ : Int, override val data: intrinsics.TypedBuffer[A])
      extends IndexedSeq[A](length_, data) {
    def update(i: Int, x: A): Unit = data.update(i, x)
  }

  class DeviceBuffer[A](val length_ : Int, val data: intrinsics.TypedBuffer[A]) {
    def size: Int                  = length_
    def length: Int                = length_
    def apply(i: Int): A           = data.apply(i)
    def update(i: Int, x: A): Unit = data.update(i, x)
  }

  // `Some` and `None` share this struct, `defined` tells them apart and `value` is unset in `None`
  @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new"))
  class Option[A](val defined: Boolean, val value: A) {
    def isEmpty: Boolean   = !defined
    def isDefined: Boolean = defined
    def nonEmpty: Boolean  = defined
    def get: A = {
      if (!defined) intrinsics.raise[java.util.NoSuchElementException]("None.get")
      value
    }
    def getOrElse[B >: A](default: => B): B  = if (defined) value else default
    def fold[B](ifEmpty: => B)(f: A => B): B = if (defined) f(value) else ifEmpty
    def orElse[B >: A](alternative: => Option[B]): Option[B] =
      if (defined) new Option[B](true, value) else alternative
    def map[B](f: A => B): Option[B] =
      if (defined) new Option[B](true, f(value)) else new Option[B](false, intrinsics.unset[B])
    def flatMap[B](f: A => Option[B]): Option[B] =
      if (defined) f(value) else new Option[B](false, intrinsics.unset[B])
    def filter(p: A => Boolean): Option[A]    = new Option[A](defined && p(value), value)
    def filterNot(p: A => Boolean): Option[A] = new Option[A](defined && !p(value), value)
    def exists(p: A => Boolean): Boolean      = defined && p(value)
    def forall(p: A => Boolean): Boolean      = !defined || p(value)
    def foreach[U](f: A => U): Unit           = if (defined) f(value)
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
    def max(that: Int): Int  = java.lang.Math.max(x, that)
    def compare(y: Int): Int = if (x < y) -1 else if (x == y) 0 else 1
  }

  class RichChar(val self: Char) {
    private def ascii: Char = {
      if (self > 127) intrinsics.raise[java.lang.UnsupportedOperationException]("only ASCII characters are classified")
      self
    }
    def isDigit: Boolean  = { val c = ascii; c >= '0' && c <= '9' }
    def isLetter: Boolean = { val c = ascii; (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') }
    def toUpper: Char     = { val c = ascii; if (c >= 'a' && c <= 'z') (c - 32).toChar else c }
    def toLower: Char     = { val c = ascii; if (c >= 'A' && c <= 'Z') (c + 32).toChar else c }
  }

  @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new", "scalafix:DisableSyntax.var"))
  class String(val length_ : Int, val data: intrinsics.TypedBuffer[Char]) {
    def length: Int              = length_
    def isEmpty: Boolean         = length_ == 0
    def charAt(index: Int): Char = data.apply(index)

    def concat(str: String): String = {
      val out = intrinsics.array[Char](length_ + str.length_)
      var i   = 0
      while (i < length_) { out.update(i, data.apply(i)); i += 1 }
      var j = 0
      while (j < str.length_) { out.update(length_ + j, str.data.apply(j)); j += 1 }
      new String(length_ + str.length_, out)
    }

    def substring(beginIndex: Int, endIndex: Int): String = {
      if (beginIndex < 0 || endIndex > length_ || beginIndex > endIndex)
        intrinsics.raise[java.lang.StringIndexOutOfBoundsException]("substring range out of bounds")
      val out = intrinsics.array[Char](endIndex - beginIndex)
      var i   = beginIndex
      while (i < endIndex) { out.update(i - beginIndex, data.apply(i)); i += 1 }
      new String(endIndex - beginIndex, out)
    }

    private def matchesAt(at: Int, str: String): Boolean = {
      var same = at >= 0 && at + str.length_ <= length_
      var j    = 0
      while (same && j < str.length_) { same = data.apply(at + j) == str.data.apply(j); j += 1 }
      same
    }

    def startsWith(prefix: String): Boolean = matchesAt(0, prefix)

    def indexOf(str: String): Int = {
      var at = -1
      var i  = 0
      while (at < 0 && i + str.length_ <= length_) { if (matchesAt(i, str)) at = i; i += 1 }
      at
    }

    def compareTo(anotherString: String): Int = {
      val n = if (length_ < anotherString.length_) length_ else anotherString.length_
      var r = 0
      var i = 0
      while (r == 0 && i < n) { r = data.apply(i) - anotherString.data.apply(i); i += 1 }
      if (r == 0) length_ - anotherString.length_ else r
    }
  }

  class Text {
    @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new", "scalafix:DisableSyntax.var"))
    def ofLong(i: Long): String = {
      var digits = 1
      var rest   = i / 10L
      while (rest != 0L) { digits += 1; rest = rest / 10L }
      val sign = if (i < 0L) 1 else 0
      val out  = intrinsics.array[Char](sign + digits)
      if (sign == 1) out.update(0, '-')
      var value = i
      var k     = sign + digits - 1
      while (k >= sign) {
        val d = value % 10L
        out.update(k, ('0' + (if (d < 0L) -d else d).toInt).toChar)
        value = value / 10L
        k -= 1
      }
      new String(sign + digits, out)
    }
  }

  @SuppressWarnings(Array("scalafix:MutableExposure.exposed-mutable"))
  class ArrayOps[A](val xs: scala.Array[A]) {
    def size: Int = xs.length
  }

  class Predef {
    def intWrapper(x: Int): RichInt    = RichInt(x)
    def charWrapper(c: Char): RichChar = RichChar(c)
    @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new"))
    def intArrayOps(xs: scala.Array[Int]): ArrayOps[Int] = new ArrayOps[Int](xs)
  }

  final def Mirrors: List[p.Mirror] = PackedMirrors.derive(
    (
      Mirror.apply[scala.collection.ArrayOps[?], ArrayOps[?]],
      Mirror.apply[Buffer[?], DeviceBuffer[?]],
      Mirror.apply[mutable.ListBuffer[?], MutableSeq[?]],
      Mirror.apply[mutable.ArrayBuffer[?], MutableSeq[?]],
      Mirror.apply[scala.math.Numeric[?], Numeric[?]],
      Mirror.apply[scala.math.Ordering[?], Ordering[?]],
      Mirror.apply[scala.collection.immutable.Range, Range],
      Mirror.apply[scala.collection.immutable.IndexedSeq[?], IndexedSeq[?]],
      Mirror.apply[scala.collection.immutable.Seq[?], IndexedSeq[?]],
      Mirror.apply[scala.collection.immutable.List[?], ListSeq[?]],
      Mirror.apply[scala.collection.immutable.Vector[?], IndexedSeq[?]],
      Mirror.apply[scala.Option[?], Option[?]],
      Mirror.apply[scala.runtime.RichInt, RichInt],
      Mirror.apply[scala.runtime.RichChar, RichChar],
      Mirror.apply[java.lang.String, String],
      Mirror.apply[polyregion.scalalang.Text.type, Text],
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
