package polyregion.scalalang

import polyregion.scalalang.intrinsics.TypedBuffer

@SuppressWarnings(Array("bonsai:receiver-parameter"))
object RangeOps {

  private def emptyAt(start: Int, end: Int, step: Int, inclusive: Boolean): Boolean =
    (start > end && step > 0) || (start < end && step < 0) || (start == end && !inclusive)

  class Info(val start: Int, val end: Int, val step: Int, val inclusive: Boolean, val empty: Boolean) {
    private def hi: Long = if (inclusive) end.toLong else if (step > 0) end.toLong - 1L else end.toLong + 1L
    private def n: Long =
      if (empty) 0L
      else if (step > 0) (hi - start.toLong) / step.toLong + 1L
      else (start.toLong - hi) / (-step.toLong) + 1L
    private def value(k: Long): Int = (start.toLong + k * step.toLong).toInt

    private def checkedLength(): Int = {
      if (n > Int.MaxValue.toLong)
        intrinsics.raise[java.lang.IllegalArgumentException]("seqs cannot contain more than Int.MaxValue elements.")
      n.toInt
    }

    def by(step: Int): Info = {
      if (step == 0) intrinsics.raise[java.lang.IllegalArgumentException]("step cannot be 0.")
      Info(start, end, step, inclusive, emptyAt(start, end, step, inclusive))
    }

    def length: Int       = checkedLength()
    def size: Int         = length
    def isEmpty: Boolean  = empty
    def nonEmpty: Boolean = !empty

    def contains(x: Int): Boolean =
      if (x == end && !inclusive) false
      else if (step > 0) {
        if (x < start || x > end) false else step == 1 || (x.toLong - start.toLong) % step.toLong == 0L
      } else {
        if (x < end || x > start) false else step == -1 || (start.toLong - x.toLong) % (-step.toLong) == 0L
      }

    def apply(idx: Int): Int = {
      val len = checkedLength()
      if (idx < 0 || idx >= len) intrinsics.raise[java.lang.IndexOutOfBoundsException]("index out of bounds")
      value(idx.toLong)
    }

    def head: Int = {
      if (empty) intrinsics.raise[java.util.NoSuchElementException]("head on empty Range")
      start
    }

    def last: Int = {
      if (empty) intrinsics.raise[java.util.NoSuchElementException]("last on empty Range")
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
      if (empty) intrinsics.raise[java.lang.UnsupportedOperationException]("empty.reduceLeft")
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

    def sum: Int = {
      checkedLength()
      if (empty) 0
      else if (n == 1L) start
      else ((n * (start.toLong + (start.toLong + (n - 1L) * step.toLong))) / 2L).toInt
    }

    @SuppressWarnings(
      Array("bonsai:unspecialised-function", "scalafix:BannedSyntax.explicit-new", "scalafix:DisableSyntax.var")
    )
    def map[B](f: Int => B): SeqInfo[B] = {
      val len   = checkedLength()
      val out   = intrinsics.array[B](len)
      var k     = 0L
      val count = n
      while (k < count) {
        out.update(k.toInt, f(value(k)))
        k += 1L
      }
      new SeqInfo[B](len, out)
    }

    @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new", "scalafix:DisableSyntax.var"))
    def filter(p: Int => Boolean): SeqInfo[Int] = {
      val len   = checkedLength()
      val out   = intrinsics.array[Int](len)
      var k     = 0L
      var m     = 0
      val count = n
      while (k < count) {
        val x = value(k)
        if (p(x)) { out.update(m, x); m += 1 }
        k += 1L
      }
      new SeqInfo[Int](m, out)
    }
  }

  class SeqInfo[A](val length: Int, val data: TypedBuffer[A]) {
    def size: Int         = length
    def isEmpty: Boolean  = length == 0
    def nonEmpty: Boolean = length != 0
    def apply(i: Int): A  = data.apply(i)
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def foreach[U](f: A => U): Unit = {
      var i = 0
      while (i < length) { f(data.apply(i)); i += 1 }
    }
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def foldLeft[B](z: B)(op: (B, A) => B): B = {
      var acc = z
      var i   = 0
      while (i < length) { acc = op(acc, data.apply(i)); i += 1 }
      acc
    }
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def exists(p: A => Boolean): Boolean = {
      var found = false
      var i     = 0
      while (i < length && !found) { found = p(data.apply(i)); i += 1 }
      found
    }
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def forall(p: A => Boolean): Boolean = {
      var all = true
      var i   = 0
      while (i < length && all) { all = p(data.apply(i)); i += 1 }
      all
    }
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def count(p: A => Boolean): Int = {
      var found = 0
      var i     = 0
      while (i < length) { if (p(data.apply(i))) found += 1; i += 1 }
      found
    }
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def sum: A = {
      var acc = intrinsics.zero[A]
      var i   = 0
      while (i < length) { acc = intrinsics.add(acc, data.apply(i)); i += 1 }
      acc
    }
    @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new", "scalafix:DisableSyntax.var"))
    def map[B](f: A => B): SeqInfo[B] = {
      val out = intrinsics.array[B](length)
      var i   = 0
      while (i < length) { out.update(i, f(data.apply(i))); i += 1 }
      new SeqInfo[B](length, out)
    }
    @SuppressWarnings(Array("scalafix:BannedSyntax.explicit-new", "scalafix:DisableSyntax.var"))
    def filter(p: A => Boolean): SeqInfo[A] = {
      val out = intrinsics.array[A](length)
      var i   = 0
      var m   = 0
      while (i < length) {
        val x = data.apply(i)
        if (p(x)) { out.update(m, x); m += 1 }
        i += 1
      }
      new SeqInfo[A](m, out)
    }
  }

  def until(start: Int, end: Int): Info =
    Info(start, end, 1, inclusive = false, emptyAt(start, end, 1, inclusive = false))

  @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
  def untilStep(start: Int, end: Int, step: Int): Info = {
    if (step == 0) intrinsics.raise[java.lang.IllegalArgumentException]("step cannot be 0.")
    Info(start, end, step, inclusive = false, emptyAt(start, end, step, inclusive = false))
  }

  def to(start: Int, end: Int): Info =
    Info(start, end, 1, inclusive = true, emptyAt(start, end, 1, inclusive = true))

  @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
  def toStep(start: Int, end: Int, step: Int): Info = {
    if (step == 0) intrinsics.raise[java.lang.IllegalArgumentException]("step cannot be 0.")
    Info(start, end, step, inclusive = true, emptyAt(start, end, step, inclusive = true))
  }

  def by(i: Info, step: Int): Info                = i.by(step)
  def length(i: Info): Int                        = i.length
  def size(i: Info): Int                          = i.size
  def isEmpty(i: Info): Boolean                   = i.isEmpty
  def nonEmpty(i: Info): Boolean                  = i.nonEmpty
  def contains(i: Info, x: Int): Boolean          = i.contains(x)
  def apply(i: Info, idx: Int): Int               = i.apply(idx)
  def head(i: Info): Int                          = i.head
  def last(i: Info): Int                          = i.last
  def sum(i: Info): Int                           = i.sum
  def exists(i: Info, p: Int => Boolean): Boolean = i.exists(p)
  def forall(i: Info, p: Int => Boolean): Boolean = i.forall(p)
  def count(i: Info, p: Int => Boolean): Int      = i.count(p)
  def foreach(i: Info, f: Int => Unit): Unit      = i.foreach(f)
  @SuppressWarnings(Array("bonsai:unspecialised-function"))
  def foldLeft[B](i: Info, z: B, op: (B, Int) => B): B = i.foldLeft(z)(op)
  def reduce(i: Info, op: (Int, Int) => Int): Int      = i.reduce(op)
  def reduceLeft(i: Info, op: (Int, Int) => Int): Int  = i.reduceLeft(op)
  def map(i: Info, f: Int => Int): SeqInfo[Int]        = i.map(f)
  def filter(i: Info, p: Int => Boolean): SeqInfo[Int] = i.filter(p)

  def seqLength(s: SeqInfo[Int]): Int                        = s.length
  def seqSize(s: SeqInfo[Int]): Int                          = s.size
  def seqApply(s: SeqInfo[Int], idx: Int): Int               = s.apply(idx)
  def seqSum(s: SeqInfo[Int]): Int                           = s.sum
  def seqExists(s: SeqInfo[Int], p: Int => Boolean): Boolean = s.exists(p)
  def seqForall(s: SeqInfo[Int], p: Int => Boolean): Boolean = s.forall(p)
  def seqCount(s: SeqInfo[Int], p: Int => Boolean): Int      = s.count(p)
  def seqForeach(s: SeqInfo[Int], f: Int => Unit): Unit      = s.foreach(f)
  @SuppressWarnings(Array("bonsai:unspecialised-function"))
  def seqFoldLeft[B](s: SeqInfo[Int], z: B, op: (B, Int) => B): B = s.foldLeft(z)(op)
  def seqMap(s: SeqInfo[Int], f: Int => Int): SeqInfo[Int]        = s.map(f)
  def seqFilter(s: SeqInfo[Int], p: Int => Boolean): SeqInfo[Int] = s.filter(p)
}
