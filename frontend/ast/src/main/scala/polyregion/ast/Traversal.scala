package polyregion.ast

import polyregion.ast.PolyAST as p
import scala.collection.mutable
import scala.deriving.Mirror
import scala.compiletime.{erasedValue, summonInline}
import scala.util.NotGiven
import scala.quoted.*

object Traversal {

  inline def constructProduct[A](inline tup: Tuple)(using Mirror.ProductOf[A]): A =
    ${ constructProductImpl[A]('tup) }

  @SuppressWarnings(Array("bonsai:as-instance-of", "scalafix:BannedSyntax.product-traversal"))
  private def constructProductImpl[A: Type](tup: Expr[Tuple])(using Quotes): Expr[A] = {
    import quotes.reflect.*
    val tpe = TypeRepr.of[A]
    val sym = tpe.typeSymbol
    val fs  = sym.caseFields

    val tas = tpe match {
      case AppliedType(_, xs) => xs
      case _                  => Nil
    }
    val tats = tas.map(t => TypeTree.of(using t.asType.asInstanceOf[Type[Any]]))

    val as: List[Term] = fs.zipWithIndex.map { case (f, idx) =>
      tpe.memberType(f).asType match {
        case '[ft] => '{ ${ tup }.productElement(${ Expr(idx) }).asInstanceOf[ft] }.asTerm
      }
    }

    val ctor: Term = Select(New(TypeTree.of[A]), sym.primaryConstructor)
    val mk: Term   = if (tats.nonEmpty) TypeApply(ctor, tats) else ctor
    Apply(mk, as).asExprOf[A]
  }

  private inline def isB[A, B]: Boolean = inline erasedValue[A] match {
    case _: B => true
    case _    => false
  }

  private inline def summonAll[T <: Tuple, B]: List[Traversal[?, B]] = inline erasedValue[T] match {
    case _: EmptyTuple => Nil
    case _: (t *: ts)  => summonInline[Traversal[t, B]] :: summonAll[ts, B]
  }

  private def singleton[A, B](aSubB: Boolean): Traversal[A, B] =
    SingletonTraversal(aSubB)

  private class SingletonTraversal[A, B](aSubB: Boolean) extends Traversal[A, B] {
    extension (a: A) {
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def visitAll(f: B => Unit): Unit = if (aSubB) f(a.asInstanceOf[B])
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def collectFirst_[C](f: PartialFunction[B, C]): Option[C] =
        if (aSubB) f.lift(a.asInstanceOf[B]) else None
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def modifyAll(f: B => B): A =
        if (aSubB) {
          val fb = f(a.asInstanceOf[B])
          if (a.getClass.isInstance(fb)) fb.asInstanceOf[A] else a
        } else a
      def modifyAllInternal(f: B => B): A = a
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def modifyCollect[C](f: B => (B, C)): (A, List[C]) =
        if (aSubB) {
          val (b0, c0) = f(a.asInstanceOf[B])
          if (a.getClass.isInstance(b0)) (b0.asInstanceOf[A], c0 :: Nil) else (a, c0 :: Nil)
        } else (a, Nil)
      def modifyCollectInternal[C](f: B => (B, C)): (A, List[C]) = (a, Nil)
    }
  }

  private def product[A, B](
      m: Mirror.ProductOf[A],
      tssThunk: => Array[Traversal[?, B]],
      aSubB: Boolean
  ): Traversal[A, B] = ProductTraversal(m, tssThunk, aSubB)

  private class ProductTraversal[A, B](
      m: Mirror.ProductOf[A],
      tssThunk: => Array[Traversal[?, B]],
      aSubB: Boolean
  ) extends Traversal[A, B] {
    private lazy val tss = tssThunk
    extension (a: A) {
      @SuppressWarnings(
        Array("bonsai:as-instance-of", "scalafix:DisableSyntax.var", "scalafix:BannedSyntax.product-traversal")
      )
      def visitAll(f: B => Unit): Unit = {
        if (aSubB) f(a.asInstanceOf[B])
        val prod = a.asInstanceOf[Product]
        val arr  = tss
        var i    = 0
        while (i < arr.length) {
          arr(i).asInstanceOf[Traversal[Any, B]].visitAll(prod.productElement(i))(f)
          i += 1
        }
      }
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def collectFirst_[C](f: PartialFunction[B, C]): Option[C] = {
        val prod = a.asInstanceOf[Product]
        val arr  = tss
        val n    = arr.length
        @SuppressWarnings(Array("scalafix:BannedSyntax.product-traversal"))
        def loop(i: Int): Option[C] =
          if (i >= n) None
          else
            arr(i)
              .asInstanceOf[Traversal[Any, B]]
              .collectFirst_(prod.productElement(i))(f)
              .orElse(loop(i + 1))
        if (aSubB) f.lift(a.asInstanceOf[B]).orElse(loop(0)) else loop(0)
      }
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def modifyAll(f: B => B): A = {
        val a0 = modifyAllInternal(f)
        if (aSubB) {
          val fb = f(a0.asInstanceOf[B])
          if (a0.getClass.isInstance(fb)) fb.asInstanceOf[A] else a0
        } else a0
      }
      @SuppressWarnings(
        Array(
          "bonsai:as-instance-of",
          "scalafix:DisableSyntax.var",
          "scalafix:DisableSyntax.null",
          "scalafix:BannedSyntax.product-traversal"
        )
      )
      def modifyAllInternal(f: B => B): A = {
        val prod = a.asInstanceOf[Product]
        val arr  = tss
        val n    = arr.length
        var out  = null: Array[Any] | Null
        var i    = 0
        while (i < n) {
          val x = prod.productElement(i)
          val y = arr(i).asInstanceOf[Traversal[Any, B]].modifyAll(x)(f)
          if (out != null) out(i) = y
          else if (y.asInstanceOf[AnyRef] ne x.asInstanceOf[AnyRef]) {
            val copy = Array.ofDim[Any](n)
            var j    = 0
            while (j < i) {
              copy(j) = prod.productElement(j)
              j += 1
            }
            copy(i) = y
            out = copy
          }
          i += 1
        }
        if (out == null) a else m.fromProduct(Tuple.fromArray(out.nn))
      }
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def modifyCollect[C](f: B => (B, C)): (A, List[C]) = {
        val (a0, cs) = modifyCollectInternal(f)
        if (aSubB) {
          val (b0, c0) = f(a0.asInstanceOf[B])
          if (a0.getClass.isInstance(b0)) (b0.asInstanceOf[A], c0 :: cs) else (a0, c0 :: cs)
        } else (a0, cs)
      }
      @SuppressWarnings(
        Array("bonsai:as-instance-of", "scalafix:DisableSyntax.var", "scalafix:BannedSyntax.product-traversal")
      )
      def modifyCollectInternal[C](f: B => (B, C)): (A, List[C]) = {
        val prod = a.asInstanceOf[Product]
        val arr  = tss
        val n    = arr.length
        val out  = Array.ofDim[Any](n)
        val cs   = mutable.ListBuffer.empty[C]
        var i    = 0
        while (i < n) {
          val (nx, cx) = arr(i).asInstanceOf[Traversal[Any, B]].modifyCollect(prod.productElement(i))(f)
          out(i) = nx
          cs ++= cx
          i += 1
        }
        (m.fromProduct(Tuple.fromArray(out)), cs.toList)
      }
    }
  }

  private def sum[A, B](
      s: Mirror.SumOf[A],
      tssThunk: => Array[Traversal[?, B]],
      aSubB: Boolean
  ): Traversal[A, B] = SumTraversal(s, tssThunk, aSubB)

  private class SumTraversal[A, B](s: Mirror.SumOf[A], tssThunk: => Array[Traversal[?, B]], aSubB: Boolean)
      extends Traversal[A, B] {
    private lazy val tss = tssThunk
    extension (a: A) {
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def visitAll(f: B => Unit): Unit =
        tss(s.ordinal(a)).asInstanceOf[Traversal[A, B]].visitAll(a)(f)
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def collectFirst_[C](f: PartialFunction[B, C]): Option[C] =
        tss(s.ordinal(a)).asInstanceOf[Traversal[A, B]].collectFirst_(a)(f)
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def modifyAll(f: B => B): A = {
        val a1 = tss(s.ordinal(a)).asInstanceOf[Traversal[A, B]].modifyAllInternal(a)(f)
        if (aSubB) f(a1.asInstanceOf[B]).asInstanceOf[A] else a1
      }
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def modifyAllInternal(f: B => B): A =
        tss(s.ordinal(a)).asInstanceOf[Traversal[A, B]].modifyAllInternal(a)(f)
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def modifyCollect[C](f: B => (B, C)): (A, List[C]) = {
        val (a1, cs) = tss(s.ordinal(a)).asInstanceOf[Traversal[A, B]].modifyCollectInternal(a)(f)
        if (aSubB) {
          val (b0, c0) = f(a1.asInstanceOf[B])
          (b0.asInstanceOf[A], c0 :: cs)
        } else (a1, cs)
      }
      @SuppressWarnings(Array("bonsai:as-instance-of"))
      def modifyCollectInternal[C](f: B => (B, C)): (A, List[C]) =
        tss(s.ordinal(a)).asInstanceOf[Traversal[A, B]].modifyCollectInternal(a)(f)
    }
  }

  inline given derived[A, B](using inline m: Mirror.Of[A]): Traversal[A, B] =
    inline m match {
      case _: Mirror.Singleton =>
        singleton[A, B](isB[A, B])
      case p: Mirror.ProductOf[A] =>
        product[A, B](p, summonAll[p.MirroredElemTypes, B].toArray, isB[A, B])
      case s: Mirror.SumOf[A] =>
        sum[A, B](s, summonAll[s.MirroredElemTypes, B].toArray, isB[A, B])
    }

  private object NullTraversal extends Traversal[Any, Any] {
    extension (a: Any) {
      def visitAll(f: Any => Unit): Unit                               = ()
      def collectFirst_[C](f: PartialFunction[Any, C]): Option[C]      = None
      def modifyAll(f: Any => Any): Any                                = a
      def modifyAllInternal(f: Any => Any): Any                        = a
      def modifyCollect[C](f: Any => (Any, C)): (Any, List[C])         = (a, Nil)
      def modifyCollectInternal[C](f: Any => (Any, C)): (Any, List[C]) = (a, Nil)
    }
  }

  @SuppressWarnings(
    Array("bonsai:as-instance-of", "scalafix:DisableSyntax.return", "scalafix:DisableSyntax.var")
  )
  private def mapShared[A](xs: List[A])(g: A => A): List[A] = {
    var rest = xs
    while (rest.nonEmpty) {
      val x = rest.head
      val y = g(x)
      if (y.asInstanceOf[AnyRef] ne x.asInstanceOf[AnyRef]) {
        val out = mutable.ListBuffer.empty[A]
        var it  = xs
        while (it ne rest) {
          out += it.head
          it = it.tail
        }
        out += y
        rest = rest.tail
        while (rest.nonEmpty) {
          out += g(rest.head)
          rest = rest.tail
        }
        return out.toList
      }
      rest = rest.tail
    }
    xs
  }

  @SuppressWarnings(
    Array("bonsai:as-instance-of", "scalafix:DisableSyntax.return", "scalafix:DisableSyntax.var")
  )
  private def mapShared[A](xs: Vector[A])(g: A => A): Vector[A] = {
    var i = 0
    while (i < xs.length) {
      val x = xs(i)
      val y = g(x)
      if (y.asInstanceOf[AnyRef] ne x.asInstanceOf[AnyRef]) {
        val out = Vector.newBuilder[A]
        out ++= xs.take(i)
        out += y
        i += 1
        while (i < xs.length) {
          out += g(xs(i))
          i += 1
        }
        return out.result()
      }
      i += 1
    }
    xs
  }

  @SuppressWarnings(Array("bonsai:as-instance-of"))
  private def mapShared[A](o: Option[A])(g: A => A): Option[A] = o match {
    case Some(x) =>
      val y = g(x)
      if (y.asInstanceOf[AnyRef] eq x.asInstanceOf[AnyRef]) o else Some(y)
    case None => o
  }

  @SuppressWarnings(Array("bonsai:as-instance-of"))
  def empty[A, B]: Traversal[A, B] = NullTraversal.asInstanceOf[Traversal[A, B]]

  given [A, B](using NotGiven[A <:< Product]): Traversal[A, B] =
    empty

  given [A, B](using t: Traversal[A, B]): Traversal[List[A], B] = ListTraversal(t)

  private class ListTraversal[A, B](t: Traversal[A, B]) extends Traversal[List[A], B] {
    extension (xs: List[A]) {
      @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
      def visitAll(f: B => Unit): Unit = {
        var it = xs
        while (it.nonEmpty) {
          t.visitAll(it.head)(f)
          it = it.tail
        }
      }
      def collectFirst_[C](f: PartialFunction[B, C]): Option[C] =
        xs.view.map(t.collectFirst_(_)(f)).collectFirst { case Some(x) => x }
      def modifyAll(f: B => B): List[A]         = mapShared(xs)(t.modifyAll(_)(f))
      def modifyAllInternal(f: B => B): List[A] = mapShared(xs)(t.modifyAll(_)(f))
      @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
      def modifyCollect[C](f: B => (B, C)): (List[A], List[C]) = {
        val bsBuf  = mutable.ListBuffer.empty[A]
        val cssBuf = mutable.ListBuffer.empty[C]
        var it     = xs
        while (it.nonEmpty) {
          val r = t.modifyCollect(it.head)(f)
          bsBuf += r._1
          cssBuf ++= r._2
          it = it.tail
        }
        (bsBuf.toList, cssBuf.toList)
      }
      def modifyCollectInternal[C](f: B => (B, C)): (List[A], List[C]) = modifyCollect(f)
    }
  }

  given [A, B](using t: Traversal[A, B]): Traversal[Vector[A], B] = VectorTraversal(t)

  private class VectorTraversal[A, B](t: Traversal[A, B]) extends Traversal[Vector[A], B] {
    extension (xs: Vector[A]) {
      @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
      def visitAll(f: B => Unit): Unit = {
        var i = 0
        while (i < xs.length) {
          t.visitAll(xs(i))(f)
          i += 1
        }
      }
      def collectFirst_[C](f: PartialFunction[B, C]): Option[C] =
        xs.view.map(t.collectFirst_(_)(f)).collectFirst { case Some(x) => x }
      def modifyAll(f: B => B): Vector[A]         = mapShared(xs)(t.modifyAll(_)(f))
      def modifyAllInternal(f: B => B): Vector[A] = mapShared(xs)(t.modifyAll(_)(f))
      def modifyCollect[C](f: B => (B, C)): (Vector[A], List[C]) = {
        val bsBuf  = mutable.ArrayBuffer.empty[A]
        val cssBuf = mutable.ListBuffer.empty[C]
        xs.foreach { x =>
          val r = t.modifyCollect(x)(f)
          bsBuf += r._1
          cssBuf ++= r._2
        }
        (bsBuf.toVector, cssBuf.toList)
      }
      def modifyCollectInternal[C](f: B => (B, C)): (Vector[A], List[C]) = modifyCollect(f)
    }
  }

  given [A, B](using t: Traversal[A, B]): Traversal[Option[A], B] = OptionTraversal(t)

  private class OptionTraversal[A, B](t: Traversal[A, B]) extends Traversal[Option[A], B] {
    extension (o: Option[A]) {
      def visitAll(f: B => Unit): Unit                          = if (o.isDefined) t.visitAll(o.get)(f)
      def collectFirst_[C](f: PartialFunction[B, C]): Option[C] = o.fold(None)(t.collectFirst_(_)(f))
      def modifyAll(f: B => B): Option[A]                       = mapShared(o)(t.modifyAll(_)(f))
      def modifyAllInternal(f: B => B): Option[A]               = mapShared(o)(t.modifyAll(_)(f))
      def modifyCollect[C](f: B => (B, C)): (Option[A], List[C]) = o match {
        case None    => (None, Nil)
        case Some(x) => val (b, cs) = t.modifyCollect(x)(f); (Some(b), cs)
      }
      def modifyCollectInternal[C](f: B => (B, C)): (Option[A], List[C]) = modifyCollect(f)
    }
  }

  given Traversal[p.Term, p.Type] = derived
  given Traversal[p.Expr, p.Type] = derived
  given Traversal[p.Stmt, p.Type] = derived
  given Traversal[p.Type, p.Type] = derived

  given Traversal[p.Type, p.Term] = derived
  given Traversal[p.Term, p.Term] = derived
  given Traversal[p.Expr, p.Term] = derived
  given Traversal[p.Stmt, p.Term] = derived

  given Traversal[p.Type, p.Expr] = derived
  given Traversal[p.Term, p.Expr] = derived
  given Traversal[p.Expr, p.Expr] = derived
  given Traversal[p.Stmt, p.Expr] = derived

  given Traversal[p.Type, p.Stmt] = derived
  given Traversal[p.Term, p.Stmt] = derived
  given Traversal[p.Expr, p.Stmt] = derived
  given Traversal[p.Stmt, p.Stmt] = derived

  given Traversal[p.Signature, p.Type]    = derived
  given Traversal[p.Arg.Boundary, p.Type] = empty
  given Traversal[p.FunctionDecl, p.Type] = derived
  given Traversal[p.FunctionDecl, p.Term] = empty
  given Traversal[p.FunctionDecl, p.Expr] = empty
  given Traversal[p.FunctionDecl, p.Stmt] = empty

  given Traversal[p.Function, p.Type] = derived
  given Traversal[p.Function, p.Term] = derived
  given Traversal[p.Function, p.Expr] = derived
  given Traversal[p.Function, p.Stmt] = derived

  given Traversal[p.StructDef, p.Type] = derived

  extension [A](a: A) {

    inline def visitAll[B](using t: Traversal[A, B])(f: B => Unit): Unit = t.visitAll(a)(f)
    def collectAll[B](using t: Traversal[A, B]): List[B]                 = t.collectAll(a)
    def collectWhere[B](using t: Traversal[A, B]): [C] => PartialFunction[B, C] => List[C] = [C] =>
      (f: PartialFunction[B, C]) => t.collectWhere(a)(f)
    def collectFirst_[B](using t: Traversal[A, B]): [C] => PartialFunction[B, C] => Option[C] = [C] =>
      (f: PartialFunction[B, C]) => t.collectFirst_(a)(f)

    def collectWhereOption[B](using t: Traversal[A, B]): [C] => (B => Option[C]) => List[C] = [C] =>
      (f: B => Option[C]) => t.collectWhere(a)(f.unlift)

    def collectFirstOption[B](using t: Traversal[A, B]): [C] => (B => Option[C]) => Option[C] = [C] =>
      (f: B => Option[C]) => t.collectFirst_(a)(f.unlift)

    def modifyAll[B](using t: Traversal[A, B])(f: B => B): A = t.modifyAll(a)(f)
    @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
    def modifyCollect[B, C](using t: Traversal[A, B])(f: B => (B, C)): (A, List[C]) =
      t.modifyCollect(a)(f)
  }
}

trait Traversal[A, B] {
  extension (a: A) {
    def visitAll(f: B => Unit): Unit
    def collectAll: List[B] = {
      val out = List.newBuilder[B]
      visitAll(out += _)
      out.result()
    }
    def collectWhere[C](f: PartialFunction[B, C]): List[C] = {
      val out     = List.newBuilder[C]
      val collect = f.runWith(out += _)
      visitAll { value =>
        collect(value)
        ()
      }
      out.result()
    }
    def collectFirst_[C](f: PartialFunction[B, C]): Option[C]
    def modifyAll(f: B => B): A
    @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
    def modifyCollect[C](f: B => (B, C)): (A, List[C])
    def modifyAllInternal(f: B => B): A
    @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
    def modifyCollectInternal[C](f: B => (B, C)): (A, List[C])
  }
}
