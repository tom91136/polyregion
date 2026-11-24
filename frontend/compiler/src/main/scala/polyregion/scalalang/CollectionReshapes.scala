package polyregion.scalalang

import polyregion.ast.{PolyAST as p, *}
import polyregion.scalalang.RangeMirror.MutableSeq
import polyregion.scalalang.intrinsics.TypedBuffer

import scala.quoted.*

object CollectionReshapes {

  private val bufferWrite: (Quotes, Expr[Any]) => Expr[Any] = (quotes, xs) => {
    given Quotes = quotes
    import quotes.reflect.*
    xs match {
      case '{ $xs: polyregion.scalalang.Buffer[a] } =>
        '{
          new MutableSeq[a](
            $xs.length,
            new TypedBuffer[a] {
              override def apply(i: scala.Int): a                 = $xs(i)
              override def update(i: scala.Int, x: a): scala.Unit = $xs(i) = x
            }
          )
        }
      case other => report.errorAndAbort(s"Buffer reshape expects a Buffer, got ${other.show}")
    }
  }

  private val bufferRead: (Quotes, Expr[Any]) => Expr[Any] = (quotes, xs) => {
    given Quotes = quotes
    import quotes.reflect.*
    xs match {
      case '{ $xs: MutableSeq[t] } =>
        '{ polyregion.scalalang.Buffer.tabulate[t]($xs.length_)($xs(_)) }
      case other => report.errorAndAbort(s"Buffer reshape expects a MutableSeq, got ${other.show}")
    }
  }

  private val listBufferWrite: (Quotes, Expr[Any]) => Expr[Any] = (quotes, xs) => {
    given Quotes = quotes
    import quotes.reflect.*
    xs match {
      case '{ $xs: scala.collection.mutable.ListBuffer[a] } =>
        '{
          new MutableSeq[a](
            $xs.length,
            new TypedBuffer[a] {
              override def apply(i: scala.Int): a                 = $xs(i)
              override def update(i: scala.Int, x: a): scala.Unit = $xs(i) = x
            }
          )
        }
      case other => report.errorAndAbort(s"ListBuffer reshape expects a ListBuffer, got ${other.show}")
    }
  }

  private val listBufferRead: (Quotes, Expr[Any]) => Expr[Any] = (quotes, xs) => {
    given Quotes = quotes
    import quotes.reflect.*
    xs match {
      case '{ $xs: MutableSeq[t] } =>
        '{ scala.collection.mutable.ListBuffer.tabulate[t]($xs.length_)($xs(_)) }
      case other => report.errorAndAbort(s"ListBuffer reshape expects a MutableSeq, got ${other.show}")
    }
  }

  val all: Map[p.Sym, TwinReshape] = Map(
    p.Sym("polyregion.scalalang.Buffer")         -> TwinReshape(bufferWrite, bufferRead),
    p.Sym("scala.collection.mutable.ListBuffer") -> TwinReshape(listBufferWrite, listBufferRead)
  )
}
