package polyregion.scalalang

import polyregion.ast.{PolyAST as p, *}
import polyregion.jvm.runtime as rt

import java.nio.ByteBuffer
import scala.quoted.*

object Pickler {

  def tpeAsRuntimeTpe(t: p.Type): rt.Type = t match {
    case p.Type.Bool1        => rt.Type.BOOL
    case p.Type.IntS8        => rt.Type.BYTE
    case p.Type.IntU16       => rt.Type.CHAR
    case p.Type.IntS16       => rt.Type.SHORT
    case p.Type.IntS32       => rt.Type.INT
    case p.Type.IntS64       => rt.Type.LONG
    case p.Type.Float32      => rt.Type.FLOAT
    case p.Type.Float64      => rt.Type.DOUBLE
    case p.Type.Ptr(_, _)    => rt.Type.PTR
    case p.Type.Struct(_, _) => rt.Type.PTR
    case p.Type.Unit0        => rt.Type.VOID
    case illegal             => throw RuntimeException(s"tpeAsRuntimeTpe: Illegal $illegal")
  }

  def readPrim(using q: Quotes) //
  (source: Expr[java.nio.ByteBuffer], byteOffset: Expr[Int], tpe: p.Type): Expr[Any] = tpe match {
    case p.Type.Float32 => '{ $source.getFloat($byteOffset) }
    case p.Type.Float64 => '{ $source.getDouble($byteOffset) }
    case p.Type.Bool1   => '{ if ($source.get($byteOffset) == 0) false else true }
    case p.Type.IntS8   => '{ $source.get($byteOffset) }
    case p.Type.IntU16  => '{ $source.getChar($byteOffset) }
    case p.Type.IntS16  => '{ $source.getShort($byteOffset) }
    case p.Type.IntS32  => '{ $source.getInt($byteOffset) }
    case p.Type.IntS64  => '{ $source.getLong($byteOffset) }
    case p.Type.Unit0   => '{ () }
    case x =>
      throw RuntimeException(s"Cannot get ${x.repr} from buffer, it is not a primitive type")
  }

  def writePrim(using q: Quotes) //
  (target: Expr[java.nio.ByteBuffer], byteOffset: Expr[Int], tpe: p.Type, value: Expr[Any]): Expr[Unit] = tpe match {
    case p.Type.Float32 => '{ $target.putFloat($byteOffset, ${ value.asExprOf[Float] }) }
    case p.Type.Float64 => '{ $target.putDouble($byteOffset, ${ value.asExprOf[Double] }) }
    case p.Type.Bool1   => '{ $target.put($byteOffset, if (!${ value.asExprOf[Boolean] }) 0.toByte else 1.toByte) }
    case p.Type.IntS8   => '{ $target.put($byteOffset, ${ value.asExprOf[Byte] }) }
    case p.Type.IntU16  => '{ $target.putChar($byteOffset, ${ value.asExprOf[Char] }) }
    case p.Type.IntS16  => '{ $target.putShort($byteOffset, ${ value.asExprOf[Short] }) }
    case p.Type.IntS32  => '{ $target.putInt($byteOffset, ${ value.asExprOf[Int] }) }
    case p.Type.IntS64  => '{ $target.putLong($byteOffset, ${ value.asExprOf[Long] }) }
    case p.Type.Unit0   => '{ () }
    case x =>
      throw RuntimeException(
        s"Cannot put ${x.repr} into buffer, it is not a primitive type (source is `${value.show}`)"
      )
  }
}
