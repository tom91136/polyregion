package polyregion

import polyregion.ast.*
import polyregion.launch.CompileOptions
import polyregion.scalalang.{Compiler, Quoted, StdLibMirrors}

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, ObjectInputStream, ObjectOutputStream}
import scala.quoted.*

object CompilerTests {

  @SuppressWarnings(Array("scalafix:GivenPlacement.orphan-given"))
  given ToExpr[Throwable] with {
    @SuppressWarnings(Array("bonsai:as-instance-of"))
    def apply(e: Throwable)(using q: Quotes): Expr[Throwable] = {
      val os = ByteArrayOutputStream()
      ObjectOutputStream(os).writeObject(e)
      val packs = os.toByteArray.grouped(8192).toList

      import q.reflect.*

      val (defs, refs) = packs.zipWithIndex.map { case (pack, i) =>
        val symbol = Symbol.newVal(Symbol.spliceOwner, s"pack$i", TypeRepr.of[Array[Byte]], Flags.Lazy, Symbol.noSymbol)
        (
          ValDef(symbol, Some(Expr(pack).asTerm)),
          Ref(symbol).asExprOf[Array[Byte]]
        )
      }.unzip

      Block(
        defs,
        '{
          def exceptionData: Array[Byte] = Array.concat(${ Varargs(refs) }*)
          ObjectInputStream(ByteArrayInputStream(exceptionData)).readObject().asInstanceOf[Throwable]
        }.asTerm
      ).asExprOf[Throwable]

    }
  }

  @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
  inline def compilerAssert(inline f: Any): Unit = ${ compilerAssert('f) }
  private def compilerAssert(using q: Quotes)(expr: Expr[Any]): Expr[Unit] = {
    println("In!")
    val l = RenderedLog("")

    def failed(e: Throwable): Expr[Unit] = {
      println(s"Log=${l.size}")
      println(l.render().mkString("\n"))
      '{
        val exception: Throwable = ${ Expr(e) }
        exception.setStackTrace(
          exception.getStackTrace.takeWhile(e => e.getClassName != "jdk.internal.reflect.NativeMethodAccessorImpl")
        )
        throw exception
      }
    }

    val compiled =
      try
        for {
          (_, _, _) <- Compiler.compileExpr(using Quoted(q))(
            l,
            expr,
            StdLibMirrors.Tables,
            CompileOptions.Default
          )
        } yield '{ () }
      catch {
        case e: Throwable => Left(e)
      }

    compiled.fold(
      failed(_),
      v => {
        println(s"Log=${l.size}")
        println(l.render().mkString("\n"))
        v
      }
    )

  }

}
