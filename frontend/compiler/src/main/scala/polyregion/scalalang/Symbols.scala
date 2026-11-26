package polyregion.scalalang

import polyregion.ast.{PolyAST as p, *}
//import polyregion.scala.Buffer

import scala.reflect.ClassTag

object Symbols {
  val JavaLang: List[String]      = "java" :: "lang" :: Nil
  val Scala: List[String]         = "scala" :: Nil
  val ScalaMath: List[String]     = "scala" :: "math" :: "package$" :: Nil
  val JavaMath: List[String]      = "java" :: "lang" :: "Math$" :: Nil
  val SeqMutableOps: List[String] = "scala" :: "collection" :: "mutable" :: "SeqOps" :: Nil
  val SeqOps: List[String]        = "scala" :: "collection" :: "SeqOps" :: Nil

//  val Buffer   = p.Sym[Buffer[_]]
  val ClassTag: p.Sym = p.Sym[ClassTag[?]]
  val String: p.Sym   = p.Sym(JavaLang :+ "String")
  val Object: p.Sym   = p.Sym(JavaLang :+ "Object")

  val Array: p.Sym              = p.Sym("scala" :: "Array" :: Nil)
  val ArrayModule: List[String] = "scala" :: "Array$" :: Nil

  val Intrinsics: p.Sym = p.Sym(classOf[intrinsics.type])

  //
  val ArrayMirror: p.Sym = p.Sym(classOf[intrinsics.TypedBuffer[?]])

  // Array don't delegate to aneeds a ClassTag which it can't have for *

  // val Array         = p.Sym(classOf[Array[Int]])

}
