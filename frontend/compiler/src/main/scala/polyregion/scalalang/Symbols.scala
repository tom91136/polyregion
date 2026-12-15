package polyregion.scalalang

import polyregion.ast.{PolyAST as p, *}

import scala.reflect.ClassTag

object Symbols {
  val JavaLang: List[String] = "java" :: "lang" :: Nil
  val Scala: List[String]    = "scala" :: Nil
  val SeqOps: List[String]   = "scala" :: "collection" :: "SeqOps" :: Nil

  val ClassTag: p.Sym = p.Sym[ClassTag[?]]
  val String: p.Sym   = p.Sym(JavaLang :+ "String")
  val Object: p.Sym   = p.Sym(JavaLang :+ "Object")
  val Any: p.Sym      = p.Sym(Scala :+ "Any")

  val Array: p.Sym = p.Sym("scala" :: "Array" :: Nil)

  val Intrinsics: p.Sym = p.Sym(classOf[intrinsics.type])

  val ArrayMirror: p.Sym = p.Sym(classOf[intrinsics.TypedBuffer[?]])

  val OptionDefined: String = "defined"
}
