package polyregion.ast

import polyregion.ast.PolyAST as p

import java.lang.reflect.Modifier
import scala.annotation.tailrec
import scala.reflect.ClassTag

extension (e: => p.Sym.type) {

  def apply[T](using tag: ClassTag[T]): p.Sym = apply(tag.runtimeClass)

  def apply[T](cls: Class[T]): p.Sym = {
    // normalise naming differences
    // Java        => package.Companion$Member
    // Scala Macro => package.Companion$.Member
    @tailrec def go(cls: Class[?], xs: List[String] = Nil, companion: Boolean = false): List[String] = {
      val name = cls.getSimpleName + (if (companion) "$" else "")
      Option(cls.getEnclosingClass) match {
        case None    => cls.getPackage.getName.split("\\.").toList ::: name :: xs
        case Some(c) => go(c, name :: xs, Modifier.isStatic(cls.getModifiers))
      }
    }
    p.Sym(go(cls))
  }

}
