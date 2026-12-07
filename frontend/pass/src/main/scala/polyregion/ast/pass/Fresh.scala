package polyregion.ast.pass

import scala.collection.mutable

import polyregion.ast.PolyAST as p

private class Fresh(taken: mutable.Set[String]) {
  private val suffixes = Iterator.from(0)
  def apply(prefix: String, tpe: p.Type): p.Named = {
    val name = Iterator.continually(s"$prefix${suffixes.next()}").dropWhile(taken).next()
    taken += name
    p.Named(name, tpe)
  }
}
