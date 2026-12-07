package polyregion.intrinsic

import polyregion.ast.PolyAST as p

object Key {
  def parse(repr: String): Key = {
    val open = repr.indexOf('(')
    val dot  = repr.lastIndexOf('.', open)
    Key(repr.substring(0, dot), repr.substring(dot + 1, open), repr.substring(open))
  }
}

case class Key(owner: String, name: String, descriptor: String) {
  def repr: String = s"$owner.$name$descriptor"

  def parameters: Option[List[p.Type]] = Descriptor.parse(descriptor).map(_._1)
  def result: Option[p.Type]           = Descriptor.parse(descriptor).map(_._2)

  def functionName: p.Sym = {
    val mangled = descriptor.collect { case c if c.isLetterOrDigit => c; case ')' => '_' }
    p.Sym(owner.split('/').toList :+ s"${name}_$mangled")
  }
}
