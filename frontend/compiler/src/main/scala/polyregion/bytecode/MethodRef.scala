package polyregion.bytecode

import net.bytebuddy.jar.asm.Type
import polyregion.ast.PolyAST as p
import polyregion.intrinsic.Key

case class MethodRef(owner: String, name: String, desc: String, instance: Boolean = false) {
  def repr: String = s"$owner.$name$desc"
  def sym: p.Sym   = p.Sym(repr)
  def key: Key     = Key(owner.replace('.', '/'), name, desc)
  def arity: Int   = Type.getArgumentTypes(desc).length
}
