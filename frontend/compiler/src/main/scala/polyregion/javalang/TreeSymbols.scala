package polyregion.javalang

import com.sun.source.tree.*
import com.sun.tools.javac.code.Symbol as JSymbol
import com.sun.tools.javac.tree.JCTree
import polyregion.ast.*

import javax.lang.model.`type`.{DeclaredType, TypeKind, TypeMirror}
import javax.lang.model.element.TypeElement
import javax.lang.model.util.Types

private object TreeSymbols {

  def jcType(t: Tree): TypeMirror = t match {
    case jc: JCTree => jc.`type`
  }

  private def declaredName(m: TypeMirror): String = Option(m)
    .collect { case d: DeclaredType if d.getKind == TypeKind.DECLARED => d.asElement }
    .collect { case e: TypeElement => e.getQualifiedName.toString }
    .getOrElse("")

  def isStringTpe(m: TypeMirror): Boolean = declaredName(m) == "java.lang.String"

  def isAssertionErrorTpe(m: TypeMirror): Boolean = declaredName(m) == "java.lang.AssertionError"

  def symOf(t: Tree): Option[JSymbol] = t match {
    case i: JCTree.JCIdent        => Option(i.sym)
    case f: JCTree.JCFieldAccess  => Option(f.sym)
    case v: JCTree.JCVariableDecl => Option(v.sym)
    case _                        => None
  }

  def methodSymOf(t: Tree): Result[JSymbol.MethodSymbol] =
    symOf(t).collect { case m: JSymbol.MethodSymbol => m }.failIfEmpty(s"`$t` does not name a method")

  def methodDeclSym(m: MethodTree): JSymbol.MethodSymbol = m match {
    case d: JCTree.JCMethodDecl => d.sym
  }

  def declOf(v: VariableTree): JSymbol = v match {
    case d: JCTree.JCVariableDecl => d.sym
  }

  def bodied(t: MethodTree): Boolean = Option(t).flatMap(m => Option(m.getBody)).isDefined

  def ownerName(sym: JSymbol): String = sym.owner match {
    case c: JSymbol.ClassSymbol => JavaTyper.structName(c)
    case o                      => Option(o).fold("")(_.toString)
  }

  // reflection resolves statics by binary name, which keeps member-class owners distinct from their package path
  def binaryOwnerName(sym: JSymbol): String = sym.owner match {
    case c: JSymbol.ClassSymbol => c.flatName.toString
    case o                      => Option(o).fold("")(_.toString)
  }

  def fullName(sym: JSymbol): String = {
    val owner = ownerName(sym)
    if (owner.isEmpty) sym.name.toString else s"$owner.${sym.name}"
  }

  // javac hands out different MethodSymbol instances for one method, so the table is keyed by name and erased type
  def methodKey(sym: JSymbol.MethodSymbol, types: Types): String =
    s"${fullName(sym)}${types.erasure(sym.asType)}"

  private val ForeignPackages = List("java.", "javax.", "jdk.", "sun.", "com.sun.")

  def isUserMethod(sym: JSymbol.MethodSymbol): Boolean = {
    val owner = ownerName(sym)
    !ForeignPackages.exists(owner.startsWith(_))
  }

  private val MetafactoryOwner = "java.lang.invoke.LambdaMetafactory"

  // LambdaToMethod runs before GENERATE, so a lambda is an invokedynamic whose bootstrap args name the impl method
  def dynamicSym(mi: MethodInvocationTree): Option[JSymbol.DynamicMethodSymbol] =
    symOf(mi.getMethodSelect).collect { case d: JSymbol.DynamicMethodSymbol => d }

  def metafactoryImpl(d: JSymbol.DynamicMethodSymbol): Option[JSymbol.MethodSymbol] = {
    val bsm     = Option(d.bsm).map(_.baseSymbol())
    val bsmName = bsm.fold("")(_.name.toString)
    val isFactory = bsm.exists(b => ownerName(b) == MetafactoryOwner) &&
      (bsmName == "metafactory" || bsmName == "altMetafactory")
    if (!isFactory || Option(d.staticArgs).forall(_.length < 2)) None
    else
      d.staticArgs(1) match {
        case h: JSymbol.MethodHandleSymbol =>
          h.baseSymbol() match {
            case m: JSymbol.MethodSymbol => Some(m)
            case _                       => None
          }
        case _ => None
      }
  }

  def classOwned(v: JSymbol): Boolean = v.owner match {
    case _: JSymbol.ClassSymbol => true
    case _                      => false
  }

  def staticFieldOf(t: Tree): Option[JSymbol.VarSymbol] = symOf(t).collect {
    case v: JSymbol.VarSymbol if v.isStatic && classOwned(v) => v
  }
}
