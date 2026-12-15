package polyregion.javalang

import cats.syntax.all.*
import com.sun.tools.javac.code.Flags
import com.sun.tools.javac.code.Symbol as JSymbol
import polyregion.ast.ScalarTypes.JvmPrim
import polyregion.ast.pass.CellEligibility
import polyregion.ast.{PolyAST as p, *}
import polyregion.bytecode.ReflectedArrays

import javax.lang.model.`type`.{ArrayType, DeclaredType, TypeKind, TypeMirror}
import javax.lang.model.util.{Elements, Types}
import javax.lang.model.element.{ElementKind, Modifier, NestingKind, TypeElement, VariableElement}
import scala.jdk.CollectionConverters.*

object JavaTyper {

  private val ReflectedArrayName = "polyregion.jvm.runtime.ReflectedArray"

  private def boxedPrim(name: String): Option[p.Type] = ScalarTypes.jvmPrimOfBoxed(name).map(_.tpe)

  def reflectedArray(m: TypeMirror): Boolean = m match {
    case declared: DeclaredType =>
      declared.asElement match {
        case elem: TypeElement =>
          elem.getQualifiedName.toString == ReflectedArrayName || elem.getInterfaces.asScala.exists(
            reflectedArray(_)
          ) ||
          reflectedArray(elem.getSuperclass)
        case _ => false
      }
    case _ => false
  }

  val PrimOfKind: Map[TypeKind, JvmPrim] =
    ScalarTypes.JvmPrims.map(prim => TypeKind.valueOf(prim.name.toUpperCase) -> prim).toMap

  def descriptorOf(types: Types, elements: Elements, t: TypeMirror): String =
    PrimOfKind
      .get(t.getKind)
      .fold {
        if (t.getKind == TypeKind.VOID) "V"
        else
          types.erasure(t) match {
            case a: ArrayType => "[" + descriptorOf(types, elements, a.getComponentType)
            case d: DeclaredType =>
              d.asElement match {
                case e: TypeElement => s"L${elements.getBinaryName(e).toString.replace('.', '/')};"
                case _              => ""
              }
            case _ => ""
          }
      }(_.code.toString)

  def reflectedElement(m: TypeMirror): Option[p.Type] = m match {
    case declared: DeclaredType =>
      declared.asElement match {
        case elem: TypeElement =>
          ReflectedArrays
            .elementOf(elem.getQualifiedName.toString)
            .orElse(
              declared.getTypeArguments.asScala.headOption.flatMap {
                case arg: DeclaredType =>
                  arg.asElement match {
                    case argElem: TypeElement => boxedPrim(argElem.getQualifiedName.toString)
                    case _                    => None
                  }
                case _ => None
              }
            )
        case _ => None
      }
    case _ => None
  }

  def methodName(impl: JSymbol.MethodSymbol): String = impl.owner match {
    case cls: JSymbol.ClassSymbol => s"${structName(cls)}.${impl.name}"
    case _                        => impl.name.toString
  }

  // a local or anonymous class has no qualified name, the flat name is unique per compilation
  def structName(elem: TypeElement): String = (elem.getNestingKind, elem) match {
    case (NestingKind.LOCAL | NestingKind.ANONYMOUS, c: JSymbol.ClassSymbol) => c.flatName.toString
    case _                                                                   => elem.getQualifiedName.toString
  }

  def instanceFields(elem: TypeElement): List[VariableElement] =
    elem.getEnclosedElements.asScala.toList.collect {
      case f: VariableElement if f.getKind == ElementKind.FIELD && !f.getModifiers.contains(Modifier.STATIC) => f
    }

  private def memberFields(c: JSymbol.ClassSymbol): List[JSymbol.VarSymbol] = {
    c.complete()
    c.members().getSymbols().asScala.toList.reverse.collect {
      case v: JSymbol.VarSymbol if v.getKind == ElementKind.FIELD && !v.isStatic => v
    }
  }

  def stateFields(elem: TypeElement): List[VariableElement] = elem match {
    case c: JSymbol.ClassSymbol => memberFields(c)
    case _                      => instanceFields(elem)
  }

  // javac marks the state a local class captures synthetic and getEnclosedElements hides it
  def structFieldElements(elem: TypeElement): List[VariableElement] = elem match {
    case c: JSymbol.ClassSymbol
        if elem.getNestingKind == NestingKind.LOCAL || elem.getNestingKind == NestingKind.ANONYMOUS =>
      memberFields(c)
    case _ => instanceFields(elem)
  }

  // the enclosing instance of an inner class: a field of the layout only for a region that selects it
  def outerRefElements(elem: TypeElement): List[VariableElement] = elem match {
    case c: JSymbol.ClassSymbol if elem.getNestingKind == NestingKind.MEMBER =>
      memberFields(c).filter(v => (v.flags() & Flags.SYNTHETIC) != 0)
    case _ => Nil
  }

  def hostFieldElements(elem: TypeElement): List[VariableElement] = structFieldElements(elem) ::: outerRefElements(elem)

  def structFields(elem: TypeElement): List[(String, TypeMirror)] =
    structFieldElements(elem).map(f => f.getSimpleName.toString -> f.asType)

  private def heldByValue(m: TypeMirror): Option[TypeElement] = m match {
    case d: DeclaredType if !reflectedArray(d) && typer(d).exists {
          case p.Type.Struct(_, _) => true; case _ => false
        } =>
      Some(d.asElement).collect { case e: TypeElement => e }
    case _ => None
  }

  def needsCells(elem: TypeElement): Boolean = {
    def reach(e: TypeElement, seen: Map[p.Sym, TypeElement]): Map[p.Sym, TypeElement] = {
      val name = p.Sym(structName(e))
      if (seen.contains(name)) seen
      else
        structFields(e)
          .flatMap((_, m) => heldByValue(m))
          .foldLeft(seen.updated(name, e))((acc, c) => reach(c, acc))
    }
    val classes = reach(elem, Map.empty)
    val defs = classes.map { (name, e) =>
      val members = structFields(e).map { (field, m) =>
        p.Named(field, heldByValue(m).fold(p.Type.Nothing)(c => p.Type.Struct(p.Sym(structName(c)), Nil)))
      }
      name -> p.StructDef(name, Nil, members, Nil)
    }
    val mutable = classes.toSet.flatMap { (name, e) =>
      structFieldElements(e)
        .filterNot(_.getModifiers.contains(Modifier.FINAL))
        .map(f => name -> f.getSimpleName.toString)
    }
    CellEligibility.needsCells(p.Type.Struct(p.Sym(structName(elem)), Nil), defs, mutable)
  }

  // objects an array holds are shared by reference when they can be written, so its slots point at them
  private def element(m: TypeMirror): Result[p.Type] = typer(m).map { t =>
    if (heldByValue(m).exists(needsCells(_))) p.Type.Ptr(t, p.Type.Space.Global) else t
  }

  def outerRefOf(sym: JSymbol): Option[(String, String)] = sym match {
    case f: JSymbol.VarSymbol if !f.isStatic && (f.flags() & Flags.SYNTHETIC) != 0 =>
      f.owner match {
        case c: JSymbol.ClassSymbol if c.getNestingKind == NestingKind.MEMBER => Some(structName(c) -> f.name.toString)
        case _                                                                => None
      }
    case _ => None
  }

  def structSyms(t: p.Type): List[p.Sym] = t match {
    case p.Type.Struct(n, args) => n :: args.flatMap(structSyms(_))
    case p.Type.Ptr(c, _)       => structSyms(c)
    case p.Type.Arr(c, _, _)    => structSyms(c)
    case p.Type.Exec(_, as, r)  => as.flatMap(structSyms(_)) ++ structSyms(r)
    case _                      => Nil
  }

  def lowerStruct(elem: TypeElement, outerRefs: Set[(String, String)]): Result[p.StructDef] =
    (structFields(elem) ::: outerRefElements(elem)
      .filter(f => outerRefs.contains(structName(elem) -> f.getSimpleName.toString))
      .map(f => f.getSimpleName.toString -> f.asType))
      .traverse((name, mirror) => typer(mirror).map(t => p.Named(name, t)))
      .map { members =>
        p.StructDef(p.Sym(structName(elem)), Nil, members, Nil)
      }

  // a constant with state is rejected rather than flattened to an ordinal
  private def enumAsOrdinal(elem: TypeElement): Result[p.Type] = {
    val state = instanceFields(elem)
    if (state.isEmpty) p.Type.IntS32.success
    else
      (s"Cannot lower `${elem.getQualifiedName}` as an ordinal: its constants carry state " +
        s"(${state.map(_.getSimpleName).mkString(", ")})").fail
  }

  def typer(m: TypeMirror): Result[p.Type] = m.getKind match {
    case TypeKind.BOOLEAN => p.Type.Bool1.success
    case TypeKind.BYTE    => p.Type.IntS8.success
    case TypeKind.SHORT   => p.Type.IntS16.success
    case TypeKind.INT     => p.Type.IntS32.success
    case TypeKind.LONG    => p.Type.IntS64.success
    case TypeKind.CHAR    => p.Type.IntU16.success
    case TypeKind.FLOAT   => p.Type.Float32.success
    case TypeKind.DOUBLE  => p.Type.Float64.success
    case TypeKind.VOID    => p.Type.Unit0.success
    case TypeKind.NULL    => p.Type.Nothing.success
    case TypeKind.ARRAY =>
      m match {
        case array: ArrayType => element(array.getComponentType).map(p.Type.Ptr(_, p.Type.Space.Global))
        case _                => unlowerable(m)
      }
    case TypeKind.DECLARED =>
      m match {
        case declared: DeclaredType =>
          if (reflectedArray(declared))
            reflectedElement(declared)
              .map(p.Type.Ptr(_, p.Type.Space.Global))
              .toRight(CompilerException(s"Cannot lower the element type of `$m`"))
          else
            declared.asElement match {
              case elem: TypeElement => declaredType(elem)
              case _                 => unlowerable(m)
            }
        case _ => unlowerable(m)
      }
    case _ => unlowerable(m)
  }

  private def unlowerable(m: TypeMirror): Result[p.Type] = s"Cannot lower Java type `$m` (kind=${m.getKind})".fail

  private def declaredType(elem: TypeElement): Result[p.Type] =
    boxedPrim(elem.getQualifiedName.toString) match {
      case Some(t) => t.success
      case None =>
        elem.getQualifiedName.toString match {
          case "java.lang.Void"                      => p.Type.Unit0.success
          case _ if elem.getKind == ElementKind.ENUM => enumAsOrdinal(elem)
          // TODO carry type arguments through once generic structs are supported
          case _ => p.Type.Struct(p.Sym(structName(elem)), Nil).success
        }
    }
}
