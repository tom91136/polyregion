package polyregion.launch

import polyregion.ast.PolyAST as p
import polyregion.ast.ScalarTypes
import polyregion.jvm.compiler as ct
import polyregion.jvm.marshal.TypeLayout
import polyregion.jvm.marshal.TypeLayout.{Field, Kind}

object TypeLayouts {

  val TagMember: String = "#tag"

  private def descriptorOf(tpe: p.Type): Option[String] = tpe match {
    case p.Type.Ptr(comp, _) => descriptorOf(comp).map("[" + _)
    case t                   => ScalarTypes.jvmPrimOf(t).map(_.code.toString)
  }

  private def pointerDepth(tpe: p.Type): Int = tpe match {
    case p.Type.Ptr(component, _) => 1 + pointerDepth(component)
    case _                        => 0
  }

  def of(
      sdef: p.StructDef,
      layout: ct.StructLayout,
      className: String = "",
      tag: Int = -1,
      nameOf: p.Sym => String = _.fqcn,
      descriptors: String => String = _ => "",
      readOnly: String => Boolean = _ => false,
      readbackWritable: String => Boolean = _ => false,
      needsCells: Boolean = false
  ): TypeLayout = {
    val laid = layout.members.map(m => m.name -> m).toMap
    val fields = sdef.members.flatMap { named =>
      laid.get(named.symbol).map { m =>
        val kind = named.tpe match {
          case p.Type.Struct(_, _) => Kind.STRUCT
          case p.Type.Ptr(_, _)    => Kind.ARRAY
          case _                   => Kind.PRIM
        }
        val element = (named.tpe match {
          case p.Type.Struct(name, _)                               => Some(name)
          case p.Type.Ptr(p.Type.Struct(name, _), _)                => Some(name)
          case p.Type.Ptr(p.Type.Ptr(p.Type.Struct(name, _), _), _) => Some(name)
          case _                                                    => None
        }).fold("")(nameOf)
        val descriptor =
          Some(descriptors(named.symbol)).filter(_.nonEmpty).orElse(descriptorOf(named.tpe)).getOrElse("")
        Field(
          named.symbol,
          descriptor = descriptor,
          kind = kind,
          offset = m.offsetInBytes.toInt,
          size = m.sizeInBytes.toInt,
          element = element,
          readOnly = readOnly(named.symbol),
          readbackWritable = readbackWritable(named.symbol),
          ptrDepth = pointerDepth(named.tpe)
        )
      }
    }.toArray
    val tagOffset = laid.get(TagMember).fold(-1)(_.offsetInBytes.toInt)
    TypeLayout(
      nameOf(sdef.name),
      className,
      layout.sizeInBytes.toInt,
      layout.alignment.toInt,
      tagOffset,
      if (tagOffset >= 0) tag else -1,
      fields,
      needsCells
    )
  }
}
