package polyregion.launch

import polyregion.ast.PolyAST as p
import polyregion.ast.ScalarTypes.JvmPrim
import polyregion.javalang.LaunchDescriptor
import polyregion.launch.LoweredCallable.hostPrim

import scala.jdk.CollectionConverters.*

object Operand {

  extension (operand: Operand[LaunchDescriptor.Source]) {
    def argument: LaunchDescriptor.Argument = operand match {
      case Scalar(prim)   => LaunchDescriptor.Argument.scalar(hostPrim(prim))
      case Array(element) => LaunchDescriptor.Argument.array(hostPrim(element))
      case Literal(value) => LaunchDescriptor.Argument.literal(value)
      case Callable(lowered) =>
        val fields = for {
          environment      <- lowered.environment.toList
          (offset, source) <- environment.fields
        } yield LaunchDescriptor.EnvironmentField(offset, source)
        LaunchDescriptor.Argument.callable(lowered.environment.fold(0)(_.size), fields.asJava)
    }
  }
}

@SuppressWarnings(Array("bonsai:identical-cases"))
enum Operand[+A] {
  case Scalar(prim: JvmPrim)
  case Array(element: JvmPrim)
  case Literal(value: Long)
  case Callable(lowered: LoweredCallable[A])

  def tpe: p.Type = this match {
    case Scalar(prim)      => prim.tpe
    case Array(element)    => p.Type.Ptr(element.tpe, p.Type.Space.Global)
    case Literal(_)        => p.Type.IntS64
    case Callable(lowered) => lowered.tpe
  }

  def typeSize: Option[p.Program.TypeSize] = this match {
    case Scalar(prim)   => Some(p.Program.TypeSize(prim.tpe, prim.size))
    case Array(element) => Some(p.Program.TypeSize(element.tpe, element.size))
    case Literal(_)     => Some(p.Program.TypeSize(p.Type.IntS64, 8))
    case Callable(lowered) =>
      lowered.environment.map(e => p.Program.TypeSize(p.Type.Struct(e.definition.name, Nil), e.size))
  }

  def callable: Option[LoweredCallable[A]] = this match {
    case Callable(lowered)                 => Some(lowered)
    case Scalar(_) | Array(_) | Literal(_) => None
  }
}
