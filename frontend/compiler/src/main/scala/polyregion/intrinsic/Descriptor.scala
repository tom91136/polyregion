package polyregion.intrinsic

import cats.syntax.all.*
import polyregion.ast.PolyAST as p

object Descriptor {

  private val Primitives: List[(Char, p.Type)] = List(
    'Z' -> p.Type.Bool1,
    'B' -> p.Type.IntS8,
    'S' -> p.Type.IntS16,
    'C' -> p.Type.IntU16,
    'I' -> p.Type.IntS32,
    'J' -> p.Type.IntS64,
    'F' -> p.Type.Float32,
    'D' -> p.Type.Float64,
    'V' -> p.Type.Unit0
  )

  def letter(t: p.Type): Option[Char] = Primitives.collectFirst { case (c, `t`) => c }
  def tpe(c: Char): Option[p.Type]    = Primitives.collectFirst { case (`c`, t) => t }

  def parse(descriptor: String): Option[(List[p.Type], p.Type)] =
    descriptor.indexOf(')') match {
      case close if descriptor.startsWith("(") && close > 0 && close == descriptor.length - 2 =>
        val args = descriptor.substring(1, close).toList.map(tpe(_))
        tpe(descriptor.last).filter(_ => args.forall(_.exists(_ != p.Type.Unit0))).map(args.flatten -> _)
      case _ => None
    }

  def render(args: List[p.Type], rtn: p.Type): Option[String] =
    for {
      as <- args.traverse(letter(_))
      r  <- letter(rtn)
    } yield s"(${as.mkString})$r"
}
