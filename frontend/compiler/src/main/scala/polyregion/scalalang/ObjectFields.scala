package polyregion.scalalang

import polyregion.ast.Traversal.*
import polyregion.ast.{PolyAST as p, *}
import polyregion.scalalang.Retyper.referent

// a method of an `object` receives the object, which a kernel only needs for its fields: the ones that cannot change
// are captured by value, and an object with no other use is dropped
object ObjectFields {

  case class Field(owner: p.Named, name: String)

  // `captured` pairs each capture the entry gained with the field it holds
  case class Lowered(program: p.Program, captured: List[(p.Named, Field)])

  private def withoutReceivers(dropped: Set[p.Sym])(body: List[p.Stmt]): List[p.Stmt] = body.modifyAll[p.Expr] {
    case ivk @ p.Expr.Invoke(_, _, Some(receiver), _, _) if referent(receiver.tpe).exists(dropped) =>
      ivk.copy(receiver = None)
    case other => other
  }

  def apply(program: p.Program)(byValue: (Field, p.Type) => Boolean): Lowered = {
    val functions = program.entry.toList ::: program.functions
    val objects = functions
      .flatMap(_.moduleCaptures.flatMap(arg => referent(arg.named.tpe).map(_ -> arg.named)))
      .toMap
    val members = program.defs.map(d => d.name -> d.members).toMap

    def fieldOf(term: p.Term): Option[(Field, p.Named)] = term match {
      case p.Term.Select(root, p.PathStep.Field(name) :: _, _) =>
        for {
          struct <- referent(root.tpe)
          owner  <- objects.get(struct)
          member <- members.getOrElse(struct, Nil).find(_.symbol == name)
          field = Field(owner, name)
          if byValue(field, member.tpe)
        } yield field -> p.Named(s"${owner.symbol}_$name", member.tpe)
      case _ => None
    }

    val written = functions.flatMap(_.body.collectWhere[p.Stmt] { case p.Stmt.Mut(target, _) => target: p.Term }).toSet
    val kept = functions.flatMap(fn =>
      withoutReceivers(objects.keySet)(fn.body)
        .collectWhere[p.Term] {
          case s: p.Term.Select if written.contains(s) || fieldOf(s).isEmpty => referent(s.root.tpe)
        }
        .flatten
    )
    val dropped = objects.keySet -- kept

    def isDropped(arg: p.Arg): Boolean = referent(arg.named.tpe).exists(dropped)

    def read(fn: p.Function): List[(p.Named, Field)] = fn.body
      .collectWhere[p.Term] { case s: p.Term.Select if referent(s.root.tpe).exists(dropped) => fieldOf(s) }
      .flatten
      .map(_.swap)
      .distinct

    def lower(fn: p.Function, captured: List[(p.Named, Field)]): p.Function = fn.copy(
      decl = fn.decl.copy(
        receiver = fn.decl.receiver.filterNot(isDropped(_)),
        moduleCaptures = fn.decl.moduleCaptures.filterNot(isDropped(_)),
        termCaptures = fn.decl.termCaptures ::: captured.map((named, _) => p.Arg(named))
      ),
      body = withoutReceivers(dropped)(fn.body).modifyAll[p.Term] {
        case s @ p.Term.Select(root, _ :: rest, tpe) if referent(root.tpe).exists(dropped) =>
          fieldOf(s).fold(s)((_, named) => p.Term.Select(named, rest, tpe))
        case other => other
      }
    )

    val captured = functions.flatMap(read(_)).distinct
    Lowered(
      program.copy(
        entry = program.entry.map(lower(_, captured)),
        functions = program.functions.map(fn => lower(fn, read(fn)))
      ),
      captured
    )
  }
}
