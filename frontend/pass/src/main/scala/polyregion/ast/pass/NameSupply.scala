package polyregion.ast.pass

import scala.annotation.tailrec
import scala.collection.mutable

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*

private object NameSupply {

  private val Suffix = """(\d{1,9})$""".r.unanchored

  private def suffixOf(symbol: String): Option[Long] = symbol match {
    case Suffix(id) => Some(id.toLong)
    case _          => None
  }

  def apply(taken: Iterable[String] = Nil): NameSupply = new NameSupply(mutable.Set.from(taken), 0L)

  def at(counter: Long): NameSupply = new NameSupply(mutable.Set.empty, counter)

  def seeded(program: p.Program): NameSupply = {
    val names = (program.entry.toList ::: program.functions)
      .flatMap(_.collectWhere[p.Term] { case p.Term.Select(root, _, _) => root.symbol })
    new NameSupply(mutable.Set.from(names), names.flatMap(suffixOf(_)).maxOption.getOrElse(0L) + 1)
  }
}

@SuppressWarnings(Array("scalafix:DisableSyntax.var"))
class NameSupply private (taken: mutable.Set[String], private var counter: Long) {

  def fresh(preferred: String): String = unique(preferred, identity)

  def fresh(namespace: List[String], preferred: String): String = {
    val scope = namespace.mkString(".")
    unique(preferred, name => if (scope.isEmpty) name else s"$scope.$name")
  }

  private def unique(preferred: String, key: String => String): String =
    if (taken.add(key(preferred))) preferred
    else {
      val stem = preferred.reverse.dropWhile(c => c.isDigit || c == '_').reverse
      @tailrec def go(index: Int): String = {
        val candidate = s"${stem}_$index"
        if (taken.add(key(candidate))) candidate else go(index + 1)
      }
      go(1)
    }

  def nextId(): Long = {
    val id = counter
    counter += 1
    id
  }

  def numbered(prefix: String): String = fresh(s"$prefix${nextId()}")
}
