package polyregion.ast.pass

import java.util.concurrent.atomic.AtomicLong

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*

private object NameCounter {

  private val Suffix = """(\d{1,9})$""".r.unanchored

  def seeded(program: p.Program): AtomicLong = AtomicLong(
    (program.entry.toList ::: program.functions)
      .flatMap(_.collectWhere[p.Term] { case p.Term.Select(root, _, _) => root.symbol })
      .collect { case Suffix(id) => id.toLong }
      .maxOption
      .getOrElse(0L)
  )
}
