package polyregion.scalalang

import polyregion.ast.Traversal.*
import polyregion.ast.{PolyAST as p, *}

import scala.annotation.tailrec

// an array is a bare pointer in a kernel, so its length is passed from where it is known to the methods that read it
object ArrayLengths {

  private enum Origin {
    case Passed(array: p.Named)
    case Known(length: p.Term)
  }

  // `captured` pairs each length the entry now captures with the array it belongs to
  case class Lowered(program: p.Program, captured: List[(p.Named, p.Named)])

  private val Length = p.Sym("scala.Array.length")

  private def lengthOf(array: p.Named): p.Named = p.Named(s"${array.symbol}_length", p.Type.IntS32)

  private def declared(fn: p.Function, root: p.Named): List[p.Expr] =
    fn.body.collectWhere[p.Stmt] { case p.Stmt.Var(`root`, rhs, _) => rhs }.flatten

  private def assigned(fn: p.Function, root: p.Named): Boolean =
    fn.body.collectFirst_[p.Stmt] { case p.Stmt.Mut(p.Term.Select(`root`, Nil, _), _) => () }.isDefined

  private def fixed(fn: p.Function, length: p.Term): Boolean = length match {
    case p.Term.Select(root, steps, _) => steps.isEmpty && !assigned(fn, root)
    case _                             => true
  }

  def apply(program: p.Program): Result[Lowered] = {
    val functions = program.entry.toList ::: program.functions
    val byName    = functions.map(f => f.name -> f).toMap
    val captures  = program.entry.toList.flatMap(_.termCaptures).map(_.named).toSet

    @tailrec def originOf(fn: p.Function, array: p.Term): Option[Origin] = array match {
      case p.Term.Select(root, Nil, _) if (fn.args ::: fn.termCaptures).exists(_.named == root) =>
        Some(Origin.Passed(root))
      case p.Term.Select(root, Nil, _) if !assigned(fn, root) =>
        declared(fn, root) match {
          case Nil if captures.contains(root) => Some(Origin.Passed(root))
          case p.Expr.Alias(source) :: Nil    => originOf(fn, source)
          case p.Expr.Alloc(size = length) :: Nil if length.tpe == p.Type.IntS32 && fixed(fn, length) =>
            Some(Origin.Known(length))
          case _ => None
        }
      case _ => None
    }

    def actual(ivk: p.Expr.Invoke, callee: p.Function, array: p.Named): p.Term =
      callee.args.indexWhere(_.named == array) match {
        case -1 => p.Term.Select(array, Nil, array.tpe)
        case i  => ivk.args(ivk.args.size - callee.args.size + i)
      }

    def forwarded(ivk: p.Expr.Invoke, needs: Map[p.Sym, List[p.Named]]): List[p.Term] =
      for {
        callee <- ivk.calleeSym.flatMap(byName.get(_)).toList
        array  <- needs.getOrElse(callee.name, Nil)
      } yield actual(ivk, callee, array)

    def measured(fn: p.Function, needs: Map[p.Sym, List[p.Named]]): List[p.Term] =
      fn.body
        .collectWhere[p.Expr] {
          case p.Expr.Invoke(p.Type.FnRef(Length), _, Some(array), _, _) => array :: Nil
          case ivk: p.Expr.Invoke                                        => forwarded(ivk, needs)
        }
        .flatten

    @tailrec def resolve(needs: Map[p.Sym, List[p.Named]]): Map[p.Sym, List[p.Named]] = {
      val next = functions
        .map(fn =>
          fn.name -> measured(fn, needs)
            .flatMap(originOf(fn, _))
            .collect { case Origin.Passed(array) => array }
            .distinct
        )
        .toMap
      if (next == needs) needs else resolve(next)
    }
    val needs = resolve(Map.empty)

    def lengthIn(fn: p.Function)(array: p.Term): p.Term = originOf(fn, array) match {
      case Some(Origin.Known(length))  => length
      case Some(Origin.Passed(source)) => p.Term.Select(lengthOf(source), Nil, p.Type.IntS32)
      case None                        => array
    }

    def rewritten(fn: p.Function): List[p.Stmt] = fn.body.modifyAll[p.Expr] {
      case p.Expr.Invoke(p.Type.FnRef(Length), _, Some(array), _, _) => p.Expr.Alias(lengthIn(fn)(array))
      case ivk: p.Expr.Invoke => ivk.copy(args = ivk.args ::: forwarded(ivk, needs).map(lengthIn(fn)(_)))
      case other              => other
    }

    val unknown = functions.flatMap(fn => measured(fn, needs).filter(originOf(fn, _).isEmpty).map(fn -> _))
    if (unknown.nonEmpty)
      unknown
        .map((fn, array) =>
          s"the length of `${array.repr}` is not known in `${fn.name.repr}`, pass it as an argument instead"
        )
        .distinct
        .mkString("\n")
        .fail
    else {
      val captured = program.entry.toList.flatMap(e => needs(e.name).map(array => lengthOf(array) -> array))
      Lowered(
        program.copy(
          entry = program.entry.map(e =>
            e.copy(
              decl = e.decl.copy(termCaptures = e.decl.termCaptures ::: captured.map((n, _) => p.Arg(n))),
              body = rewritten(e)
            )
          ),
          functions = program.functions.map(f =>
            f.copy(
              decl = f.decl.copy(args = f.decl.args ::: needs(f.name).map(array => p.Arg(lengthOf(array)))),
              body = rewritten(f)
            )
          )
        ),
        captured
      ).success
    }
  }
}
