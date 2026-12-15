package polyregion.ast.pass

import scala.annotation.tailrec

import polyregion.ast.{PolyAST as p, *}

private object StmtBinders {

  @tailrec
  def stripAnnotated(stmt: p.Stmt): p.Stmt = stmt match {
    case p.Stmt.Annotated(inner, _, _) => stripAnnotated(inner)
    case other                         => other
  }

  def rerooted(roots: Map[String, p.Named])(term: p.Term): p.Term = term match {
    case p.Term.Select(root, steps, tpe) if roots.contains(root.symbol) => p.Term.Select(roots(root.symbol), steps, tpe)
    case other                                                          => other
  }

  def renameBinders(rename: p.Named => p.Named)(stmt: p.Stmt): p.Stmt = stmt match {
    case p.Stmt.Var(n, expr, isMutable)         => p.Stmt.Var(rename(n), expr, isMutable)
    case p.Stmt.ForRange(i, lb, ub, step, body) => p.Stmt.ForRange(rename(i), lb, ub, step, body)
    case p.Stmt.Try(b, hs, fin) => p.Stmt.Try(b, hs.map(h => h.copy(binder = h.binder.map(rename))), fin)
    case other                  => other
  }

  def declarations(stmts: List[p.Stmt]): List[p.Named] = {
    def walk(found: List[p.Named], stmts: List[p.Stmt]): List[p.Named] = stmts.foldLeft(found) { (found, stmt) =>
      stmt match {
        case p.Stmt.Var(n, _, _)                      => n :: found
        case p.Stmt.While(_, b)                       => walk(found, b)
        case p.Stmt.ForRange(induction = i, body = b) => walk(i :: found, b)
        case p.Stmt.Cond(_, t, f)                     => walk(walk(found, t), f)
        case p.Stmt.Raise(_, _, cleanup)              => walk(found, cleanup)
        case p.Stmt.Try(b, hs, fin) =>
          walk(hs.foldLeft(walk(found, b))((found, h) => walk(h.binder.toList ::: found, h.body)), fin)
        case p.Stmt.Annotated(inner, _, _) => walk(found, List(inner))
        case _                             => found
      }
    }
    walk(Nil, stmts).reverse
  }

  def lowerNested(lower: List[p.Stmt] => List[p.Stmt])(stmt: p.Stmt): List[p.Stmt] = stmt match {
    case annotated @ p.Stmt.Annotated(inner, _, _) =>
      lower(List(inner)) match {
        case init :+ last => init :+ annotated.copy(inner = last)
        case Nil          => Nil
        case other        => other
      }
    case tried @ p.Stmt.Try(body, handlers, fin) =>
      List(
        tried.copy(
          body = lower(body),
          handlers = handlers.map(h => h.copy(body = lower(h.body))),
          fin = lower(fin)
        )
      )
    case other => List(other)
  }

  def freshNamer(function: p.Function, prefix: String): p.Type => p.Named = {
    val supply = NameSupply(
      function.decl.flatParams.map(_.named.symbol) ::: declarations(function.body).map(_.symbol)
    )
    val candidates = Iterator.from(0)
    tpe => p.Named(supply.fresh(s"$prefix${candidates.next()}"), tpe)
  }

  private def descend(s: p.Stmt)(g: List[p.Stmt] => List[p.Stmt]): p.Stmt = s match {
    case p.Stmt.Annotated(inner, pos, comment) => p.Stmt.Annotated(descend(inner)(g), pos, comment)
    case p.Stmt.Cond(c, t, e)                  => p.Stmt.Cond(c, g(t), g(e))
    case p.Stmt.While(c, b)                    => p.Stmt.While(c, g(b))
    case p.Stmt.ForRange(i, lb, ub, st, b)     => p.Stmt.ForRange(i, lb, ub, st, g(b))
    case p.Stmt.Try(b, hs, fin)                => p.Stmt.Try(g(b), hs.map(h => h.copy(body = g(h.body))), g(fin))
    case p.Stmt.Raise(v, k, cleanup)           => p.Stmt.Raise(v, k, g(cleanup))
    case other                                 => other
  }

  def mapBlocks(stmts: List[p.Stmt])(g: List[p.Stmt] => List[p.Stmt]): List[p.Stmt] =
    g(stmts.map(descend(_)(mapBlocks(_)(g))))

  def mapStmts(stmts: List[p.Stmt])(f: p.Stmt => List[p.Stmt]): List[p.Stmt] = {
    def one(s: p.Stmt): List[p.Stmt] = s match {
      case p.Stmt.Annotated(inner, pos, comment) => one(inner).map(p.Stmt.Annotated(_, pos, comment))
      case other                                 => f(other)
    }
    mapBlocks(stmts)(_.flatMap(one(_)))
  }
}
