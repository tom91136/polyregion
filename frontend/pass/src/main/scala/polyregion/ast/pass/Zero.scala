package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, defaultTerm}

private object Zero {

  def term(tpe: p.Type): Option[p.Term] = defaultTerm(tpe) match {
    case p.Term.Unit0Const | p.Term.Poison(_) => None
    case other                                => Some(other)
  }

  def members(defs: Map[p.Sym, p.StructDef], tpe: p.Type): Option[List[(String, p.Type)]] = tpe match {
    case p.Type.Struct(name, args) =>
      defs.get(name).filter(d => !d.isUnion && d.tpeVars.size == args.size).map { d =>
        val env = d.tpeVars.map(_.name).zip(args).toMap
        d.members.map(m => m.symbol -> Binders.instantiate(m.tpe, env))
      }
    case _ => None
  }

  @SuppressWarnings(Array("bonsai:linear-in-loop"))
  private def into(defs: Map[p.Sym, p.StructDef], target: p.Term.Select): Option[List[p.Stmt]] =
    term(target.tpe) match {
      case Some(zero) => Some(List(p.Stmt.Mut(target, p.Expr.Alias(zero))))
      case None =>
        members(defs, target.tpe).flatMap { ms =>
          ms.foldLeft(Option(List.empty[p.Stmt])) { case (acc, (name, tpe)) =>
            for {
              done <- acc
              next <- into(defs, p.Term.Select(target.root, target.steps :+ p.PathStep.Field(name), tpe))
            } yield done ::: next
          }
        }
    }

  def declare(defs: Map[p.Sym, p.StructDef], named: p.Named, mutable: Boolean): Option[List[p.Stmt]] =
    term(named.tpe) match {
      case Some(zero) => Some(List(p.Stmt.Var(named, Some(p.Expr.Alias(zero)), mutable)))
      case None       => into(defs, p.Term.Select(named, Nil, named.tpe)).map(p.Stmt.Var(named, None) :: _)
    }
}
