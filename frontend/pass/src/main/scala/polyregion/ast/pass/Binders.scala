package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*

@SuppressWarnings(Array("scalafix:NoPackagePrivate.package-private"))
private[ast] object Binders {

  private inline val ExecPrefix = "#binders_exec#"

  private def substVars[A](t: p.Type, env: Map[String, A])(bound: (p.Type.Var, A) => p.Type): p.Type = t match {
    case variable @ p.Type.Var(name, _)  => env.get(name).fold(variable)(bound(variable, _))
    case p.Type.Struct(name, args)       => p.Type.Struct(name, args.map(substVars(_, env)(bound)))
    case p.Type.Ptr(comp, space)         => p.Type.Ptr(substVars(comp, env)(bound), space)
    case p.Type.Arr(comp, length, space) => p.Type.Arr(substVars(comp, env)(bound), length, space)
    case p.Type.Exec(vars, args, rtn) =>
      val nested = env -- vars.map(_.name)
      p.Type.Exec(vars, args.map(substVars(_, nested)(bound)), substVars(rtn, nested)(bound))
    case other => other
  }

  def instantiate(t: p.Type, env: Map[String, p.Type]): p.Type = substVars(t, env)((_, value) => value)

  def instantiateIn[A](a: A, env: Map[String, p.Type])(using Traversal[A, p.Type]): A =
    a.modifyAll[p.Type](protectExec(_))
      .modifyAll[p.Type] {
        case variable @ p.Type.Var(name, _) => env.getOrElse(name, variable)
        case other                          => other
      }
      .modifyAll[p.Type](unprotectExec(_))

  def renameVars(t: p.Type, env: Map[String, String]): p.Type =
    substVars(t, env)((variable, name) => variable.copy(name = name))

  private def protectExec(tpe: p.Type): p.Type = tpe match {
    case p.Type.Exec(vars, args, rtn) if !vars.forall(_.name.startsWith(ExecPrefix)) =>
      val renamed: List[p.Type.Var] =
        vars.map(variable => p.Type.Var(ExecPrefix + variable.name, variable.exactSizeInBytes))
      val env = vars.map(_.name).zip(renamed.map(_.name)).toMap
      p.Type.Exec(renamed, args.map(renameVars(_, env)), renameVars(rtn, env))
    case other => other
  }

  private def unprotectExec(tpe: p.Type): p.Type = tpe match {
    case variable @ p.Type.Var(name, _) if name.startsWith(ExecPrefix) =>
      variable.copy(name = name.stripPrefix(ExecPrefix))
    case p.Type.Exec(vars, args, rtn) =>
      p.Type.Exec(vars.map(variable => variable.copy(name = variable.name.stripPrefix(ExecPrefix))), args, rtn)
    case other => other
  }

  private def resolveVars(
      t: p.Type,
      env: Map[String, p.Type],
      bound: Set[String],
      resolving: Set[String],
      missing: p.Type.Var => Either[String, p.Type]
  ): Either[String, p.Type] = t match {
    case variable @ p.Type.Var(name, _) if bound(name) => Right(variable)
    case p.Type.Var(name, _) if resolving(name)        => Left(s"cyclic reference to `$name`")
    case variable @ p.Type.Var(name, _) =>
      env.get(name) match {
        case Some(value) => resolveVars(value, env, bound, resolving + name, missing)
        case None        => missing(variable)
      }
    case p.Type.Struct(name, args) => resolveAll(args, env, bound, resolving, missing).map(p.Type.Struct(name, _))
    case p.Type.Ptr(component, space) =>
      resolveVars(component, env, bound, resolving, missing).map(p.Type.Ptr(_, space))
    case p.Type.Arr(component, length, space) =>
      resolveVars(component, env, bound, resolving, missing).map(p.Type.Arr(_, length, space))
    case p.Type.Exec(typeVariables, args, rtn) =>
      val nested = bound ++ typeVariables.map(_.name)
      for {
        resolvedArgs <- resolveAll(args, env, nested, resolving, missing)
        resolvedRtn  <- resolveVars(rtn, env, nested, resolving, missing)
      } yield p.Type.Exec(typeVariables, resolvedArgs, resolvedRtn)
    case other => Right(other)
  }

  private def resolveAll(
      values: List[p.Type],
      env: Map[String, p.Type],
      bound: Set[String],
      resolving: Set[String],
      missing: p.Type.Var => Either[String, p.Type]
  ): Either[String, List[p.Type]] =
    values.foldRight[Either[String, List[p.Type]]](Right(Nil)) { (value, result) =>
      for {
        head <- resolveVars(value, env, bound, resolving, missing)
        tail <- result
      } yield head :: tail
    }

  def resolve(t: p.Type, env: Map[String, p.Type]): Either[String, p.Type] =
    resolveVars(t, env, Set.empty, Set.empty, variable => Left(s"unresolved type variable `${variable.name}`"))

  def substitute(t: p.Type, env: Map[String, p.Type]): p.Type =
    resolveVars(t, env, Set.empty, Set.empty, Right(_)).getOrElse(t)
}
