package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *}
import polyregion.ast.pass.TypeOps.pathType

// XXX keep this header when editing the pass: update it, do not remove it
// chooses the source-language storage representation before rendering. erased callable members retain their ABI
// byte, empty aggregate members are elided, and address-taken scalar values are materialised as private lvalues.
// an elided empty base is represented by its enclosing object's address followed by an explicit pointer Cast
// examples:
//   struct Capture { FnRef f }  ->  struct Capture { u8 f }
//   p = &1                     ->  tmp = 1; p = &tmp
//   &derived.#base_empty       ->  (Empty*)&derived
// edge cases:
//   elideRecursivelyEmptyAggregates  ->  also elides aggregates whose complete member tree is empty (required by Metal)
//   ForeignCall and diagnostic source names  ->  unaffected
//   address of an lvalue  ->  takes the space of its storage, rooted there unless the path crosses a stored pointer
@SuppressWarnings(Array("bonsai:duplicate-code"))
case class SourceStorageLegalise(elideRecursivelyEmptyAggregates: Boolean = false) extends ProgramPass
    derives PassArgCodec {

  override def phase: p.Pass.Phase = p.Pass.Phase.PostMono

  override def apply(program: p.Program, log: Log): p.Program = {
    val definitions   = program.defs.map(definition => definition.name -> definition).toMap
    val directlyEmpty = program.defs.collect { case definition if definition.members.isEmpty => definition.name }.toSet
    val empty =
      if (!elideRecursivelyEmptyAggregates) directlyEmpty
      else {
        def containsOnlyEmptyMembers(definition: p.StructDef, known: Set[p.Sym]): Boolean =
          definition.members.forall {
            case p.Named(_, p.Type.Struct(name, _), _) => known(name)
            case _                                     => false
          }

        @annotation.tailrec
        def close(known: Set[p.Sym]): Set[p.Sym] = {
          val refined = known ++ program.defs.filter(containsOnlyEmptyMembers(_, known)).map(_.name)
          if (refined == known) known else close(refined)
        }
        close(directlyEmpty)
      }

    def emptyMember(member: p.Named): Boolean = member.tpe match {
      case p.Type.Struct(name, _) => empty(name)
      case _                      => false
    }

    def selectedType(root: p.Type, steps: List[p.PathStep]): p.Type = pathType(definitions, root, steps)

    def trailingElidedBase(select: p.Term.Select): Option[(List[p.PathStep], p.Type)] = {
      val prefixes = select.steps.zipWithIndex.map((step, i) => select.steps.take(i) -> step)
      val flags = prefixes.map {
        case (prefix, p.PathStep.Field(field)) if field.startsWith(p.Conventions.BaseFieldPrefix) =>
          selectedType(select.root.tpe, prefix :+ p.PathStep.Field(field)) match {
            case p.Type.Struct(name, _) => empty(name)
            case _                      => false
          }
        case _ => false
      }
      val cut = flags.lastIndexWhere(!_)
      Option.when(flags.nonEmpty && flags.last)(
        select.steps.take(cut + 1) -> selectedType(select.root.tpe, select.steps.take(cut + 1))
      )
    }

    def lvalueSpace(select: p.Term.Select, indexed: Boolean): p.Type.Space = {
      val (selected, space) = select.steps
        .foldLeft(select.root.tpe -> (p.Type.Space.Private: p.Type.Space)) {
          case (at, CellPointer.Marker) => at
          case ((current, space), p.PathStep.Field(field)) =>
            val (owner, ownerSpace) = current match {
              case p.Type.Ptr(component, value) => component -> value
              case _                            => current   -> space
            }
            selectedType(owner, List(p.PathStep.Field(field))) -> ownerSpace
          case ((current, space), p.PathStep.Deref | p.PathStep.Index(_) | p.PathStep.IndexDyn(_)) =>
            current match {
              case p.Type.Ptr(component, value)    => component -> value
              case p.Type.Arr(component, _, value) => component -> value
              case _                               => current   -> space
            }
        }
      if (!indexed) space
      else
        selected match {
          case p.Type.Ptr(_, value)                            => value
          case p.Type.Arr(_, _, value) if select.steps.isEmpty => value
          case _                                               => space
        }
    }

    // an lvalue behind a pointer stored past the root lives in that pointer's storage, never in the root's own
    def throughPointer(select: p.Term.Select, indexed: Boolean): Boolean =
      select.steps.nonEmpty && {
        val prefixes = (1 to select.steps.size).map(i => selectedType(select.root.tpe, select.steps.take(i)))
        prefixes.init.exists(_.isPtr) || (indexed && prefixes.last.isPtr)
      }

    def hasStorage(term: p.Term): Boolean = term match {
      case p.Term.Select(_, _, _) | p.Term.StringConst(_) => true
      case _                                              => term.tpe.isPtr || term.tpe.isArr
    }

    def legalise(function: p.Function): p.Function = {
      val fresh                                = StmtBinders.freshNamer(function, "#source_storage_")
      def select(name: p.Named): p.Term.Select = p.Term.Select(name, Nil, name.tpe)

      def lowerExpr(expression: p.Expr): (p.Expr, List[p.Stmt]) = expression match {
        case ref @ p.Expr.RefTo(lhs: p.Term.Select, index, comp, _, region) =>
          val space = lvalueSpace(lhs, index.nonEmpty)
          trailingElidedBase(lhs) match {
            case Some((steps, parentType)) =>
              val parent    = lhs.copy(steps = steps, tpe = parentType)
              val pointer   = p.Type.Ptr(parentType, space)
              val temporary = fresh(pointer)
              (
                p.Expr.Cast(select(temporary), p.Type.Ptr(comp, space)),
                List(p.Stmt.Var(temporary, Some(p.Expr.RefTo(parent, None, parentType, space, region))))
              )
            case None =>
              (
                ref.copy(
                  space = space,
                  region = if (throughPointer(lhs, index.nonEmpty)) region else p.Region.Rooted(lhs.root)
                ),
                Nil
              )
          }
        case ref @ p.Expr.RefTo(lhs = lhs, comp = comp) if !hasStorage(lhs) =>
          val temporary = fresh(comp)
          (
            ref.copy(lhs = select(temporary), space = p.Type.Space.Private, region = p.Region.Rooted(temporary)),
            List(p.Stmt.Var(temporary, Some(p.Expr.Alias(lhs)), isMutable = true))
          )
        case other => (other, Nil)
      }

      def lowerBlock(body: List[p.Stmt]): List[p.Stmt] = body.flatMap {
        case variable @ p.Stmt.Var(_, Some(expression), _) =>
          val (lowered, prefix) = lowerExpr(expression)
          prefix :+ variable.copy(expr = Some(lowered))
        case mutation @ p.Stmt.Mut(_, expression) =>
          val (lowered, prefix) = lowerExpr(expression)
          prefix :+ mutation.copy(expr = lowered)
        case returned @ p.Stmt.Return(value) =>
          val (lowered, prefix) = lowerExpr(value)
          prefix :+ returned.copy(value = lowered)
        case loop @ p.Stmt.While(_, loopBody)        => List(loop.copy(body = lowerBlock(loopBody)))
        case loop @ p.Stmt.ForRange(body = loopBody) => List(loop.copy(body = lowerBlock(loopBody)))
        case branch @ p.Stmt.Cond(_, trueBr, falseBr) =>
          List(branch.copy(trueBr = lowerBlock(trueBr), falseBr = lowerBlock(falseBr)))
        case nested @ (p.Stmt.Annotated(_, _, _) | p.Stmt.Try(_, _, _)) =>
          StmtBinders.lowerNested(lowerBlock(_))(nested)
        case raised @ p.Stmt.Raise(_, _, cleanup) => List(raised.copy(cleanup = lowerBlock(cleanup)))
        case other                                => List(other)
      }

      function.copy(body = lowerBlock(function.body))
    }

    val physicalDefs = program.defs.map { definition =>
      definition.copy(members = definition.members.filterNot(emptyMember(_)).map { member =>
        if (member.tpe.isFnRef) member.copy(tpe = p.Type.IntU8)
        else member
      })
    }
    program.copy(
      entry = program.entry.map(legalise(_)),
      functions = program.functions.map(legalise(_)),
      defs = physicalDefs
    )
  }
}
