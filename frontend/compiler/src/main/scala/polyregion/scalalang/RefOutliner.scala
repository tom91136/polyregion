package polyregion.scalalang

import cats.syntax.all.*
import polyregion.ast.{PolyAST as p, *}

import scala.annotation.tailrec
import scala.util.Try

object RefOutliner {

  // pull all Ident out of Select/Indent or None
  @tailrec private final def idents(using
      q: Quoted
  )(t: q.Term, xs: List[String] = Nil): Option[(q.Ident, List[String])] = t match {
    case q.Select(x, n) => idents(x, n :: xs) // outside first, no need to reverse at the end
    case i @ q.Ident(_) => Some(i, xs)
    case _              => None               // we got a non ref node, give up
  }

  private def isMutableMember(using q: Quoted)(ref: q.Ref): Boolean = ref match {
    case q.Ident(_) =>
      val sym = ref.symbol
      sym.flags.is(q.Flags.Mutable) && sym.owner.isClassDef && !sym.owner.flags.is(q.Flags.Module)
    case _ => false
  }

  private def freeLocals(using q: Quoted)(tree: q.Tree): List[q.Ident] = {
    val declared = q
      .collectTree[q.Symbol](tree) {
        case d: q.Definition => d.symbol :: Nil
        case b: q.Bind       => b.symbol :: Nil
        case _               => Nil
      }
      .toSet
    q.collectTree[q.Ident](tree) {
      case i @ q.Ident(_) =>
        val sym = i.symbol
        Option.when(!declared(sym) && !sym.maybeOwner.isClassDef && !sym.flags.is(q.Flags.Module))(i).toList
      case _ => Nil
    }
  }

  private def defsOf(using q: Quoted)(refs: List[q.Ident]): List[q.DefDef] =
    refs.map(_.symbol).filter(_.isDefDef).map(_.tree).collect { case d: q.DefDef => d }

  def localCallees(using q: Quoted)(tree: q.Tree): List[q.DefDef] = defsOf(freeLocals(tree))

  def enclosingRefs(using q: Quoted)(defs: List[q.DefDef]): List[q.Ident] = {
    @tailrec def visit(pending: List[q.DefDef], seen: Set[q.Symbol], acc: Vector[q.Ident]): List[q.Ident] =
      pending match {
        case Nil                                  => acc.toList
        case d :: rest if seen.contains(d.symbol) => visit(rest, seen, acc)
        case d :: rest =>
          val free = freeLocals(d)
          visit(defsOf(free) ::: rest, seen + d.symbol, acc ++ free.filter(_.symbol.isValDef))
      }
    visit(defs, Set.empty, Vector.empty)
  }

  def outline(using
      q: Quoted
  )(sink: Log, term: q.Term, reached: List[q.Ref] = Nil) //
      : Result[(List[(q.Ident, q.Ref, q.Retyped)], q.ClsWitnesses)] = for {

    log <- sink.subLog("Outline").success

    localDefs = q.collectTree(term) {
      case b: q.ValDef => b :: Nil
      case _           => Nil
    }
    localDefTable = localDefs.map(_.symbol).toSet

    _ = log.info("Local ValDefs", localDefs.map(_.toString)*)

    foreignRefs = q.collectTree[q.Ref](term) {
      // case ref: q.Ref if !ref.symbol.maybeOwner.flags.is(q.Flags.Macro) => ref :: Nil
      case ref: q.Ref if !localDefTable.contains(ref.symbol) => ref :: Nil
      case _                                                 => Nil
    }

    // Drop anything that isn't a val ref and resolve root ident.
    normalisedForeignValRefs = (for {
      s <- foreignRefs ::: reached // .distinctBy(_.symbol)
      sym   = s.symbol
      flags = sym.flags
      if !flags.is(q.Flags.Module) && (
        sym.isValDef ||
          (sym.isDefDef && flags.is(q.Flags.FieldAccessor))
      )
      if !isMutableMember(s)

      (root, path) <- idents(s) // s === root.$path

      // The entire path is not foreign if the root is not foreign.
      if !localDefTable.contains(root.symbol)
      // if !root.symbol.maybeOwner.flags.is(q.Flags.Macro)

    } yield (root, ("this" :: path).toVector, s)).distinctBy(_._3.symbol).sortBy(_._2.length)

    // remove refs if already covered by the same root
    sharedValRefs = normalisedForeignValRefs
      .foldLeft(Vector.empty[(q.Ident, Vector[String], q.Ref)]) {
        case (acc, x @ (_, _, q.Ident(_))) => acc :+ x
        case (acc, x @ (root, path, s @ q.Select(_, _))) =>
          if (s.symbol.flags.is(q.Flags.Mutable)) acc
          else {
            if (acc.exists((root0, path0, _) => root.symbol == root0.symbol && path.startsWith(path0))) acc
            else acc :+ x
          }
        case (_, (_, _, r)) =>
          // not recoverable, the API shape is different
          q.report.errorAndAbort("Unexpected val (reference) kind while outlining", r.asExpr)
      }
      .map((root, _, ref) => (root, ref))

    // final vals in stdlib  :  Flags.{FieldAccessor, Final, Method, StableRealizable}
    // free methods          :  Flags.{Method}
    // free vals             :  Flags.{}

    _ = log.info(
      "Foreign Refs",
      foreignRefs.map { x =>
        val sym = x.symbol
        s"${x.show}(symbol=$sym, owner=${Try(sym.owner)}) ~> $x, tpe=${x.tpe.widenTermRefByName.show}"
      }*
    )
    _ = log.info(
      "Normalised",
      normalisedForeignValRefs
        .distinctBy(_._3.symbol)
        .map((root, path, x) => s"${x.show}(symbol=${x.symbol}, root=$root, path=${path.mkString(".")})")*
    )
    _ = log.info(
      "Root collapsed",
      sharedValRefs.map { (root, x) =>
        val sym = x.symbol
        s"${x.show}(symbol=$sym, owner=${sym.owner}, root=$root)"
      }*
    )
//    _ = println(log.render().mkString("\n"))
//
//    _ = ???

    // Set[(q.Ident, q.Ref, Option[p.Expr])]

    (typedRefs, wit) <- sharedValRefs.foldMapM { (root, i: q.Ref) =>
      Retyper.typer0(i.tpe).map { case (t, wit) =>
        ((root, i, Retyper.callableVar(i.symbol).fold(t)(callable => (None, callable))) :: Nil, wit)
      }
    }

    uniqueTypedRefs = typedRefs.distinctBy { case (root, ref, _) => root.symbol -> ref.symbol }

    // (typedRefs, c) <- sharedValRefs.foldLeftM((Vector.empty[(q.Ident, q.Ref, q.Reference)], c)) {
    //   case ((xs, c), (root, i @ q.Ident(_))) =>
    //     c.typer(i.tpe).map {
    //       case (Some(x), tpe, c) => (xs :+ (root, i, q.Reference(x, tpe)), c)
    //       case (None, tpe, c)    => (xs :+ (root, i, q.Reference(i.name, tpe)), c)
    //     }
    //   case ((xs, c), (root, s @ q.Select(term, name))) =>
    //     c.typer(s.tpe).map {
    //       case (Some(x), tpe, c) => (xs :+ (root, s, q.Reference(x, tpe)), c)
    //       case (None, tpe, c) => (xs :+ (root, s, q.Reference("_ref_" + name + "_" + s.pos.startLine + "_", tpe)), c)
    //     }
    //   case (_, r) => s"Unexpected val (${r}) kind while outlining".fail
    // }

    // remove anything we can't use, like ClassTag
    filteredTypedRefs = uniqueTypedRefs.filter {
      // case (_, _, _, q.ErasedClsTpe(Symbols.ClassTag,_, q.ClassKind.Class, Nil)) => false
      case (_, _, _ -> p.Type.Struct(Symbols.ClassTag, p.Type.Var(_, _) :: Nil)) => false
      case _                                                                     => true
    }

    _ = log.info(
      "Typed",
      filteredTypedRefs.map { case (root, ref, value -> tpe) =>
        val sym = ref.symbol
        s"${ref.show}(symbol=$sym, owner=${sym.owner}, root=$root${
            if (root == ref) ";self"
            else ""
          }) : $tpe = $value"
      }*
    )

  } yield (filteredTypedRefs, wit)
}
