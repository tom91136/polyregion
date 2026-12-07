package polyregion.ast.pass

import scala.collection.mutable

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*
import polyregion.ast.pass.TypeOps.sameType

abstract class FnInliner(selective: Boolean, prefix: String) extends ProgramPass {

  private type OverloadLut = Map[(p.Sym, Int), List[p.Function]]

  private def callParamTypes(f: p.Function): List[p.Type] = f.decl.callParams.map(_.named.tpe)

  private def takesCallable(f: p.Function): Boolean =
    f.decl.flatParams.map(_.named.tpe).exists {
      case p.Type.FnRef(_) | p.Type.Ptr(p.Type.FnRef(_), _) => true
      case _                                                => false
    }

  private def mutatedRoots(f: p.Function): Set[p.Named] =
    f.collectWhere[p.Stmt] { case p.Stmt.Mut(p.Term.Select(root, _, _), _) => root }.toSet

  private def writesCapture(f: p.Function): Boolean = {
    val mutated = mutatedRoots(f)
    f.termCaptures.exists(arg => mutated(arg.named))
  }

  private def requiresInline(f: p.Function): Boolean = takesCallable(f) || writesCapture(f)

  private def receiverTypeArgs(ivk: p.Expr.Invoke): List[p.Type] = ivk.receiver.toList.flatMap(_.tpe match {
    case p.Type.Struct(_, args)                => args
    case p.Type.Ptr(p.Type.Struct(_, args), _) => args
    case _                                     => Nil
  })

  private def appliedTypeArgs(ivk: p.Expr.Invoke, expected: Int): List[p.Type] = {
    val combined = receiverTypeArgs(ivk) ++ ivk.tpeArgs
    if (ivk.tpeArgs.size == expected) ivk.tpeArgs
    else if (combined.size == expected) combined
    else ivk.tpeArgs
  }

  private val ExecBinderPrefix = "#fn_inline_exec#"

  private def substTerms(tree: p.Function, table: Map[p.Named, p.Term]): p.Function =
    tree.modifyAll[p.Term] {
      case p.Term.Select(root, steps, tpe) =>
        table.get(root) match {
          case Some(p.Term.Select(rRoot, rSteps, _)) => p.Term.Select(rRoot, rSteps ::: steps, tpe)
          case Some(other) if steps.isEmpty          => other
          case Some(_)                               => p.Term.Select(root, steps, tpe)
          case None                                  => p.Term.Select(root, steps, tpe)
        }
      case x => x
    }

  private val exceptionSuffixes = List(p.Conventions.ExceptionWhatSuffix, p.Conventions.ExceptionCodeSuffix)

  private def renameAll(f: p.Function, ctr: java.util.concurrent.atomic.AtomicLong): p.Function = {
    val id      = ctr.incrementAndGet()
    val renamed = mutable.HashMap.empty[String, String]
    def semantic(n: p.Named) =
      n.symbol == p.Conventions.ExceptionValue || n.symbol == p.Conventions.ExceptionWhat ||
        n.symbol == p.Conventions.ExceptionCode
    def renameSymbol(symbol: String): String =
      exceptionSuffixes.find(symbol.endsWith(_)) match {
        case Some(suffix) => renameSymbol(symbol.dropRight(suffix.length)) + suffix
        case None         => renamed.getOrElseUpdate(symbol, s"$prefix${id}_${renamed.size}")
      }
    def rename(n: p.Named) =
      if (semantic(n)) n
      else n.copy(symbol = renameSymbol(n.symbol))
    val captureNames = f.moduleCaptures.map(_.named).toSet
    val body = f.body
      .modifyAll[p.Term] {
        case s @ p.Term.Select(root, _, _) if captureNames.contains(root) => s
        case s @ p.Term.Select(root, _, _) if semantic(root)              => s
        case p.Term.Select(root, steps, tpe)                              => p.Term.Select(rename(root), steps, tpe)
        case x                                                            => x
      }
      .modifyAll[p.Stmt](StmtBinders.renameBinders(rename(_))(_))
    p.Function(
      f.decl.copy(
        receiver = f.receiver.map(arg => arg.copy(rename(arg.named))),
        args = f.args.map(arg => arg.copy(rename(arg.named))),
        termCaptures = f.termCaptures.map(arg => arg.copy(rename(arg.named)))
      ),
      body,
      f.visibility,
      f.fpMode,
      f.convention
    )
  }

  private def inlineOne(
      ivk: p.Expr.Invoke,
      f: p.Function,
      ctr: java.util.concurrent.atomic.AtomicLong
  ): (p.Expr, List[p.Stmt], List[p.Arg]) = {

    val concreteTpeArgs = appliedTypeArgs(ivk, f.tpeVars.size)

    val table = f.tpeVars.map(_.name).zip(concreteTpeArgs).toMap

    val typed =
      if (table.isEmpty) f
      else
        f
          .modifyAll[p.Type](Binders.protectExec(ExecBinderPrefix)(_))
          .modifyAll[p.Type](_.mapLeaf {
            case p.Type.Var(name, _) if table.contains(name) => table(name)
            case x                                           => x
          })
          .modifyAll[p.Type](Binders.unprotectExec(ExecBinderPrefix)(_))
    val renamed = renameAll(typed, ctr)

    // ivk.args is the flattened (moduleCaptures ::: termCaptures ::: args) per Compiler.patchIvk.
    val targetNames  = renamed.decl.invokeParams.map(_.named)
    val replacements = ivk.receiver.toList ++ ivk.args
    val parameters = targetNames.zip(replacements).map { case (name, value) =>
      val conformed = (name.tpe, value) match {
        // A null pointer is valid in every address space. Calls can acquire a
        // more precise formal space during package specialisation, so carry
        // that space into the inlined binding instead of retaining the generic
        // null type from the original call site.
        case (p.Type.Ptr(comp, space), p.Term.NullPtrConst(_, _, region)) =>
          p.Term.NullPtrConst(comp, space, region)
        case _ => value
      }
      name -> conformed
    }
    val sharedReceivers = (renamed.decl.receiver.map(_.named), ivk.receiver) match {
      case (Some(named), Some(p.Term.Select(_, _, _))) if named.tpe.isStruct =>
        Set(named)
      case _ => Set.empty[p.Named]
    }
    val termCaptureNames   = renamed.termCaptures.map(_.named).toSet
    val (captures, others) = parameters.partition((name, _) => termCaptureNames(name))
    val captureTargets     = captures.collect { case (name, target: p.Term.Select) => name -> target }.toMap
    val sharedCaptures     = captureTargets.keySet
    val capturedRoots      = captureTargets.values.map(_.root).toSet
    val replaced = renamed.collectWhere[p.Stmt] {
      case p.Stmt.Mut(p.Term.Select(root, steps, _), _) if captureTargets.contains(root) =>
        val target = captureTargets(root)
        target.root -> (target.steps ::: steps)
    }
    val snapshots = others.collect {
      case (name, value @ p.Term.Select(root, steps, _))
          if replaced.exists((to, path) => to == root && steps.startsWith(path)) ||
            (value.tpe.isNumeric && capturedRoots(root)) =>
        name
    }.toSet
    val mutableParameters    = mutatedRoots(renamed) -- sharedReceivers -- sharedCaptures ++ snapshots
    val moduleCaptureNames   = renamed.moduleCaptures.map(_.named).toSet
    val mutableLocalsBuilder = List.newBuilder[(p.Named, (p.Named, p.Stmt.Var))]
    parameters.foreach { (name, value) =>
      if (mutableParameters.contains(name)) {
        val local =
          if (moduleCaptureNames(name)) p.Named(s"$prefix${ctr.incrementAndGet()}_${name.symbol}", name.tpe)
          else name
        mutableLocalsBuilder += name -> (local, p.Stmt.Var(local, Some(p.Expr.Alias(value)), isMutable = true))
      }
    }
    val mutableLocals = mutableLocalsBuilder.result()
    val bindings      = mutableLocals.map(_._2._2)
    val substTable = parameters.filterNot((name, _) => mutableParameters.contains(name)).toMap ++
      mutableLocals.map { case (original, (local, _)) => original -> p.Term.Select(local, Nil, local.tpe) }
    val substituted = substTerms(renamed, substTable)

    // rebindReturn turns each `return` into a phi store but cannot model early exit; sink the
    // fall-through after a returning branch into the sibling branch so the returns become mutually
    // exclusive (else an unconditional tail return clobbers the phi set in a conditional branch)
    val sunk         = substituted.copy(body = sinkAfterReturn(bindings ::: substituted.body))
    val returnExprs  = sunk.collectWhere[p.Stmt] { case p.Stmt.Return(e) => e }
    val directReturn = sunk.body.collectFirst { case p.Stmt.Return(e) => e }

    returnExprs match {
      case Nil =>
        throw AssertionError(s"no return in function ${f.signature}")
      case expr :: Nil if directReturn.contains(expr) && !ReturnUnwind.needsUnwind(sunk.body) =>
        val noReturnBody = sunk.body.flatMap(stripReturn(_))
        (expr, noReturnBody, renamed.moduleCaptures)
      case _ =>
        val phiName                  = p.Named(s"${prefix}phi_${ctr.incrementAndGet()}", ivk.tpe)
        val phiSelect: p.Term.Select = p.Term.Select(phiName, Nil, ivk.tpe)
        val phiDecl                  = p.Stmt.Var(phiName, None, isMutable = true)
        if (ReturnUnwind.needsUnwind(sunk.body)) {
          val flagName                = p.Named(s"${prefix}exit_${ctr.incrementAndGet()}", p.Type.Bool1)
          val flagTerm: p.Term.Select = p.Term.Select(flagName, Nil, p.Type.Bool1)
          val flagDecl = p.Stmt.Var(flagName, Some(p.Expr.Alias(p.Term.Bool1Const(false))), isMutable = true)
          val unwound = ReturnUnwind(
            sunk.body,
            flagTerm,
            e => List(p.Stmt.Mut(phiSelect, e)),
            () => p.Named(s"${prefix}pending_${ctr.incrementAndGet()}", p.Type.Bool1)
          )
          (p.Expr.Alias(phiSelect), phiDecl :: flagDecl :: unwound, renamed.moduleCaptures)
        } else {
          val rebound = sunk.body.map(rebindReturn(phiSelect)(_))
          (p.Expr.Alias(phiSelect), phiDecl :: rebound, renamed.moduleCaptures)
        }
    }
  }

  private def alwaysReturns(stmts: List[p.Stmt]): Boolean = stmts.lastOption match {
    case Some(p.Stmt.Return(_))                            => true
    case Some(p.Stmt.Cond(p.Term.Bool1Const(true), t, _))  => alwaysReturns(t)
    case Some(p.Stmt.Cond(p.Term.Bool1Const(false), _, f)) => alwaysReturns(f)
    case Some(p.Stmt.Cond(_, t, f))                        => alwaysReturns(t) && alwaysReturns(f)
    case Some(p.Stmt.Annotated(s, _, _))                   => alwaysReturns(List(s))
    case _                                                 => false
  }

  private def sinkAfterReturn(stmts: List[p.Stmt]): List[p.Stmt] = stmts match {
    case Nil                     => Nil
    case (r: p.Stmt.Return) :: _ => List(r)
    case p.Stmt.Cond(c @ p.Term.Bool1Const(true), t, _) :: rest =>
      List(p.Stmt.Cond(c, sinkAfterReturn(t ::: rest), Nil))
    case p.Stmt.Cond(c @ p.Term.Bool1Const(false), _, f) :: rest =>
      List(p.Stmt.Cond(c, Nil, sinkAfterReturn(f ::: rest)))
    case p.Stmt.Cond(c, t, f) :: rest =>
      val t2 = sinkAfterReturn(t)
      val f2 = sinkAfterReturn(f)
      (alwaysReturns(t2), alwaysReturns(f2)) match {
        case (true, true)                   => List(p.Stmt.Cond(c, t2, f2)) // rest unreachable
        case (true, false) if rest.nonEmpty => List(p.Stmt.Cond(c, t2, sinkAfterReturn(f2 ::: rest)))
        case (false, true) if rest.nonEmpty => List(p.Stmt.Cond(c, sinkAfterReturn(t2 ::: rest), f2))
        case _                              => p.Stmt.Cond(c, t2, f2) :: sinkAfterReturn(rest)
      }
    case p.Stmt.Annotated(inner, pos, comment) :: rest =>
      val head = sinkAfterReturn(List(inner)).map(p.Stmt.Annotated(_, pos, comment))
      if (alwaysReturns(List(inner))) head else head ::: sinkAfterReturn(rest)
    case (t: p.Stmt.Try) :: rest => t.mapBlocks(sinkAfterReturn(_)) :: sinkAfterReturn(rest)
    case other :: rest           => other :: sinkAfterReturn(rest)
  }

  private def stripReturn(s: p.Stmt): List[p.Stmt] = s match {
    case p.Stmt.Return(_)     => Nil
    case p.Stmt.Cond(c, t, f) => p.Stmt.Cond(c, t.flatMap(stripReturn(_)), f.flatMap(stripReturn(_))) :: Nil
    case p.Stmt.While(c, b)   => p.Stmt.While(c, b.flatMap(stripReturn(_))) :: Nil
    case p.Stmt.ForRange(i, lb, ub, st, b) => p.Stmt.ForRange(i, lb, ub, st, b.flatMap(stripReturn(_))) :: Nil
    case t: p.Stmt.Try                     => t.mapBlocks(_.flatMap(stripReturn(_))) :: Nil
    case p.Stmt.Annotated(inner, pos, c)   => stripReturn(inner).map(p.Stmt.Annotated(_, pos, c))
    case other                             => other :: Nil
  }

  private def rebindReturn(phi: p.Term.Select)(s: p.Stmt): p.Stmt = s match {
    case p.Stmt.Return(e)                  => p.Stmt.Mut(phi, e)
    case p.Stmt.Cond(c, t, f)              => p.Stmt.Cond(c, t.map(rebindReturn(phi)(_)), f.map(rebindReturn(phi)(_)))
    case p.Stmt.While(c, b)                => p.Stmt.While(c, b.map(rebindReturn(phi)(_)))
    case p.Stmt.ForRange(i, lb, ub, st, b) => p.Stmt.ForRange(i, lb, ub, st, b.map(rebindReturn(phi)(_)))
    case t: p.Stmt.Try                     => t.mapBlocks(_.map(rebindReturn(phi)(_)))
    case p.Stmt.Annotated(inner, pos, c)   => p.Stmt.Annotated(rebindReturn(phi)(inner), pos, c)
    case other                             => other
  }

  private def matchingOverloads(ivk: p.Expr.Invoke, overloads: OverloadLut): List[p.Function] = {
    def argumentMatches(expected: p.Type, actual: p.Term, allowErasedCallable: Boolean): Boolean = actual match {
      case p.Term.NullPtrConst(comp, _, _) =>
        expected match {
          case p.Type.Ptr(expectedComp, _) => sameType(expectedComp, comp)
          case _                           => false
        }
      case _ =>
        sameType(expected, actual.tpe) ||
        (allowErasedCallable && expected.isPtr && (expected match {
          case p.Type.Ptr(p.Type.Nothing, _) => actual.tpe.isFnRef
          case _                             => false
        }))
    }
    val candidates = overloads.getOrElse((ivk.calleeName, ivk.args.size), Nil)
    def matching(allowErasedCallable: Boolean) = candidates.filter { f =>
      val varToTpeLut = f.tpeVars.map(_.name).zip(appliedTypeArgs(ivk, f.tpeVars.size)).toMap
      val sig =
        if (varToTpeLut.isEmpty) f.signature
        else
          f.signature
            .modifyAll[p.Type](Binders.protectExec(ExecBinderPrefix)(_))
            .modifyAll[p.Type](_.mapLeaf {
              case v @ p.Type.Var(n, _) => varToTpeLut.getOrElse(n, v)
              case x                    => x
            })
            .modifyAll[p.Type](Binders.unprotectExec(ExecBinderPrefix)(_))
      val flatSigParams = sig.callParams
      sig.receiver.size == ivk.receiver.size &&
      sig.receiver
        .zip(ivk.receiver)
        .forall((expected, actual) => argumentMatches(expected, actual, allowErasedCallable = false)) &&
      flatSigParams
        .zip(ivk.args)
        .forall((expected, actual) => argumentMatches(expected, actual, allowErasedCallable)) &&
      sameType(sig.rtn, ivk.rtn)
    }
    val exact = matching(allowErasedCallable = false)
    if (exact.nonEmpty) exact else matching(allowErasedCallable = true)
  }

  private def resolveOverload(ivk: p.Expr.Invoke, overloads: OverloadLut): p.Function =
    matchingOverloads(ivk, overloads) match {
      case f :: Nil => f
      case Nil =>
        val candidates = overloads.getOrElse((ivk.calleeName, ivk.args.size), Nil)
        throw IllegalStateException(
          s"FnInline: no matching overload for ${ivk.repr}; candidates were ${candidates.map(_.repr).mkString("; ")}"
        )
      case xs =>
        throw IllegalStateException(
          s"FnInline: ambiguous overloads for ${ivk.repr}: ${xs.map(_.repr).mkString("; ")}"
        )
    }

  private def inlines(ivk: p.Expr.Invoke, overloads: OverloadLut): Boolean =
    !selective || matchingOverloads(ivk, overloads).nonEmpty

  private def inlineExpr(
      expr: p.Expr,
      overloads: OverloadLut,
      ctr: java.util.concurrent.atomic.AtomicLong,
      active: List[String]
  ): (p.Expr, List[p.Stmt], List[p.Arg]) =
    expr match {
      case ivk: p.Expr.Invoke if inlines(ivk, overloads) =>
        val callee    = resolveOverload(ivk, overloads)
        val calleeKey = callee.signatureKey
        if (active.contains(calleeKey))
          throw IllegalStateException(
            s"FnInline: recursive call cycle is unsupported: ${(calleeKey :: active).reverse.mkString(" -> ")}"
          )
        val nestedActive                     = calleeKey :: active
        val (resultExpr, inlineStmts, caps)  = inlineOne(ivk, callee, ctr)
        val (rewrittenStmts, nestedCaps)     = inlineBlock(inlineStmts, overloads, ctr, nestedActive)
        val (finalExpr, tailStmts, tailCaps) = inlineExpr(resultExpr, overloads, ctr, nestedActive)
        (finalExpr, rewrittenStmts ::: tailStmts, caps ++ nestedCaps ++ tailCaps)
      case _ => (expr, Nil, Nil)
    }

  private def inlineBlock(
      statements: List[p.Stmt],
      overloads: OverloadLut,
      ctr: java.util.concurrent.atomic.AtomicLong,
      active: List[String]
  ): (List[p.Stmt], List[p.Arg]) = {
    val rewritten = List.newBuilder[p.Stmt]
    val captures  = List.newBuilder[p.Arg]
    statements.foreach { statement =>
      val (nextStatements, nextCaptures) = inlineStmt(statement, overloads, ctr, active)
      rewritten ++= nextStatements
      captures ++= nextCaptures
    }
    (rewritten.result(), captures.result())
  }

  private def inlineStmt(
      stmt: p.Stmt,
      overloads: OverloadLut,
      ctr: java.util.concurrent.atomic.AtomicLong,
      active: List[String]
  ): (List[p.Stmt], List[p.Arg]) = stmt match {
    case p.Stmt.Var(n, Some(e), mut) =>
      val (newE, prepend, caps) = inlineExpr(e, overloads, ctr, active)
      (prepend :+ p.Stmt.Var(n, Some(newE), mut), caps)
    case p.Stmt.Var(_, None, _) => (List(stmt), Nil)
    case p.Stmt.Mut(name, e) =>
      val (newE, prepend, caps) = inlineExpr(e, overloads, ctr, active)
      (prepend :+ p.Stmt.Mut(name, newE), caps)
    case p.Stmt.Update(_, _, _) => (List(stmt), Nil)
    case p.Stmt.Return(e) =>
      val (newE, prepend, caps) = inlineExpr(e, overloads, ctr, active)
      (prepend :+ p.Stmt.Return(newE), caps)
    case p.Stmt.While(cond, body) =>
      val (newBody, caps) = inlineBlock(body, overloads, ctr, active)
      (List(p.Stmt.While(cond, newBody)), caps)
    case p.Stmt.Cond(cond, t, e) =>
      val (newT, capsT) = inlineBlock(t, overloads, ctr, active)
      val (newE, capsE) = inlineBlock(e, overloads, ctr, active)
      (List(p.Stmt.Cond(cond, newT, newE)), capsT ++ capsE)
    case p.Stmt.ForRange(i, lb, ub, step, body) =>
      val (newBody, caps) = inlineBlock(body, overloads, ctr, active)
      (List(p.Stmt.ForRange(i, lb, ub, step, newBody)), caps)
    case p.Stmt.Try(body, handlers, fin) =>
      val (newBody, capsB) = inlineBlock(body, overloads, ctr, active)
      val newHandlers      = List.newBuilder[p.Handler]
      val handlerCaptures  = List.newBuilder[p.Arg]
      handlers.foreach { handler =>
        val (handlerBody, captures) = inlineBlock(handler.body, overloads, ctr, active)
        newHandlers += handler.copy(body = handlerBody)
        handlerCaptures ++= captures
      }
      val (newFin, capsF) = inlineBlock(fin, overloads, ctr, active)
      (List(p.Stmt.Try(newBody, newHandlers.result(), newFin)), capsB ++ handlerCaptures.result() ++ capsF)
    case p.Stmt.Raise(value, exceptionKind, cleanup) =>
      val (newCleanup, caps) = inlineBlock(cleanup, overloads, ctr, active)
      (List(p.Stmt.Raise(value, exceptionKind, newCleanup)), caps)
    case p.Stmt.Annotated(inner, pos, c) =>
      val (rewritten, caps) = inlineStmt(inner, overloads, ctr, active)
      (rewritten.map(p.Stmt.Annotated(_, pos, c)), caps)
    case _ => (List(stmt), Nil)
  }

  private val InlineId = s"""${java.util.regex.Pattern.quote(prefix)}(?:phi_|exit_|pending_)?(\\d+)""".r.unanchored

  private def highestInlineId(program: p.Program): Long =
    (program.entry.toList ::: program.functions)
      .flatMap(f =>
        f.collectWhere[p.Stmt] {
          case p.Stmt.Var(named, _, _)                => named.symbol
          case p.Stmt.ForRange(induction = induction) => induction.symbol
        }.collect { case InlineId(id) => id.toLong }
      )
      .maxOption
      .getOrElse(0L)

  override def apply(program: p.Program, log: Log): p.Program = {
    // per-run counter: names from repeated inlinings stay unique within one program, and the numbering
    // is independent of process compile order (the names embed into emitted kernel images)
    val ctr       = java.util.concurrent.atomic.AtomicLong(highestInlineId(program))
    val distinct  = program.functions.distinct
    val inlinable = if (selective) distinct.filter(requiresInline(_)) else distinct
    val overloads = inlinable.groupBy(f => (f.name, callParamTypes(f).size))
    val source    = program.entry.getOrElse(throw IllegalArgumentException("FnInline requires a program entry"))

    def inlineToFixedPoint(source: p.Function): p.Function = {
      val (n, f) = doUntilNotEq(source, limit = 10) { (_, f) =>
        val (stmts, moduleCaptures) = inlineBlock(f.body, overloads, ctr, Nil)
        f.copy(
          decl = f.decl.copy(moduleCaptures = (f.moduleCaptures ++ moduleCaptures).distinct),
          body = stmts
        )
      }
      val remaining = f.collectWhere[p.Expr] {
        case ivk: p.Expr.Invoke if inlines(ivk, overloads) => ivk
      }
      if (remaining.nonEmpty)
        throw IllegalStateException(
          s"FnInline did not converge after $n iteration(s); remaining calls: ${remaining.map(_.calleeName.repr).distinct.mkString(", ")}"
        )
      log.info(s"converged in $n iteration(s)")
      f
    }

    val entry = inlineToFixedPoint(source)
    if (selective) {
      val functions = distinct.filterNot(requiresInline(_)).map(inlineToFixedPoint(_))
      val inlined   = program.copy(entry = Some(entry), functions = functions)
      if (functions.exists(requiresInline(_))) apply(inlined, log) else inlined
    } else program.copy(entry = Some(entry), functions = Nil)
  }

}
