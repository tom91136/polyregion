package polyregion.javalang

import cats.syntax.all.*
import com.sun.source.tree.*
import polyregion.ast.{PolyAST as p, *}

import scala.annotation.tailrec
import scala.jdk.CollectionConverters.*

private object TreeStatements {

  import TreeClosures.*
  import TreeExpressions.*
  import TreeScope.*
  import TreeSymbols.*
  import TreeTerms.*

  def mapStmts(scope: Scope, stmts: List[StatementTree]): Lower[Scope] =
    stmts.foldLeft(Lower.pure(scope))((acc, st) =>
      acc.flatMap { s =>
        listen(mapStmt(s, st)).map((found, next) => next.copy(known = s.known |+| found))
      }
    )

  private def leaveBy(flag: p.Term.Select): Lower[Unit] =
    emitAll(List(p.Stmt.Mut(flag, p.Expr.Alias(p.Term.Bool1Const(true))), p.Stmt.Break))

  def mapStmt(scope: Scope, t: StatementTree): Lower[Scope] = t match {
    case b: BlockTree => mapStmts(scope, b.getStatements.asScala.toList)
    case v: VariableTree if Option(v.getInitializer).exists(isClosureTree(scope, _)) =>
      closureOf(scope, v.getInitializer).get.map { c =>
        scope.copy(closures = scope.closures.updated(declOf(v), c))
      }
    case v: VariableTree =>
      for {
        declared <- JavaTyper.typer(jcType(v)).lower
        lowered <- Option(v.getInitializer) match {
          case Some(init) =>
            listen(mapTerm(scope, init)).map((found, e) => (found, Some(e)))
          case None => Lower.pure((Findings.empty, Option.empty[p.Term]))
        }
        (initFound, value) = lowered
        // a local declared at a supertype but built with new keeps the concrete type, widening drops its fields
        tpe = (declared, value.map(_.tpe)) match {
          case (p.Type.Struct(_, _), Some(actual @ p.Type.Struct(_, _))) => actual
          case (p.Type.Struct(name, _), Some(actual @ p.Type.Ptr(p.Type.Struct(pointee, _), _))) if pointee == name =>
            actual
          case _ => declared
        }
        named = p.Named(scope.uniqueName(v.getName.toString), tpe)
        init <- value.traverse(t => coerce(scope, t, tpe).map(c => p.Expr.Alias(c)))
        // aliasing keeps the length: enhanced-for binds the subject to a local before measuring it
        aliased = Option(v.getInitializer).flatMap(symOf(_))
        _ <- emit(p.Stmt.Var(named, init, isMutable = true))
      } yield {
        val arrayLength = aliased
          .flatMap(scope.arrayLengths.get(_))
          .orElse(Option(v.getInitializer).map(unparenthesised(_)).flatMap(initFound.newArrayLengths.get(_)))
        val rowLength = aliased
          .flatMap(scope.rowLengths.get(_))
          .orElse(Option(v.getInitializer).map(unparenthesised(_)).flatMap(initFound.newRowLengths.get(_)))
        scope.copy(
          locals = scope.locals.updated(declOf(v), named),
          arrayLengths = arrayLength.fold(scope.arrayLengths)(scope.arrayLengths.updated(declOf(v), _)),
          rowLengths = rowLength.fold(scope.rowLengths)(scope.rowLengths.updated(declOf(v), _)),
          paramOf = aliased.flatMap(scope.paramOf.get(_)).fold(scope.paramOf)(i => scope.paramOf.updated(declOf(v), i))
        )
      }
    case e: ExpressionStatementTree => mapExpr(scope, e.getExpression).map(_ => scope)
    case i: IfTree =>
      for {
        cond           <- mapTerm(scope, i.getCondition)
        (thenStmts, _) <- nested(mapStmt(scope, i.getThenStatement).void)
        (elseStmts, _) <- nested(Option(i.getElseStatement).fold(Lower.pure(()))(mapStmt(scope, _).void))
        _              <- emit(p.Stmt.Cond(cond, thenStmts, elseStmts))
      } yield scope
    case w: WhileLoopTree => emitWhile(scope, Option(w.getCondition), List(w.getStatement), Nil).map(_ => scope)
    case f: ForLoopTree =>
      for {
        inner <- mapStmts(scope, f.getInitializer.asScala.toList)
        _     <- emitWhile(inner, Option(f.getCondition), List(f.getStatement), f.getUpdate.asScala.toList)
      } yield scope
    case l: LabeledStatementTree => emitLabelled(scope, l).map(_ => scope)
    case d: DoWhileLoopTree      => emitDoWhile(scope, d).map(_ => scope)
    case s: SwitchTree           => emitSwitch(scope, s).map(_ => scope)
    case b: BreakTree =>
      Option(b.getLabel).map(_.toString) match {
        case Some(name) =>
          scope
            .labelled(name)
            .failIfEmpty(s"`break $name` has no enclosing statement labelled `$name`")
            .lower
            .flatMap(l => leaveBy(l.brk).as(scope))
        case None =>
          scope.enclosingLoop
            .flatMap(_.viaLabel)
            .fold(emit(p.Stmt.Break))(l => leaveBy(l.brk))
            .as(scope)
      }
    case c: ContinueTree =>
      Option(c.getLabel).map(_.toString) match {
        case Some(name) =>
          scope
            .labelled(name)
            .failIfEmpty(s"`continue $name` has no enclosing loop labelled `$name`")
            .lower
            .flatMap(l => leaveBy(l.cnt).as(scope))
        case None =>
          scope.enclosingLoop.failIfEmpty("`continue` outside of a loop").lower.flatMap {
            case LoopCtx(_, _, Some(l)) =>
              leaveBy(l.cnt).as(scope)
            case ctx =>
              lowerEach(ctx.update)(st => mapStmt(scope, st).void).flatMap { _ =>
                emitAll(ctx.reeval) *> emit(p.Stmt.Cont).as(scope)
              }
          }
      }
    case r: ReturnTree =>
      Option(r.getExpression) match {
        case None =>
          emit(p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))).as(scope)
        case Some(e) =>
          for {
            coerced <- mapTermAs(scope, e, scope.rtnType)
            _       <- emit(p.Stmt.Return(p.Expr.Alias(coerced)))
          } yield scope
      }
    case y: YieldTree =>
      scope.enclosingYield.failIfEmpty("`yield` outside of a switch expression").lower.flatMap { (target, depth) =>
        if (scope.loopDepth != depth)
          "Unsupported `yield` from inside a loop in a switch expression case".fail.lower
        else
          for {
            coerced <- mapTermAs(scope, y.getValue, target.tpe)
            _       <- emit(p.Stmt.Mut(target, p.Expr.Alias(coerced)))
            _       <- emit(p.Stmt.Break)
          } yield scope
      }
    case _: EmptyStatementTree => Lower.pure(scope)
    case t: TryTree =>
      if (t.getCatches.isEmpty) "Unsupported `finally`; PolyRegion kernels cannot unwind".fail.lower
      else "Unsupported `try`/`catch`; PolyRegion kernels cannot throw".fail.lower
    // the one throw a kernel answers: Lower rewrites `assert` into a throw guarded by $assertionsDisabled
    case t: ThrowTree =>
      t.getExpression match {
        case nc: NewClassTree if isAssertionErrorTpe(jcType(nc)) =>
          for {
            message <- assertMessage(nc).lower
            _ <- bind(
              scope,
              p.Expr.SpecOp(
                p.Spec.Assert(p.Term.IntU32Const(p.Enums.AssertCode.Assert.value), p.Term.StringConst(message))
              )
            )
          } yield scope
        case nc: NewClassTree =>
          namedRaise(scope, nc).lower.flatMap(raised => bind(scope, raised).as(scope))
        case _ => "Unsupported `throw`; PolyRegion kernels cannot throw".fail.lower
      }
    case _: SynchronizedTree => "Unsupported `synchronized`; PolyRegion kernels have no monitors".fail.lower
    case other               => s"Unsupported statement: ${other.getKind} `$other`".fail.lower
  }

  private def propagateLabels(scope: Scope): Lower[Unit] =
    lowerEach(scope.activeLabels) { l =>
      for {
        escaping <- bind(scope, p.Expr.IntrOp(p.Intr.LogicOr(l.brk, l.cnt)))
        _        <- emit(p.Stmt.Cond(escaping, List(p.Stmt.Break), Nil))
      } yield ()
    }

  // a run-once loop is the only shape PolyAST's unlabelled Break can leave
  private def runOnce(scope: Scope, body: List[p.Stmt]): List[p.Stmt] = {
    val once                   = scope.fresh(p.Type.Bool1)
    val onceSel: p.Term.Select = p.Term.Select(once, Nil, p.Type.Bool1)
    List(
      p.Stmt.Var(once, Some(p.Expr.Alias(p.Term.Bool1Const(true))), isMutable = true),
      p.Stmt.While(onceSel, body :+ p.Stmt.Mut(onceSel, p.Expr.Alias(p.Term.Bool1Const(false))))
    )
  }

  private def condAnf(scope: Scope, cond: Option[ExpressionTree]): Lower[(p.Term, List[p.Stmt], List[p.Stmt])] = {
    val term: Lower[p.Term] = cond match {
      case Some(c) => mapTerm(scope, c)
      case None    => (p.Term.Bool1Const(true): p.Term).pure[Lower]
    }
    nested(term).map { (stmts, t) =>
      (
        t,
        stmts.collect { case p.Stmt.Var(n, _, _) => p.Stmt.Var(n, None, isMutable = true) },
        stmts.collect { case p.Stmt.Var(n, Some(e), _) => p.Stmt.Mut(p.Term.Select(n, Nil, n.tpe), e) }
      )
    }
  }

  private def emitWhile(
      scope: Scope,
      cond: Option[ExpressionTree],
      body: List[StatementTree],
      update: List[ExpressionStatementTree]
  ): Lower[Unit] =
    condAnf(scope, cond).flatMap { (condTerm, hoisted, reeval) =>
      emitLoop(scope, LoopCtx(update, reeval), hoisted ++ reeval, condTerm)(body ++ update)
    }

  private def emitLoop(scope: Scope, loop: LoopCtx, before: List[p.Stmt], test: p.Term)(
      body: List[StatementTree]
  ): Lower[Unit] = {
    val inner = scope.copy(loops = loop :: scope.loops)
    for {
      (bodyStmts, _) <- nested(lowerEach(body)(st => mapStmt(inner, st).void))
      _              <- emitAll(before)
      _              <- emit(p.Stmt.While(test, bodyStmts ++ loop.reeval))
      _              <- propagateLabels(scope)
    } yield ()
  }

  private def emitLabelled(scope: Scope, l: LabeledStatementTree): Lower[Unit] = {
    val brkN               = scope.fresh(p.Type.Bool1)
    val cntN               = scope.fresh(p.Type.Bool1)
    val brk: p.Term.Select = p.Term.Select(brkN, Nil, p.Type.Bool1)
    val cnt: p.Term.Select = p.Term.Select(cntN, Nil, p.Type.Bool1)
    val ctx                = LabelCtx(l.getLabel.toString, brk, cnt)
    for {
      _ <- emit(p.Stmt.Var(brkN, Some(p.Expr.Alias(p.Term.Bool1Const(false))), isMutable = true))
      _ <- emit(p.Stmt.Var(cntN, Some(p.Expr.Alias(p.Term.Bool1Const(false))), isMutable = true))
      _ <- l.getStatement match {
        case w: WhileLoopTree => emitLabelledLoop(scope, ctx, Option(w.getCondition), w.getStatement, Nil)
        case f: ForLoopTree =>
          for {
            inner <- mapStmts(scope, f.getInitializer.asScala.toList)
            _     <- emitLabelledLoop(inner, ctx, Option(f.getCondition), f.getStatement, f.getUpdate.asScala.toList)
          } yield ()
        case other =>
          nested(mapStmt(scope.copy(labels = ctx :: scope.labels), other)).flatMap { (bodyStmts, _) =>
            emitAll(runOnce(scope, bodyStmts)) *> propagateLabels(scope)
          }
      }
    } yield ()
  }

  private def emitLabelledLoop(
      scope: Scope,
      ctx: LabelCtx,
      cond: Option[ExpressionTree],
      body: StatementTree,
      update: List[ExpressionStatementTree]
  ): Lower[Unit] =
    for {
      (condTerm, hoisted, reeval) <- condAnf(scope, cond)
      bodyScope = scope.copy(
        labels = ctx :: scope.labels,
        loops = LoopCtx(update, reeval, Some(ctx)) :: scope.loops
      )
      (bodyStmts, _) <- nested(mapStmt(bodyScope, body).void)
      updateScope = scope.copy(loops = LoopCtx(update, reeval) :: scope.loops)
      (updStmts, _) <- nested(lowerEach(update)(st => mapStmt(updateScope, st).void))
      (escape, _)   <- nested(propagateLabels(scope))
      wrapped = (p.Stmt.Mut(ctx.cnt, p.Expr.Alias(p.Term.Bool1Const(false))) ::
        runOnce(scope, bodyStmts)) :+ p.Stmt.Cond(ctx.brk, List(p.Stmt.Break), Nil)
      _ <- emitAll(hoisted)
      _ <- emitAll(reeval)
      _ <- emit(p.Stmt.While(condTerm, wrapped ++ escape ++ updStmts ++ reeval))
      _ <- propagateLabels(scope)
    } yield ()

  private def emitDoWhile(scope: Scope, d: DoWhileLoopTree): Lower[Unit] = {
    val flag                   = scope.fresh(p.Type.Bool1)
    val flagSel: p.Term.Select = p.Term.Select(flag, Nil, p.Type.Bool1)
    for {
      (condTerm, hoisted, reeval) <- condAnf(scope, Some(d.getCondition))
      entered = p.Stmt.Var(flag, Some(p.Expr.Alias(p.Term.Bool1Const(true))), isMutable = true)
      loop    = LoopCtx(Nil, reeval :+ p.Stmt.Mut(flagSel, p.Expr.Alias(condTerm)))
      _ <- emitLoop(scope, loop, entered :: hoisted, flagSel)(List(d.getStatement))
    } yield ()
  }

  private def caseGuards(
      scope: Scope,
      selector: p.Term,
      cases: List[CaseTree]
  ): Lower[(Map[CaseTree, p.Term], p.Term)] =
    lowerAll(cases.filter(!_.getExpressions.isEmpty)) { c =>
      lowerAll(c.getExpressions.asScala.toList)(e => mapTermAs(scope, e, selector.tpe)).flatMap { xs =>
        xs match {
          case _ :: _ =>
            for {
              eqs      <- xs.traverse(x => bind(scope, p.Expr.IntrOp(p.Intr.LogicEq(selector, x))))
              combined <- eqs.tail.foldLeftM(eqs.head)((l, r) => bind(scope, p.Expr.IntrOp(p.Intr.LogicOr(l, r))))
            } yield c -> combined
          case Nil => "a switch case has no expression to compare".fail.lower
        }
      }
    }.flatMap { matches =>
      val values = matches.map(_._2)
      val anyMatch: Lower[Option[p.Term]] = values match {
        case head :: tail =>
          tail.foldLeftM(head)((l, r) => bind(scope, p.Expr.IntrOp(p.Intr.LogicOr(l, r)))).map(Some(_))
        case Nil => Lower.pure(None)
      }
      anyMatch.flatMap {
        case Some(m) => bind(scope, p.Expr.IntrOp(p.Intr.LogicNot(m))).map(noMatch => (matches.toMap, noMatch))
        case None    => (matches.toMap, (p.Term.Bool1Const(true): p.Term)).pure[Lower]
      }
    }

  // no jump table: a run-once loop walks the cases behind a started flag, which gives colon-form fall-through
  private def emitCases(
      scope: Scope,
      selector: p.Term,
      cases: List[CaseTree],
      result: Option[p.Term.Select]
  ): Lower[Unit] =
    for {
      (matchOf, noMatch) <- caseGuards(scope, selector, cases)
      started                   = scope.fresh(p.Type.Bool1)
      startedSel: p.Term.Select = p.Term.Select(started, Nil, p.Type.Bool1)
      setStarted                = p.Stmt.Mut(startedSel, p.Expr.Alias(p.Term.Bool1Const(true)))
      (body, _) <- nested {
        emit(p.Stmt.Var(started, Some(p.Expr.Alias(p.Term.Bool1Const(false))), isMutable = true)) *>
          lowerEach(cases) { c =>
            emit(p.Stmt.Cond(matchOf.getOrElse(c, noMatch), List(setStarted), Nil)) *>
              nested {
                if (c.getCaseKind == CaseTree.CaseKind.RULE)
                  lowerCaseBody(scope, c.getBody, result) *> emit(p.Stmt.Break)
                else Option(c.getStatements).fold(().pure[Lower])(sts => mapStmts(scope, sts.asScala.toList).void)
              }.flatMap((caseStmts, _) => emit(p.Stmt.Cond(startedSel, caseStmts, Nil)))
          }
      }
      _ <- emitAll(runOnce(scope, body))
      _ <- propagateLabels(scope)
    } yield ()

  private def lowerCaseBody(
      scope: Scope,
      body: Tree,
      result: Option[p.Term.Select]
  ): Lower[Unit] = (body, result) match {
    case (b: BlockTree, _) => mapStmts(scope, b.getStatements.asScala.toList).void
    case (e: ExpressionTree, Some(target)) =>
      for {
        coerced <- mapTermAs(scope, e, target.tpe)
        _       <- emit(p.Stmt.Mut(target, p.Expr.Alias(coerced)))
      } yield ()
    case (s: StatementTree, None)  => mapStmt(scope, s).void
    case (e: ExpressionTree, None) => mapExpr(scope, e).void
    case (other, _)                => s"Unsupported switch case body `$other`".fail.lower
  }

  def switchExpression(scope: Scope, s: SwitchExpressionTree): Lower[p.Expr] =
    for {
      tpe      <- JavaTyper.typer(jcType(s)).lower
      selector <- mapTerm(scope, s.getExpression)
      result                   = scope.fresh(tpe)
      resultSel: p.Term.Select = p.Term.Select(result, Nil, tpe)
      _ <- emit(p.Stmt.Var(result, None, isMutable = true))
      _ <- emitCases(
        scope.copy(yieldTarget = Some((resultSel, scope.loopDepth))),
        selector,
        s.getCases.asScala.toList,
        Some(resultSel)
      )
    } yield p.Expr.Alias(resultSel)

  private def emitSwitch(scope: Scope, s: SwitchTree): Lower[Unit] =
    for {
      selector <- mapTerm(scope, s.getExpression)
      _        <- emitCases(scope, selector, s.getCases.asScala.toList, None)
    } yield ()

  @tailrec
  private def unparenthesised(t: Tree): Tree = t match {
    case par: ParenthesizedTree => unparenthesised(par.getExpression)
    case other                  => other
  }

  private def assertMessage(nc: NewClassTree): Result[String] = nc.getArguments.asScala.toList match {
    case Nil                                                              => "assertion failed".success
    case (l: LiteralTree) :: Nil if l.getKind == Tree.Kind.STRING_LITERAL => l.getValue.toString.success
    case (l: LiteralTree) :: Nil                                          => String.valueOf(l.getValue).success
    case xs =>
      s"Unsupported `AssertionError` detail `${xs.mkString(", ")}`; only a literal travels to the device".fail
  }
}
