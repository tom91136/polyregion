package polyregion.javalang

import cats.syntax.all.*
import com.sun.source.tree.*
import com.sun.tools.javac.code.Symbol as JSymbol
import com.sun.tools.javac.tree.JCTree
import polyregion.ast.{PolyAST as p, *}
import polyregion.intrinsic.Scalar

import javax.lang.model.`type`.{DeclaredType, TypeKind}
import javax.lang.model.element.TypeElement
import scala.collection.immutable.{ListSet, VectorMap}
import scala.jdk.CollectionConverters.*

private object TreeExpressions {

  import TreeCalls.*
  import TreeObjects.*
  import TreeScope.*
  import TreeStatements.*
  import TreeSymbols.*
  import TreeTerms.*

  enum Lvalue {
    case Slot(sel: p.Term.Select)
    case Elem(ptr: p.Term.Select, idx: p.Term, comp: p.Type)

    def tpe: p.Type = this match {
      case Slot(sel)     => sel.tpe
      case Elem(_, _, c) => c
    }

    def write(v: p.Term): Lower[Unit] = this match {
      case Slot(sel)       => emit(p.Stmt.Mut(sel, p.Expr.Alias(v)))
      case Elem(ptr, i, _) => emit(p.Stmt.Update(ptr, i, v))
    }

    def read(scope: Scope): Lower[p.Term] = this match {
      case Slot(sel)       => sel.pure[Lower]
      case Elem(ptr, i, c) => bind(scope, p.Expr.Index(ptr, i, c))
    }
  }

  // no intermediate copies: binding an `xs[i]` of struct type copies it and the store would miss the array
  def selectPath(scope: Scope, t: ExpressionTree): Lower[p.Term.Select] =
    t match {
      case aa: ArrayAccessTree =>
        selectPath(scope, aa.getExpression).flatMap { base =>
          mapTerm(scope, aa.getIndex).flatMap { idx =>
            JavaTyper.typer(jcType(aa)).lower.flatMap { comp =>
              sharedElement(base.tpe) match {
                case Some(s) =>
                  slotRead(scope, base, idx, s).map(ref => p.Term.Select(ref.root, List(p.PathStep.Deref), s))
                case None =>
                  (p.Term.Select(base.root, base.steps :+ p.PathStep.IndexDyn(idx), comp): p.Term.Select).pure[Lower]
              }
            }
          }
        }
      case fa: MemberSelectTree if staticFieldOf(fa).isEmpty =>
        for {
          base <- selectPath(scope, fa.getExpression)
          tpe  <- JavaTyper.typer(jcType(fa)).lower
          _    <- noteOuterRef(scope, symOf(fa))
        } yield fieldOf(base, fa.getIdentifier.toString, tpe)
      case other =>
        mapTerm(scope, other).flatMap(x => asSelect(p.Expr.Alias(x)).lower)
    }

  // the slot pointer is bound where the element is read, so a later store to the slot cannot change it
  private def slotRead(
      scope: Scope,
      array: p.Term.Select,
      idx: p.Term,
      comp: p.Type.Struct
  ): Lower[p.Term.Select] = {
    val ref = scope.fresh(p.Type.Ptr(comp, p.Type.Space.Global))
    emit(p.Stmt.Var(ref, Some(p.Expr.Alias(CellPointer(array, idx, comp))))).map(_ => p.Term.Select(ref, Nil, ref.tpe))
  }

  private def noteOuterRef(scope: Scope, sym: Option[JSymbol]): Lower[Unit] =
    sym.flatMap(JavaTyper.outerRefOf(_)) match {
      case Some(ref) => found(Findings(outerRefs = ListSet(ref)))
      case None      => Lower.pure(())
    }

  private def lvalue(scope: Scope, t: ExpressionTree): Lower[Lvalue] = t match {
    case aa: ArrayAccessTree =>
      for {
        arr <- mapTerm(scope, aa.getExpression)
          .flatMap(t => asSelect(p.Expr.Alias(t)).lower)
        idx  <- mapTerm(scope, aa.getIndex)
        comp <- JavaTyper.typer(jcType(aa)).lower
      } yield Lvalue.Elem(arr, idx, sharedElement(arr.tpe).fold(comp)(p.Type.Ptr(_, p.Type.Space.Global)))
    case _ =>
      staticFieldOf(t) match {
        case Some(v) if Option(v.getConstValue).isEmpty =>
          staticSlot(scope, v).map((n, tpe) => Lvalue.Elem(p.Term.Select(n, Nil, n.tpe), p.Term.IntS32Const(0), tpe))
        case Some(v) => s"Cannot assign to the compile-time constant `${fullName(v)}`".fail.lower
        case None    => selectPath(scope, t).map(Lvalue.Slot(_))
      }
  }

  private def arrayLength(scope: Scope, t: ExpressionTree): Lower[p.Term] = {
    def measured: Lower[p.Term] =
      symOf(t).flatMap(scope.paramOf.get(_)).filter(_ => scope.exploring) match {
        case Some(i) =>
          found(Findings(measuredParams = VectorMap(scope.self -> ListSet(i)))).map(_ => p.Term.IntS32Const(0))
        case None =>
          (s"Cannot take `length` of `$t`: only a captured or locally allocated array, or a row " +
            "indexed straight out of one, carries a length").fail.lower
      }
    symOf(t).flatMap(scope.arrayLengths.get(_)) match {
      case Some(len) => len.pure[Lower]
      case None =>
        t match {
          case aa: ArrayAccessTree =>
            symOf(aa.getExpression).flatMap(scope.rowLengths.get(_)) match {
              case Some(RowLength.Uniform(len)) => len.pure[Lower]
              case Some(RowLength.PerRow(lens)) =>
                mapExpr(scope, aa.getIndex).flatMap(i =>
                  bind(scope, i).flatMap(b => bind(scope, p.Expr.Index(lens, b, p.Type.IntS32)))
                )
              case None => measured
            }
          case _ => measured
        }
    }
  }

  private def guardArrayAccess(
      scope: Scope,
      array: ExpressionTree,
      index: p.Term
  ): Lower[Unit] =
    // only a constant length is checked, so an array whose length is unknown is not an error
    arrayLength(scope, array).map(Some(_)).handleErrorWith(_ => Lower.pure(None)).flatMap {
      case Some(length) =>
        (length, index) match {
          case (p.Term.IntS32Const(len), p.Term.IntS32Const(idx)) if idx < 0 || idx >= len =>
            val raised = namedRaiseCall("java.lang.ArrayIndexOutOfBoundsException", "array index out of bounds")
            emit(p.Stmt.Var(scope.fresh(p.Type.Unit0), Some(raised)))
          case _ => Lower.pure(())
        }
      case None => Lower.pure(())
    }

  private def literal(l: LiteralTree): Result[p.Expr] = (l.getKind, l.getValue) match {
    case (Tree.Kind.INT_LITERAL, v: Int)         => p.Expr.Alias(p.Term.IntS32Const(v)).success
    case (Tree.Kind.LONG_LITERAL, v: Long)       => p.Expr.Alias(p.Term.IntS64Const(v)).success
    case (Tree.Kind.FLOAT_LITERAL, v: Float)     => p.Expr.Alias(p.Term.Float32Const(v)).success
    case (Tree.Kind.DOUBLE_LITERAL, v: Double)   => p.Expr.Alias(p.Term.Float64Const(v)).success
    case (Tree.Kind.BOOLEAN_LITERAL, v: Boolean) => p.Expr.Alias(p.Term.Bool1Const(v)).success
    case (Tree.Kind.CHAR_LITERAL, v: Char)       => p.Expr.Alias(p.Term.IntU16Const(v)).success
    case (Tree.Kind.NULL_LITERAL, _) => JavaTyper.typer(jcType(l)).map(tpe => p.Expr.Alias(p.Term.Poison(tpe)))
    case (Tree.Kind.STRING_LITERAL, _) =>
      "Unsupported `String` literal; PolyRegion has no device-side String".fail
    case (other, _) => s"Unsupported literal kind $other".fail
  }

  private def allocRows(
      scope: Scope,
      comp: p.Type,
      space: p.Type.Space,
      len: p.Term,
      rest: List[p.Term]
  ): Lower[p.Term] = comp match {
    case p.Type.Ptr(inner, innerSpace) =>
      val outer                   = scope.fresh(p.Type.Ptr(comp, space))
      val outerSel: p.Term.Select = p.Term.Select(outer, Nil, outer.tpe)
      for {
        _ <- emit(p.Stmt.Var(outer, Some(p.Expr.Alloc(comp, len, space, p.Region.Opaque))))
        _ <- countedLoop(scope, len) { i =>
          val row: Lower[p.Expr] = rest match {
            case rowLen :: Nil  => allocZeroed(scope, inner, innerSpace, rowLen).map(p.Expr.Alias(_))
            case rowLen :: more => allocRows(scope, inner, innerSpace, rowLen, more).map(p.Expr.Alias(_))
            case Nil            => s"Missing dimension for ${comp.repr}".fail.lower
          }
          row.flatMap { r =>
            val rowVar = scope.fresh(comp)
            emit(p.Stmt.Var(rowVar, Some(r))) *>
              emit(p.Stmt.Update(outerSel, i, p.Term.Select(rowVar, Nil, comp)))
          }
        }
      } yield outerSel
    case other => s"Cannot allocate rows of ${other.repr}".fail.lower
  }

  def mapTerm(scope: Scope, t: ExpressionTree): Lower[p.Term] = mapExpr(scope, t).flatMap(bind(scope, _))

  def mapTermAs(scope: Scope, t: ExpressionTree, target: p.Type): Lower[p.Term] =
    mapTerm(scope, t).flatMap(coerce(scope, _, target))

  def mapExpr(scope: Scope, t: ExpressionTree): Lower[p.Expr] = t match {
    case l: LiteralTree         => literal(l).lower
    case par: ParenthesizedTree => mapExpr(scope, par.getExpression)
    case id: IdentifierTree     => ident(scope, id)
    case fa: MemberSelectTree
        if fa.getIdentifier.toString == "length" && jcType(fa.getExpression).getKind == TypeKind.ARRAY =>
      arrayLength(scope, fa.getExpression).map(p.Expr.Alias(_))
    case fa: MemberSelectTree if staticFieldOf(fa).isDefined => staticRead(scope, staticFieldOf(fa).get)
    case fa: MemberSelectTree =>
      for {
        recv <- mapTerm(scope, fa.getExpression)
        tpe  <- JavaTyper.typer(jcType(fa)).lower
        sel  <- asSelect(p.Expr.Alias(recv)).lower
        _    <- noteOuterRef(scope, symOf(fa))
      } yield p.Expr.Alias(fieldOf(sel, fa.getIdentifier.toString, tpe))
    case aa: ArrayAccessTree =>
      for {
        arr  <- mapTerm(scope, aa.getExpression)
        idx  <- mapTerm(scope, aa.getIndex)
        _    <- guardArrayAccess(scope, aa.getExpression, idx)
        comp <- JavaTyper.typer(jcType(aa)).lower
        e <- sharedElement(arr.tpe) match {
          case Some(s) =>
            asSelect(p.Expr.Alias(arr)).lower.flatMap(a => slotRead(scope, a, idx, s).map(r => p.Expr.Alias(r)))
          case None => p.Expr.Index(arr, idx, comp).success.lower
        }
      } yield e
    case u: UnaryTree => unary(scope, u)
    case b: BinaryTree if b.getKind == Tree.Kind.CONDITIONAL_AND || b.getKind == Tree.Kind.CONDITIONAL_OR =>
      val isAnd = b.getKind == Tree.Kind.CONDITIONAL_AND
      for {
        l <- mapTerm(scope, b.getLeftOperand)
        res                   = scope.fresh(p.Type.Bool1)
        resSel: p.Term.Select = p.Term.Select(res, Nil, p.Type.Bool1)
        _        <- emit(p.Stmt.Var(res, Some(p.Expr.Alias(l)), isMutable = true))
        guard    <- if (isAnd) resSel.pure[Lower] else bind(scope, p.Expr.IntrOp(p.Intr.LogicNot(resSel)))
        (rhs, r) <- nested(mapTerm(scope, b.getRightOperand))
        _        <- emit(p.Stmt.Cond(guard, rhs :+ p.Stmt.Mut(resSel, p.Expr.Alias(r)), Nil))
      } yield p.Expr.Alias(resSel)
    // string + is still a binary node after Lower, so name it rather than blame the first operand
    case b: BinaryTree if b.getKind == Tree.Kind.PLUS && isStringTpe(jcType(b)) =>
      "Unsupported string concatenation; PolyRegion has no device-side String".fail.lower
    case b: BinaryTree =>
      for {
        l0       <- mapTerm(scope, b.getLeftOperand)
        r0       <- mapTerm(scope, b.getRightOperand)
        rtn      <- JavaTyper.typer(jcType(b)).lower
        operands <- promoteOperands(scope, b.getKind, l0, r0, rtn)
        (l, r) = operands
        e <- binaryOp(b.getKind, l, r, rtn).lower
      } yield e
    case c: ConditionalExpressionTree => ternary(scope, c)
    case tc: TypeCastTree =>
      for {
        x  <- mapTerm(scope, tc.getExpression)
        as <- JavaTyper.typer(jcType(tc)).lower
      } yield p.Expr.Cast(x, as)
    case na: NewArrayTree =>
      JavaTyper.typer(jcType(na)).lower.flatMap {
        case p.Type.Ptr(comp, space) =>
          val dims = na.getDimensions.asScala.toList
          Option(na.getInitializers).map(_.asScala.toList) match {
            case Some(inits) =>
              val len = p.Term.IntS32Const(inits.size)
              found(Findings(newArrayLengths = VectorMap(na -> len))).flatMap { _ =>
                bind(scope, p.Expr.Alloc(comp, len, space, p.Region.Opaque)).flatMap { slot =>
                  asSelect(p.Expr.Alias(slot)).lower.flatMap { sel =>
                    lowerEach(inits.zipWithIndex) { (init, i) =>
                      mapExpr(scope, init).flatMap { e =>
                        bind(scope, e).flatMap { value =>
                          requireShared(init, comp, value).lower *>
                            coerce(scope, value, comp).flatMap(c => emit(p.Stmt.Update(sel, p.Term.IntS32Const(i), c)))
                        }
                      }
                    }.map(_ => p.Expr.Alias(slot))
                  }
                }
              }
            case None =>
              lowerAll(dims)(d => mapTermAs(scope, d, p.Type.IntS32)).flatMap {
                case Nil => s"Array creation needs at least one dimension, got `$na`".fail.lower
                case len :: Nil =>
                  found(Findings(newArrayLengths = VectorMap(na -> len)))
                    .flatMap(_ => allocZeroed(scope, comp, space, len).map(p.Expr.Alias(_)))
                case len :: rest =>
                  found(
                    Findings(
                      newArrayLengths = VectorMap(na -> len),
                      newRowLengths = VectorMap(na -> RowLength.Uniform(rest.head))
                    )
                  ).flatMap(_ => allocRows(scope, comp, space, len, rest).map(p.Expr.Alias(_)))
              }
          }
        case other => s"Cannot allocate an array of ${other.repr}".fail.lower
      }
    case se: SwitchExpressionTree   => switchExpression(scope, se)
    case a: AssignmentTree          => assign(scope, a)
    case ca: CompoundAssignmentTree => compoundAssign(scope, ca)
    case mi: MethodInvocationTree   => invoke(scope, mi)
    case nc: JCTree.JCNewClass      => construct(scope, nc)
    case _: InstanceOfTree =>
      "Unsupported `instanceof`; PolyRegion has no device heap to carry a runtime type".fail.lower
    // a pattern instanceof is a binding expression with no public kind, asking for it raises an assertion
    case le: JCTree.LetExpr =>
      if (LambdaOutliner.collectTree(le) { case _: InstanceOfTree => () :: Nil; case _ => Nil }.nonEmpty)
        "Unsupported `instanceof` pattern; PolyRegion has no device heap to carry a runtime type".fail.lower
      else "Unsupported binding expression introduced by desugaring".fail.lower
    case other => s"Unsupported expression: ${other.getKind} `$other`".fail.lower
  }

  private def ident(scope: Scope, id: IdentifierTree): Lower[p.Expr] = {
    val sym = symOf(id)
    sym.flatMap(scope.locals.get(_)) match {
      case Some(named) => selectExpr(Nil, named).success.lower
      case None =>
        if (id.getName.contentEquals("this") || id.getName.contentEquals("super"))
          scope.thisOpt.map(selectExpr(Nil, _)).failIfEmpty("`this` referenced outside an instance method").lower
        else
          (sym, scope.thisOpt) match {
            case (Some(v: JSymbol.VarSymbol), _) if v.isStatic && classOwned(v) =>
              staticRead(scope, v)
            case (Some(v: JSymbol.VarSymbol), Some(self)) if !v.isStatic && classOwned(v) =>
              noteOuterRef(scope, sym).flatMap { _ =>
                JavaTyper
                  .typer(jcType(id))
                  .map(tpe => p.Expr.Alias(fieldOf(selectTerm(Nil, self), id.getName.toString, tpe)))
                  .lower
              }
            // TODO module-style references
            case _ => s"Unresolved identifier `${id.getName}` (symbol ${sym.getOrElse("null")})".fail.lower
          }
    }
  }

  private def unary(scope: Scope, u: UnaryTree): Lower[p.Expr] = {
    val isInc    = u.getKind == Tree.Kind.PREFIX_INCREMENT || u.getKind == Tree.Kind.POSTFIX_INCREMENT
    val isPrefix = u.getKind == Tree.Kind.PREFIX_INCREMENT || u.getKind == Tree.Kind.PREFIX_DECREMENT
    def step(cur: p.Term, tpe: p.Type): Lower[p.Term] =
      Scalar.one(tpe).failIfEmpty(s"Cannot synthesise a unit value for ${tpe.repr}").lower.flatMap { one =>
        bind(scope, p.Expr.IntrOp(if (isInc) p.Intr.Add(cur, one, tpe) else p.Intr.Sub(cur, one, tpe)))
      }
    def incDec: Lower[p.Expr] =
      for {
        lv <- lvalue(scope, u.getExpression)
        // x++ yields the old value, so it is copied before the store
        old  <- lv.read(scope).flatMap(t => spill(scope, p.Expr.Alias(t), t.tpe))
        next <- step(old, lv.tpe)
        _    <- lv.write(next)
      } yield p.Expr.Alias(if (isPrefix) next else old)
    u.getKind match {
      case Tree.Kind.UNARY_MINUS =>
        for {
          rtn <- JavaTyper.typer(jcType(u)).lower
          x   <- mapTermAs(scope, u.getExpression, rtn)
        } yield p.Expr.IntrOp(p.Intr.Neg(x, rtn))
      case Tree.Kind.UNARY_PLUS =>
        for {
          rtn <- JavaTyper.typer(jcType(u)).lower
          x   <- mapTermAs(scope, u.getExpression, rtn)
        } yield p.Expr.IntrOp(p.Intr.Pos(x, rtn))
      case Tree.Kind.LOGICAL_COMPLEMENT =>
        mapTerm(scope, u.getExpression).map(x => p.Expr.IntrOp(p.Intr.LogicNot(x)))
      case Tree.Kind.BITWISE_COMPLEMENT =>
        for {
          rtn <- JavaTyper.typer(jcType(u)).lower
          x   <- mapTermAs(scope, u.getExpression, rtn)
        } yield p.Expr.IntrOp(p.Intr.BNot(x, rtn))
      case Tree.Kind.PREFIX_INCREMENT | Tree.Kind.POSTFIX_INCREMENT | Tree.Kind.PREFIX_DECREMENT |
          Tree.Kind.POSTFIX_DECREMENT =>
        incDec
      case other => s"Unsupported unary operator $other".fail.lower
    }
  }

  private def binaryOp(kind: Tree.Kind, l: p.Term, r: p.Term, rtn: p.Type): Result[p.Expr] = {
    def intr(i: p.Intr) = p.Expr.IntrOp(i).success
    val boolOperands    = l.tpe == p.Type.Bool1
    kind match {
      case Tree.Kind.PLUS                 => intr(p.Intr.Add(l, r, rtn))
      case Tree.Kind.MINUS                => intr(p.Intr.Sub(l, r, rtn))
      case Tree.Kind.MULTIPLY             => intr(p.Intr.Mul(l, r, rtn))
      case Tree.Kind.DIVIDE               => intr(p.Intr.Div(l, r, rtn))
      case Tree.Kind.REMAINDER            => intr(p.Intr.Rem(l, r, rtn))
      case Tree.Kind.LEFT_SHIFT           => intr(p.Intr.BSL(l, r, rtn))
      case Tree.Kind.RIGHT_SHIFT          => intr(p.Intr.BSR(l, r, rtn))
      case Tree.Kind.UNSIGNED_RIGHT_SHIFT => intr(p.Intr.BZSR(l, r, rtn))
      case Tree.Kind.AND if boolOperands  => intr(p.Intr.LogicAnd(l, r))
      case Tree.Kind.OR if boolOperands   => intr(p.Intr.LogicOr(l, r))
      case Tree.Kind.AND                  => intr(p.Intr.BAnd(l, r, rtn))
      case Tree.Kind.OR                   => intr(p.Intr.BOr(l, r, rtn))
      case Tree.Kind.XOR                  => intr(p.Intr.BXor(l, r, rtn))
      case Tree.Kind.CONDITIONAL_AND      => intr(p.Intr.LogicAnd(l, r))
      case Tree.Kind.CONDITIONAL_OR       => intr(p.Intr.LogicOr(l, r))
      case Tree.Kind.EQUAL_TO             => intr(p.Intr.LogicEq(l, r))
      case Tree.Kind.NOT_EQUAL_TO         => intr(p.Intr.LogicNeq(l, r))
      case Tree.Kind.LESS_THAN            => intr(p.Intr.LogicLt(l, r))
      case Tree.Kind.GREATER_THAN         => intr(p.Intr.LogicGt(l, r))
      case Tree.Kind.LESS_THAN_EQUAL      => intr(p.Intr.LogicLte(l, r))
      case Tree.Kind.GREATER_THAN_EQUAL   => intr(p.Intr.LogicGte(l, r))
      case other                          => s"Unsupported binary operator $other".fail
    }
  }

  private def ternary(
      scope: Scope,
      c: ConditionalExpressionTree
  ): Lower[p.Expr] =
    for {
      cond               <- mapTerm(scope, c.getCondition)
      declared           <- JavaTyper.typer(jcType(c)).lower
      (thenStmts, tThen) <- nested(mapTerm(scope, c.getTrueExpression))
      (elseStmts, tElse) <- nested(mapTerm(scope, c.getFalseExpression))
      tpe = (tThen.tpe, tElse.tpe) match {
        case (a @ p.Type.Ptr(p.Type.Struct(_, _), p.Type.Space.Global), b)
            if a == b && jcType(c).getKind == TypeKind.DECLARED =>
          a
        case _ => declared
      }
      result = scope.fresh(tpe)
      _                   <- emit(p.Stmt.Var(result, None, isMutable = true))
      (thenExtra, tValue) <- nested(coerce(scope, tThen, tpe))
      (elseExtra, eValue) <- nested(coerce(scope, tElse, tpe))
      _ <- emit(
        p.Stmt.Cond(
          cond,
          thenStmts ++ (thenExtra :+ p.Stmt.Mut(selectTerm(Nil, result), p.Expr.Alias(tValue))),
          elseStmts ++ (elseExtra :+ p.Stmt.Mut(selectTerm(Nil, result), p.Expr.Alias(eValue)))
        )
      )
    } yield selectExpr(Nil, result)

  private def assign(scope: Scope, a: AssignmentTree): Lower[p.Expr] =
    for {
      lv  <- lvalue(scope, a.getVariable)
      rhs <- mapTerm(scope, a.getExpression)
      _   <- requireShared(a.getVariable, lv.tpe, rhs).lower
      _ <- ((lv.tpe, rhs.tpe) match {
        case (l: p.Type.Struct, r: p.Type.Struct) if l != r =>
          s"Cannot assign a ${r.repr} to a ${l.repr}: an object here is stored by value".fail
        case _ => ().success
      }).lower
      stored <- coerce(scope, rhs, lv.tpe)
      _      <- lv.write(stored)
    } yield p.Expr.Alias(p.Term.Unit0Const)

  private def compoundAssign(
      scope: Scope,
      ca: CompoundAssignmentTree
  ): Lower[p.Expr] = {
    val binKind = ca.getKind match {
      case Tree.Kind.PLUS_ASSIGNMENT                 => Tree.Kind.PLUS
      case Tree.Kind.MINUS_ASSIGNMENT                => Tree.Kind.MINUS
      case Tree.Kind.MULTIPLY_ASSIGNMENT             => Tree.Kind.MULTIPLY
      case Tree.Kind.DIVIDE_ASSIGNMENT               => Tree.Kind.DIVIDE
      case Tree.Kind.REMAINDER_ASSIGNMENT            => Tree.Kind.REMAINDER
      case Tree.Kind.AND_ASSIGNMENT                  => Tree.Kind.AND
      case Tree.Kind.OR_ASSIGNMENT                   => Tree.Kind.OR
      case Tree.Kind.XOR_ASSIGNMENT                  => Tree.Kind.XOR
      case Tree.Kind.LEFT_SHIFT_ASSIGNMENT           => Tree.Kind.LEFT_SHIFT
      case Tree.Kind.RIGHT_SHIFT_ASSIGNMENT          => Tree.Kind.RIGHT_SHIFT
      case Tree.Kind.UNSIGNED_RIGHT_SHIFT_ASSIGNMENT => Tree.Kind.UNSIGNED_RIGHT_SHIFT
      case other                                     => other
    }
    // JLS 15.26.2: `E1 op= E2` is `E1 = (T)(E1 op E2)`
    def combine(current: p.Term, target: p.Type): Lower[p.Term] =
      for {
        rhs0 <- mapTerm(scope, ca.getExpression)
        promoted = if (isBoolean(current.tpe)) current.tpe else promotedType(current.tpe, rhs0.tpe)
        operands <- promoteOperands(scope, binKind, current, rhs0, promoted)
        (l, r) = operands
        op    <- binaryOp(binKind, l, r, promoted).lower
        bound <- bind(scope, op)
        out   <- coerce(scope, bound, target)
      } yield out

    for {
      lv <- lvalue(scope, ca.getVariable)
      v  <- lv.read(scope).flatMap(combine(_, lv.tpe))
      _  <- lv.write(v)
    } yield p.Expr.Alias(p.Term.Unit0Const)
  }

  private def namedRaiseCall(name: String, message: String): p.Expr = {
    val module    = p.Sym("polyregion" :: "scalalang" :: "intrinsics$" :: Nil)
    val moduleTpe = p.Type.Struct(module, Nil)
    val receiver  = p.Term.Select(p.Named("$intrinsics", moduleTpe), Nil, moduleTpe)
    p.Expr.Invoke(
      p.Type.FnRef(p.Sym("polyregion" :: "scalalang" :: "intrinsics$" :: "raiseNamed" :: Nil)),
      Nil,
      Some(receiver),
      List(p.Term.StringConst(name), p.Term.StringConst(message)),
      p.Type.Unit0
    )
  }

  def namedRaise(scope: Scope, nc: NewClassTree): Result[p.Expr] = {
    val throwable = scope.inputs.elements.getTypeElement("java.lang.Throwable")
    val isThrowable = Option(jcType(nc)).exists { tpe =>
      Option(throwable).exists { cls =>
        scope.inputs.types.isSubtype(scope.inputs.types.erasure(tpe), scope.inputs.types.erasure(cls.asType))
      }
    }
    val binaryName = Option(jcType(nc))
      .collect { case d: DeclaredType => d.asElement }
      .collect { case c: TypeElement => scope.inputs.elements.getBinaryName(c).toString }
    (isThrowable, binaryName, nc.getArguments.asScala.toList) match {
      case (true, Some(name), (l: LiteralTree) :: Nil) if l.getKind == Tree.Kind.STRING_LITERAL =>
        namedRaiseCall(name, l.getValue.toString).success
      case _ => "Unsupported `throw`; PolyRegion kernels cannot throw".fail
    }
  }
}
