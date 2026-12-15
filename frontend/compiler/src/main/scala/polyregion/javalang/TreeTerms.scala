package polyregion.javalang

import cats.syntax.all.*
import com.sun.source.tree.*
import com.sun.tools.javac.code.Symbol as JSymbol
import polyregion.ast.{PolyAST as p, *}
import polyregion.intrinsic.Scalar

import javax.lang.model.`type`.{DeclaredType, TypeKind, TypeMirror}
import javax.lang.model.element.ElementKind
import scala.collection.immutable.{ListSet, VectorMap}
import scala.jdk.CollectionConverters.*

private object TreeTerms {

  import TreeScope.*
  import TreeSymbols.*

  def bind(scope: Scope, e: p.Expr): Lower[p.Term] = e match {
    case p.Expr.Alias(t) => t.pure[Lower]
    case other           => spill(scope, other, other.tpe)
  }

  def spill(scope: Scope, e: p.Expr, tpe: p.Type): Lower[p.Term] = {
    val n = scope.fresh(tpe)
    emit(p.Stmt.Var(n, Some(e))).as(p.Term.Select(n, Nil, tpe))
  }

  def asSelect(e: p.Expr): Result[p.Term.Select] = e match {
    case p.Expr.Alias(s: p.Term.Select) => s.success
    case other                          => s"Expected an lvalue (Term.Select), got ${other.repr}".fail
  }

  // JLS 5.6.2, PolyAST has no implicit conversions
  def promotedType(l: p.Type, r: p.Type): p.Type =
    if (l == p.Type.Float64 || r == p.Type.Float64) p.Type.Float64
    else if (l == p.Type.Float32 || r == p.Type.Float32) p.Type.Float32
    else if (l == p.Type.IntS64 || r == p.Type.IntS64) p.Type.IntS64
    else p.Type.IntS32

  def coerce(scope: Scope, t: p.Term, target: p.Type): Lower[p.Term] = t.tpe match {
    case same if same == target => t.pure[Lower]
    case p.Type.Ptr(pointee @ p.Type.Struct(_, _), _) if pointee == target =>
      (t match {
        case sel: p.Term.Select => p.Term.Select(sel.root, sel.steps :+ p.PathStep.Deref, pointee)
        case _                  => t
      }).pure[Lower]
    case _ => bind(scope, p.Expr.Cast(t, target))
  }

  // a subtype handed to a parameter of its supertype goes by reference, as a copy into the smaller supertype would truncate it
  def coerceArg(
      scope: Scope,
      t: p.Term,
      target: p.Type,
      byRef: Boolean
  ): Lower[p.Term] = (t, target) match {
    case (sel @ p.Term.Select(_, _, p.Type.Struct(a, _)), p.Type.Struct(b, _)) if byRef && a != b =>
      byReference(scope, sel).flatMap(ref => bind(scope, p.Expr.Cast(ref, p.Type.Ptr(target, p.Type.Space.Private))))
    case _ => coerce(scope, t, target)
  }

  def fieldOf(base: p.Term.Select, name: String, tpe: p.Type): p.Term.Select = {
    val through = base.tpe match {
      case p.Type.Ptr(p.Type.Struct(_, _), _) => base.steps :+ p.PathStep.Deref
      case _                                  => base.steps
    }
    p.Term.Select(base.root, through :+ p.PathStep.Field(name), tpe)
  }

  private def referenceTo(tpe: p.Type): p.Type = tpe match {
    case s @ p.Type.Struct(_, _) => p.Type.Ptr(s, p.Type.Space.Private)
    case other                   => other
  }

  // objects are passed by reference so that a callee writing a field is seen by its caller
  def byReference(scope: Scope, t: p.Term): Lower[p.Term] = t match {
    case sel @ p.Term.Select(_, _, p.Type.Struct(_, _)) =>
      bind(scope, p.Expr.RefTo(sel, None, sel.tpe, p.Type.Space.Private, p.Region.Rooted(sel.root)))
    case _ => t.pure[Lower]
  }

  private val SharedStoreRefusal =
    "unsupported store into a shared object reference: only a reference read from an array element can be stored, " +
      "a new or copied object has no storage that the array can share"

  def sharedElement(array: p.Type): Option[p.Type.Struct] = array match {
    case p.Type.Ptr(p.Type.Ptr(s: p.Type.Struct, p.Type.Space.Global), _) => Some(s)
    case _                                                                => None
  }

  def sharedArray(t: ExpressionTree): Boolean =
    JavaTyper.typer(jcType(t)).exists(sharedElement(_).isDefined)

  // a shared reference is stored only as itself, as a pointer to a temporary would dangle after the launch
  def requireShared(target: ExpressionTree, expected: p.Type, value: p.Term): Result[Unit] =
    (jcType(target).getKind, expected) match {
      case (TypeKind.DECLARED, p.Type.Ptr(p.Type.Struct(_, _), p.Type.Space.Global)) if value.tpe != expected =>
        SharedStoreRefusal.fail
      case _ => ().success
    }

  def isBoolean(t: p.Type): Boolean = t == p.Type.Bool1

  private def isScalar(t: p.Type): Boolean = t match {
    case p.Type.Bool1 | p.Type.IntS8 | p.Type.IntS16 | p.Type.IntU16 | p.Type.IntS32 | p.Type.IntS64 | p.Type.Float32 |
        p.Type.Float64 =>
      true
    case _ => false
  }

  private def constOf(c: Any, tpe: p.Type): Result[p.Expr] = Scalar.constant(tpe) match {
    case None => s"Unsupported constant of type ${tpe.repr}".fail
    case Some(lower) =>
      Scalar.of(c) match {
        case Some(n) => p.Expr.Alias(lower(n)).success
        case None    => s"Cannot lower constant `$c` as ${tpe.repr}".fail
      }
  }

  private def enumOrdinal(v: JSymbol.VarSymbol): Result[Int] = v.owner match {
    case c: JSymbol.ClassSymbol =>
      c.getEnclosedElements.asScala.toList
        .filter(_.getKind == ElementKind.ENUM_CONSTANT)
        .indexWhere(_.getSimpleName.toString == v.name.toString) match {
        case -1 => s"`${fullName(v)}` is not one of `${ownerName(v)}`'s constants".fail
        case i  => i.success
      }
    case _ => s"Cannot resolve the ordinal of `${fullName(v)}`".fail
  }

  private def isEnumType(m: TypeMirror): Boolean = m match {
    case d: DeclaredType => d.getKind == TypeKind.DECLARED && d.asElement.getKind == ElementKind.ENUM
    case _               => false
  }

  // a static has no device counterpart: it travels as a one-element buffer the entry captures and callees take as a param
  def staticSlot(scope: Scope, v: JSymbol.VarSymbol): Lower[(p.Named, p.Type)] =
    JavaTyper.typer(v.asType).lower.flatMap { tpe =>
      if (isEnumType(v.asType))
        s"Unsupported static field `${fullName(v)}` of enum type; only an enum constant lowers".fail.lower
      else if (!isScalar(tpe))
        s"Unsupported static field `${fullName(v)}` of type ${tpe.repr}; only primitives can travel to the device".fail.lower
      else
        scope.staticFields.get(v) match {
          case Some(named) => (named, tpe).success.lower
          case None if scope.exploring =>
            found(Findings(directStatics = VectorMap(scope.self -> ListSet(v))))
              .map(_ => (p.Named(s"#static${v.name}", p.Type.Ptr(tpe, p.Type.Space.Global)), tpe))
          case None =>
            s"`${fullName(v)}` is reached but its method holds no slot for it".fail.lower
        }
    }

  def staticArgsFor(scope: Scope, sym: JSymbol.MethodSymbol): Result[List[p.Term]] =
    scope.staticParamsOf(sym).traverse { v =>
      scope.staticFields
        .get(v)
        .map(n => p.Term.Select(n, Nil, n.tpe): p.Term)
        .failIfEmpty(s"`${fullName(sym)}` reaches the static `${fullName(v)}` but its caller holds no slot for it")
    }

  def lengthArgsFor(
      scope: Scope,
      sym: JSymbol.MethodSymbol,
      argLengths: List[Option[p.Term]]
  ): Result[List[p.Term]] =
    scope.lengthParamsOf(sym).traverse { i =>
      argLengths
        .lift(i)
        .flatten
        .failIfEmpty(
          s"`${fullName(sym)}` takes the `length` of `${sym.getParameters.get(i).getSimpleName}`, " +
            "but this call site cannot tell how long the array it passes is"
        )
    }

  def staticRead(scope: Scope, v: JSymbol.VarSymbol): Lower[p.Expr] =
    if (v.getKind == ElementKind.ENUM_CONSTANT)
      enumOrdinal(v).map(o => p.Expr.Alias(p.Term.IntS32Const(o))).lower
    else
      Option(v.getConstValue) match {
        case Some(c) => JavaTyper.typer(v.asType).flatMap(constOf(c, _)).lower
        case None =>
          staticSlot(scope, v).map { (n, tpe) =>
            p.Expr.Index(p.Term.Select(n, Nil, n.tpe), p.Term.IntS32Const(0), tpe)
          }
      }

  private def isReference(t: p.Type): Boolean = t.isPtr || t == p.Type.Nothing

  // reference == is identity, which PolyAST only expresses over integers, so both sides become addresses
  private def referenceCompare(
      scope: Scope,
      l: p.Term,
      r: p.Term
  ): Lower[(p.Term, p.Term)] = for {
    l0 <- nullAgainst(r.tpe, l).lower
    r0 <- nullAgainst(l.tpe, r).lower
    _ <-
      if (l0.tpe.isPtr && r0.tpe.isPtr) ().pure[Lower]
      else s"Cannot compare ${l0.tpe.repr} against ${r0.tpe.repr} by reference".fail.lower
    lc <- coerce(scope, l0, p.Type.IntS64)
    rc <- coerce(scope, r0, p.Type.IntS64)
  } yield (lc, rc)

  def promoteOperands(
      scope: Scope,
      kind: Tree.Kind,
      l: p.Term,
      r: p.Term,
      rtn: p.Type
  ): Lower[(p.Term, p.Term)] = kind match {
    case Tree.Kind.CONDITIONAL_AND | Tree.Kind.CONDITIONAL_OR                                 => (l, r).pure[Lower]
    case Tree.Kind.AND | Tree.Kind.OR | Tree.Kind.XOR if isBoolean(l.tpe) && isBoolean(r.tpe) => (l, r).pure[Lower]
    case Tree.Kind.EQUAL_TO | Tree.Kind.NOT_EQUAL_TO | Tree.Kind.LESS_THAN | Tree.Kind.GREATER_THAN |
        Tree.Kind.LESS_THAN_EQUAL | Tree.Kind.GREATER_THAN_EQUAL =>
      if (isReference(l.tpe) || isReference(r.tpe)) referenceCompare(scope, l, r)
      else if (isBoolean(l.tpe) || isBoolean(r.tpe)) (l, r).pure[Lower]
      else {
        val target = promotedType(l.tpe, r.tpe)
        (coerce(scope, l, target), coerce(scope, r, target)).tupled
      }
    case _ => (coerce(scope, l, rtn), coerce(scope, r, rtn)).tupled
  }

  def zeroOf(tpe: p.Type): Result[p.Term] = Scalar.zero(tpe).failIfEmpty(s"No zero for ${tpe.repr}")

  private def nullAgainst(other: p.Type, self: p.Term): Result[p.Term] =
    if (self.tpe != p.Type.Nothing) self.success
    else
      other match {
        case p.Type.Ptr(comp, space) => p.Term.NullPtrConst(comp, space, p.Region.Opaque).success
        case p.Type.Nothing          => "Cannot compare `null` against `null`".fail
        case other                   => s"Cannot compare `null` against a value of type ${other.repr}".fail
      }

  def countedLoop(scope: Scope, len: p.Term)(
      fill: p.Term.Select => Lower[Unit]
  ): Lower[Unit] = {
    val idx                    = scope.fresh(p.Type.IntS32)
    val idxSel: p.Term.Select  = p.Term.Select(idx, Nil, p.Type.IntS32)
    val more                   = scope.fresh(p.Type.Bool1)
    val moreSel: p.Term.Select = p.Term.Select(more, Nil, p.Type.Bool1)
    for {
      _         <- emit(p.Stmt.Var(idx, Some(p.Expr.Alias(p.Term.IntS32Const(0))), isMutable = true))
      _         <- emit(p.Stmt.Var(more, Some(p.Expr.IntrOp(p.Intr.LogicLt(idxSel, len))), isMutable = true))
      (body, _) <- nested(fill(idxSel))
      _ <- emit(
        p.Stmt.While(
          moreSel,
          body ++ List(
            p.Stmt.Mut(idxSel, p.Expr.IntrOp(p.Intr.Add(idxSel, p.Term.IntS32Const(1), p.Type.IntS32))),
            p.Stmt.Mut(moreSel, p.Expr.IntrOp(p.Intr.LogicLt(idxSel, len)))
          )
        )
      )
    } yield ()
  }

  // new T[n] is zero-filled in Java but Alloc is not
  def allocZeroed(
      scope: Scope,
      comp: p.Type,
      space: p.Type.Space,
      len: p.Term
  ): Lower[p.Term] = (comp match {
    case p.Type.Ptr(s @ p.Type.Struct(_, _), p.Type.Space.Global) =>
      s"Cannot allocate an array of ${s.repr} on the device: its elements are shared references".fail
    case _ => zeroOf(comp)
  }).lower.flatMap { zero =>
    val slot                   = scope.fresh(p.Type.Ptr(comp, space))
    val slotSel: p.Term.Select = p.Term.Select(slot, Nil, slot.tpe)
    for {
      _ <- emit(p.Stmt.Var(slot, Some(p.Expr.Alloc(comp, len, space, p.Region.Opaque))))
      _ <- countedLoop(scope, len)(i => emit(p.Stmt.Update(slotSel, i, zero)))
    } yield slotSel
  }

  def passed(isEntry: Boolean, byReference: Boolean, tpe: p.Type): p.Type =
    if (!isEntry || byReference) referenceTo(tpe) else tpe
}
