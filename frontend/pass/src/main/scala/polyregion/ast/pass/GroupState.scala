package polyregion.ast.pass

import scala.collection.immutable.VectorMap

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*

// XXX keep this header when editing the pass: update it, do not remove it
// work-group state shared by the two lowerings of barrier kernels (GroupRegions, GroupUniform). code is cut into units,
// each run by one lane loop, and a variable used in more than one unit has to outlive the loop that defines it:
//   uniform, immutable value from group constants        ->  one shared scalar written alike by every lane
//   lane-pure immutable value (lid, lid % 16, ...)       ->  recomputed at the start of each unit that reads it
//   anything else used in more than one unit             ->  a per-lane slot in the work-group state, one array per variable
//   address taken with a barrier in scope                ->  a per-lane slot even when used in one unit
// examples:
//   l = lid; barrier(); out[l] = 1                       ->  unit 1 declares l = lid again, no state
//   a = in[lid]; barrier(); out[lid] = a                 ->  a[lid] = in[lid] in unit 0, out[lid] = a[lid] in unit 1
// edge cases:
//   a rematerialised value that divides                  ->  only by a literal other than 0 and -1, so replays cannot trap
//   whole-array assignment to a crossing array           ->  declined, the entry keeps the lane abi
private object GroupState {
  import Barriers.hasBarrier
  import GroupVocabulary.{Base, GroupId, Lanes, Lid, addressOfOwn}

  private val U64     = p.Type.IntU64
  val Bool: p.Type    = p.Type.Bool1
  val G: p.Type.Space = p.Type.Space.Global
  private val Wrapped = "#gf_value"

  def alias(t: p.Term): p.Expr     = p.Expr.Alias(t)
  def intr(op: p.Intr): p.Expr     = p.Expr.IntrOp(op)
  private def u64(v: Long): p.Term = p.Term.IntU64Const(v)

  private def referenced(stmts: List[p.Stmt]): List[String] =
    stmts.flatMap(s =>
      s.collectWhere[p.Stmt] { case p.Stmt.Var(n, _, _) => n.symbol } :::
        s.collectWhere[p.Term] { case p.Term.Select(root, _, _) => root.symbol }
    )

  def scalar(tpe: p.Type): Boolean = tpe match {
    case p.Type.Ptr(_, _) => true
    case t                => t.kind == p.Type.Kind.Integral || t.kind == p.Type.Kind.Fractional
  }

  // variables whose storage is referenced: an address taken, or an array bound to another name
  def addressed(stmts: List[p.Stmt]): Set[String] =
    stmts
      .flatMap(_.collectWhere[p.Expr] {
        case r: p.Expr.RefTo                                             => addressOfOwn(r)
        case p.Expr.Alias(p.Term.Select(root, Nil, p.Type.Arr(_, _, _))) => Some(root.symbol)
      })
      .flatten
      .toSet

  // variables whose address is taken while a later barrier is still in their scope
  def pinned(body: List[p.Stmt]): Set[String] = {
    val referenced = addressed(body)
    def block(stmts: List[p.Stmt]): List[String] = stmts.tails.toList.flatMap {
      case s :: rest =>
        val here = StmtBinders.stripAnnotated(s) match {
          case p.Stmt.Var(n, _, _) if referenced(n.symbol) && rest.exists(hasBarrier(_)) => List(n.symbol)
          case _                                                                         => Nil
        }
        here ::: (StmtBinders.stripAnnotated(s) match {
          case p.Stmt.Cond(_, t, f)      => block(t) ::: block(f)
          case p.Stmt.While(_, b)        => block(b)
          case p.Stmt.ForRange(body = b) => block(b)
          case _                         => Nil
        })
      case Nil => Nil
    }
    block(body).toSet
  }

  def fixed(prepared: GroupVocabulary.Prepared): Set[String] =
    (GroupVocabulary.params(prepared.entry) ::: List(Lanes, GroupId, Base)).map(_.symbol).toSet ++
      prepared.prologue.collect { case p.Stmt.Var(n, _, _) => n.symbol }

  private def fieldPath(defs: Map[p.Sym, p.StructDef], tpe: p.Type, steps: List[p.PathStep]): Boolean = steps match {
    case Nil => true
    case p.PathStep.Field(name) :: rest =>
      tpe match {
        case p.Type.Struct(sym, _) =>
          TypeOps.member(defs, sym, name).exists(m => fieldPath(defs, m.tpe, rest))
        case _ => false
      }
    case _ => false
  }

  def stableTerm(defs: Map[p.Sym, p.StructDef], fix: String => Boolean, bound: String => Boolean)(t: p.Term): Boolean =
    t match {
      case p.Term.Select(root, steps, _) =>
        (steps.isEmpty && bound(root.symbol)) || (fix(root.symbol) && fieldPath(defs, root.tpe, steps))
      case _ => true
    }

  enum Storage {
    case Lane(view: p.Named, comp: p.Type, wrapped: Boolean)
    case Shared
    case Unit
  }

  case class Remat(name: p.Named, init: p.Expr)

  case class Classes(
      crossing: List[p.Named],
      storage: Map[String, Storage],
      wrappers: List[p.StructDef],
      remat: List[Remat]
  )

  private def safeDivisor(t: p.Term): Boolean = Fold.asLong(t).exists(v => v != 0 && v != -1)

  private def total(op: p.Intr): Boolean = op match {
    case p.Intr.Div(_, y, tpe) => tpe.kind != p.Type.Kind.Integral || safeDivisor(y)
    case p.Intr.Rem(_, y, tpe) => tpe.kind != p.Type.Kind.Integral || safeDivisor(y)
    case _                     => true
  }

  def classify(
      prepared: GroupVocabulary.Prepared,
      defs: List[p.StructDef],
      units: Vector[List[p.Stmt]],
      pinned: Set[String]
  ): Either[String, Classes] = {
    val fresh  = prepared.fresh
    val defMap = defs.map(d => d.name -> d).toMap
    val all    = units.flatten.toList

    val declarations = all.flatMap(_.collectWhere[p.Stmt] { case v: p.Stmt.Var => v }).groupBy(_.name.symbol)
    val referencedBy =
      units.zipWithIndex.flatMap((code, k) => referenced(code).distinct.filter(declarations.contains(_)).map(_ -> k))
    val seen = referencedBy.groupMap(_._1)(_._2)
    val used = referencedBy
      .map(_._1)
      .distinct
      .collect {
        case sym if seen(sym).size > 1 || pinned(sym) => declarations(sym).head.name
      }
      .toList

    val written = all
      .flatMap(_.collectWhere[p.Stmt] {
        case p.Stmt.Mut(p.Term.Select(root, steps, _), _) if GroupVocabulary.ownStorage(root, steps) => root.symbol
      })
      .toSet
    val rebound =
      all.flatMap(_.collectWhere[p.Stmt] { case p.Stmt.Mut(p.Term.Select(root, Nil, _), _) => root.symbol }).toSet
    val aliased = addressed(all)
    val fix     = fixed(prepared)

    def uniformExpr(uniform: Set[String])(e: p.Expr): Boolean = e match {
      case p.Expr.RefTo(p.Term.Select(root, Nil, _), Some(idx), _, _, _) =>
        (fix(root.symbol) || uniform(root.symbol)) && stableTerm(defMap, fix, uniform)(idx)
      case other => GroupVocabulary.uniformExpr(stableTerm(defMap, fix, uniform)(_))(other)
    }
    val candidates = declarations.toList.sortBy(_._1).collect {
      case (sym, List(p.Stmt.Var(n, Some(e), _))) if scalar(n.tpe) && !written(sym) && !aliased(sym) && !pinned(sym) =>
        sym -> e
    }
    val uniform = doUntilNotEq(Set.empty[String]) { (_, found) =>
      candidates.foldLeft(found) { case (known, (sym, e)) =>
        if (!known(sym) && uniformExpr(known)(e)) known + sym else known
      }
    }._2

    def pure(replayed: Map[String, p.Expr])(t: p.Term): Boolean = t match {
      case p.Term.Select(root, steps, _) =>
        (steps.isEmpty && (root.symbol == Lid.symbol || uniform(root.symbol) || replayed.contains(root.symbol))) ||
        (fix(root.symbol) && fieldPath(defMap, root.tpe, steps))
      case _ => true
    }
    def replayable(replayed: Map[String, p.Expr])(e: p.Expr): Boolean = e match {
      case p.Expr.Alias(t)                          => pure(replayed)(t)
      case p.Expr.Cast(t, _)                        => pure(replayed)(t)
      case p.Expr.BitCast(t, _)                     => pure(replayed)(t)
      case p.Expr.IntrOp(op)                        => op.terms.forall(pure(replayed)(_)) && total(op)
      case p.Expr.MathOp(op)                        => op.terms.forall(pure(replayed)(_))
      case p.Expr.SizeOf(_) | p.Expr.OffsetOf(_, _) => true
      case _                                        => false
    }
    val replayed: VectorMap[String, p.Expr] = doUntilNotEq(VectorMap.empty[String, p.Expr]) { (_, replayed) =>
      candidates.foldLeft(replayed) { case (accumulated, (sym, e)) =>
        if (!uniform(sym) && !accumulated.contains(sym) && replayable(accumulated)(e)) accumulated + (sym -> e)
        else accumulated
      }
    }._2
    val crossing = used.filterNot(n => replayed.contains(n.symbol))
    val remat    = replayed.toList.map((sym, e) => Remat(declarations(sym).head.name, e))

    val (storageEntries, wrapperEntries) = crossing.map { n =>
      n.tpe match {
        case p.Type.Unit0           => (n.symbol -> Storage.Unit, Nil)
        case _ if uniform(n.symbol) => (n.symbol -> Storage.Shared, Nil)
        case arr: p.Type.Arr =>
          val name = p.Sym(List(s"#gf_lane.${n.symbol}"))
          val comp = p.Type.Struct(name, Nil)
          (
            n.symbol -> Storage.Lane(fresh(s"${n.symbol}#gf_view", p.Type.Ptr(comp, G)), comp, wrapped = true),
            List(p.StructDef(name, Nil, List(p.Named(Wrapped, arr)), Nil))
          )
        case tpe =>
          (n.symbol -> Storage.Lane(fresh(s"${n.symbol}#gf_view", p.Type.Ptr(tpe, G)), tpe, wrapped = false), Nil)
      }
    }.unzip
    val storage = storageEntries.toMap

    val reassigned = crossing.find { n =>
      storage(n.symbol) match {
        case Storage.Lane(_, _, true) =>
          rebound(n.symbol) || declarations(n.symbol).exists {
            case p.Stmt.Var(_, Some(p.Expr.Alias(p.Term.Poison(_))), _) | p.Stmt.Var(_, None, _) => false
            case _                                                                               => true
          }
        case _ => false
      }
    }
    reassigned match {
      case Some(n) => Left(s"the crossing array ${n.symbol} is assigned as a whole")
      case None    => Right(Classes(crossing, storage, wrapperEntries.flatten, remat))
    }
  }

  case class Scope(at: Map[String, p.Named], re: Map[String, p.Named], prelude: List[p.Stmt])

  class Access(prepared: GroupVocabulary.Prepared, classes: Classes) {
    private val fresh   = prepared.fresh
    private val storage = classes.storage
    private val replays = classes.remat.map(r => r.name.symbol -> r).toMap

    val perLane: List[(p.Named, Storage.Lane)] = classes.crossing.flatMap(n =>
      storage(n.symbol) match {
        case s: Storage.Lane => Some(n -> s)
        case _               => None
      }
    )
    private val views = perLane.map((n, s) => n.symbol -> s.view).toMap
    private val unitSites = classes.crossing.collect {
      case n if storage(n.symbol) == Storage.Unit => n.symbol -> fresh(s"${n.symbol}#gf_site", n.tpe)
    }.toMap

    def shared: List[p.Stmt] = classes.crossing.collect {
      case n if storage(n.symbol) == Storage.Shared || storage(n.symbol) == Storage.Unit =>
        p.Stmt.Var(n, None, isMutable = true)
    }

    def scope(code: List[p.Stmt]): Scope = {
      val names        = referenced(code).toSet
      val declaredHere = code.flatMap(_.collectWhere[p.Stmt] { case p.Stmt.Var(n, _, _) => n.symbol }).toSet
      val at = perLane.collect {
        case (n, s) if names(n.symbol) => n.symbol -> fresh(s"${n.symbol}#gf_at", s.view.tpe)
      }.toMap
      val order = Closure
        .reversePostOrder(names.filter(sym => replays.contains(sym) && !declaredHere(sym)).toList.sorted) { sym =>
          replays(sym).init
            .collectWhere[p.Term] { case p.Term.Select(root, _, _) => root.symbol }
            .filter(replays.contains(_))
        }
        .reverse
      val re = order.map(sym => sym -> fresh(s"$sym#gf_re", replays(sym).name.tpe)).toMap
      val prelude = order.map { sym =>
        p.Stmt.Var(re(sym), Some(GroupVocabulary.renameRoots(replays(sym).init, re)))
      }
      Scope(at, re, prelude)
    }

    def slots(scope: Scope): List[p.Stmt] = scope.at.toList.sortBy(_._1).map { (sym, ptr) =>
      val Storage.Lane(view, comp, _) = storage(sym): @unchecked
      p.Stmt.Var(ptr, Some(p.Expr.RefTo(sel(view), Some(sel(Lid)), comp, G, p.Region.Rooted(view))))
    }

    // a uniform control term reads lane 0's copy of a per-lane variable
    def control(t: p.Term): p.Term = t match {
      case s @ p.Term.Select(root, steps, tpe) =>
        views.get(root.symbol).fold(s)(view => p.Term.Select(view, p.PathStep.Deref :: steps, tpe))
      case other => other
    }

    private def rooted(region: p.Region): p.Region = region match {
      case p.Region.Rooted(root) => views.get(root.symbol).fold(region)(p.Region.Rooted(_))
      case other                 => other
    }

    def rewrite[A](a: A, scope: Scope)(using Traversal[A, p.Term], Traversal[A, p.Expr]): A =
      a.modifyAll[p.Term] {
        case s @ p.Term.Select(root, steps, tpe) =>
          scope.at.get(root.symbol) match {
            case Some(ptr) =>
              val prefix = storage(root.symbol) match {
                case Storage.Lane(_, _, true) => List(p.PathStep.Deref, p.PathStep.Field(Wrapped))
                case _                        => List(p.PathStep.Deref)
              }
              p.Term.Select(ptr, prefix ::: steps, tpe)
            case None => scope.re.get(root.symbol).fold(s)(p.Term.Select(_, steps, tpe))
          }
        case p.Term.NullPtrConst(comp, space, region) => p.Term.NullPtrConst(comp, space, rooted(region))
        case other                                    => other
      }.modifyAll[p.Expr] {
        case p.Expr.RefTo(lhs, idx, comp, space, region) => p.Expr.RefTo(lhs, idx, comp, space, rooted(region))
        case p.Expr.Alloc(comp, size, space, region)     => p.Expr.Alloc(comp, size, space, rooted(region))
        case other                                       => other
      }

    def statement(s: p.Stmt, scope: Scope): List[p.Stmt] = {
      def nested(xs: List[p.Stmt]) = xs.flatMap(statement(_, scope))
      s match {
        case p.Stmt.Var(n, init, mut) =>
          storage.get(n.symbol) match {
            case Some(Storage.Lane(_, _, wrapped)) =>
              val slot = rewrite(sel(n), scope)
              (n.tpe, init) match {
                case _ if wrapped => Nil
                case (p.Type.Struct(_, _), None) =>
                  val zero = fresh("#gf_zero", n.tpe)
                  List(p.Stmt.Var(zero, None), p.Stmt.Mut(slot, alias(sel(zero))))
                case (_, None)    => Nil
                case (_, Some(e)) => List(p.Stmt.Mut(slot, rewrite(e, scope)))
              }
            case Some(Storage.Shared) => init.map(e => p.Stmt.Mut(sel(n), rewrite(e, scope))).toList
            case Some(Storage.Unit)   => List(p.Stmt.Var(unitSites(n.symbol), init.map(rewrite(_, scope)), mut))
            case None                 => List(p.Stmt.Var(n, init.map(rewrite(_, scope)), mut))
          }
        case p.Stmt.Mut(lhs, e) => List(p.Stmt.Mut(rewrite(lhs, scope), rewrite(e, scope)))
        case p.Stmt.Update(lhs, idx, v) =>
          List(p.Stmt.Update(rewrite(lhs, scope), rewrite(idx, scope), rewrite(v, scope)))
        case p.Stmt.While(c, b) => List(p.Stmt.While(rewrite(c, scope), nested(b)))
        case p.Stmt.ForRange(i, lb, ub, st, b) =>
          List(p.Stmt.ForRange(i, rewrite(lb, scope), rewrite(ub, scope), rewrite(st, scope), nested(b)))
        case p.Stmt.Cond(c, t, f)                  => List(p.Stmt.Cond(rewrite(c, scope), nested(t), nested(f)))
        case p.Stmt.Return(e)                      => List(p.Stmt.Return(rewrite(e, scope)))
        case p.Stmt.Break | p.Stmt.Cont            => List(s)
        case p.Stmt.Annotated(inner, pos, comment) => statement(inner, scope).map(p.Stmt.Annotated(_, pos, comment))
        case other => throw IllegalStateException(s"GroupFission: unexpected ${other.repr} in a region")
      }
    }

    // the state allocation: `leading` plain u32 arrays first, then one array per per-lane variable, each padded to 64 bytes
    def state(leading: List[p.Type]): (List[p.Stmt], p.Named) = {
      val state   = fresh("#gf_state", p.Type.Ptr(p.Type.IntU8, G))
      val lanes64 = fresh("#gf_lanes64", U64)
      val (starts, total, layout) =
        (leading ::: perLane.map(_._2.comp)).foldLeft(
          (List.empty[p.Term], u64(0): p.Term, Vector.empty[p.Stmt])
        ) { case ((acc, start, layout), comp) =>
          val size    = fresh("#gf_size", U64)
          val bytes   = fresh("#gf_bytes", U64)
          val padded  = fresh("#gf_padded", U64)
          val rounded = fresh("#gf_segment", U64)
          val end     = fresh("#gf_end", U64)
          (
            start :: acc,
            sel(end),
            layout ++ Vector(
              p.Stmt.Var(size, Some(p.Expr.SizeOf(comp))),
              p.Stmt.Var(bytes, Some(intr(p.Intr.Mul(sel(lanes64), sel(size), U64)))),
              p.Stmt.Var(padded, Some(intr(p.Intr.Add(sel(bytes), u64(63), U64)))),
              p.Stmt.Var(rounded, Some(intr(p.Intr.BAnd(sel(padded), u64(-64), U64)))),
              p.Stmt.Var(end, Some(intr(p.Intr.Add(start, sel(rounded), U64))))
            )
          )
        }
      val views = perLane.zip(starts.reverse.drop(leading.size)).flatMap { case ((_, s), start) =>
        val raw = fresh("#gf_raw", state.tpe)
        List(
          p.Stmt.Var(raw, Some(p.Expr.RefTo(sel(state), Some(start), p.Type.IntU8, G, p.Region.Rooted(state)))),
          p.Stmt.Var(s.view, Some(p.Expr.Cast(sel(raw), s.view.tpe)))
        )
      }
      val call = p.Stmt.Var(state, Some(p.Expr.ForeignCall(p.Conventions.HostGroupState, List(total), state.tpe)))
      (p.Stmt.Var(lanes64, Some(p.Expr.Cast(sel(Lanes), U64))) :: layout.toList ::: List(call) ::: views, state)
    }
  }
}
