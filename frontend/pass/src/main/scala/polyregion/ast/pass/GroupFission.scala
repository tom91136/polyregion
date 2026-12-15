package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *}
import polyregion.ast.Traversal.*

// XXX keep this header when editing the pass: update it, do not remove it
// picks the host launch ABI of an offload entry and lowers work-group kernels to one call per group.
// the choice is recorded as `#host_abi:<entry>` program metadata, which the backend exports next to the entry:
//   flat   (1)  the kernel cannot observe the group (no barrier, local array, or local/group id or size), so the
//               launcher runs one task per work-item and the body is untouched
//   group  (2)  the kernel observes the group: local arrays are hoisted once above lane loops that replace the
//               work-item, with local and global ids rewritten to the lane index. barrier-free kernels get one lane
//               loop; barrier kernels whose barriers all lanes reach together get one lane loop per barrier-free stretch
//               (GroupUniform), others are split into regions run by a per-lane state machine (GroupRegions)
//   lane   (0)  one thread per work-item (the default for an absent symbol): kernels whose lanes wait on each other
//               and kernels the lane loops cannot express
// examples:
//   out[global_id] = f(x)                       ->  unchanged, flat
//   var s: Local[F32 x 64]; s[local_id] = v     ->  var s; for lid in 0 until local_size { s[lid] = v }, group
//   s[lid] = v; barrier(); out[lid] = s[lid ^ 1] ->  two lane loops, group
//   while (volatile_load(flag) == 0) {}         ->  unchanged, lane, plus a `#host_abi_note:` entry
// edge cases:
//   early return in a lane       ->  an exit flag fences the rest of the lane body (shared with FnInline)
//   parameter written by a lane  ->  copied into a lane-private variable first
//   by-value array parameter written by a lane  ->  declined, keeps the lane abi
//   value-returning entry        ->  lane
//   re-run on a marked entry     ->  unchanged
// an entry reaching this pass must be fully lowered: no calls, exceptions, assertions, remote operations or group
// collectives, and barriers only in the `var _ = barrier()` form
object GroupFission extends ProgramPass {
  import Barriers.{hasBarrier, isBarrier}
  import GroupVocabulary.{
    Base,
    Global,
    GroupId,
    Groups,
    Lanes,
    Lid,
    Prepared,
    U32,
    addressOfOwn,
    ownStorage,
    params,
    renameRoots,
    u32
  }

  override def phase: p.Pass.Phase = p.Pass.Phase.PostMono

  private enum Abi(val value: Int) {
    case Lane  extends Abi(0)
    case Flat  extends Abi(1)
    case Group extends Abi(2)
  }

  private def spec(op: p.Spec): p.Expr = p.Expr.SpecOp(op)

  private val Exit     = p.Named("#gf_exit", p.Type.Bool1)
  private val Reserved = List(Lanes, GroupId, Base, Groups, Global, Lid, Exit)

  @SuppressWarnings(Array("scalafix:BannedSyntax.product-traversal"))
  private def constructName(x: Any): String = x match {
    case product: Product => product.productPrefix
    case other            => other.toString
  }

  private def checkInvariants(entry: p.Function): Unit = {
    def fail(construct: String): Nothing =
      throw IllegalStateException(s"GroupFission: ${entry.name.repr}: $construct must be lowered before this pass")
    entry.collectAll[p.Stmt].foreach {
      case s @ (_: p.Stmt.Try | _: p.Stmt.Raise | p.Stmt.Rethrow) => fail(s"Stmt.${constructName(s)}")
      case _                                                      => ()
    }
    val exprs = entry.collectAll[p.Expr]
    exprs.foreach {
      case p.Expr.Invoke(_, _, _, _, _) => fail("Expr.Invoke")
      case p.Expr.SpecOp(op) =>
        op match {
          case p.Spec.Assert(_, _) | p.Spec.GpuGroupReduce(_, _, _) | p.Spec.GpuGroupInclusiveScan(_, _, _) |
              p.Spec.GpuGroupExclusiveScan(_, _, _) | p.Spec.RemoteLaunch(_, _, _, _, _, _, _, _, _, _, _) |
              p.Spec.RemoteAlloc(_, _) | p.Spec.RemoteTempAlloc(_, _) | p.Spec.RemoteFree(_, _) |
              p.Spec.RemoteMemcpy(_, _, _, _, _) | p.Spec.RemoteSync(_) | p.Spec.RemoteExtent(_, _, _) =>
            fail(s"Spec.${constructName(op)}")
          case _ => ()
        }
      case _ => ()
    }
    val total = exprs.count { case p.Expr.SpecOp(op) => isBarrier(op); case _ => false }
    val declared = entry.collectAll[p.Stmt].count {
      case p.Stmt.Var(_, Some(p.Expr.SpecOp(op)), _) => isBarrier(op)
      case _                                         => false
    }
    if (total != declared) fail("a barrier outside a variable initialiser")
  }

  private def isLocalArray(tpe: p.Type): Boolean = tpe match {
    case p.Type.Arr(_, _, p.Type.Space.Local) => true
    case _                                    => false
  }

  private def observesGroup(entry: p.Function): Boolean =
    entry.collectAll[p.Expr].exists {
      case p.Expr
            .SpecOp(p.Spec.GpuLocalIdx(_) | p.Spec.GpuLocalSize(_) | p.Spec.GpuGroupIdx(_) | p.Spec.GpuGroupSize(_)) =>
        true
      case p.Expr.Alloc(space = p.Type.Space.Local) => true
      case p.Expr.RefTo(space = p.Type.Space.Local) => true
      case _                                        => false
    } || entry.collectAll[p.Type].exists {
      case p.Type.Ptr(_, p.Type.Space.Local) => true
      case tpe                               => isLocalArray(tpe)
    }

  // a local or global id whose dimension is not a literal cannot be rewritten to the lane index
  private def rewritable(entry: p.Function): Boolean =
    entry.collectAll[p.Expr].forall {
      case p.Expr.SpecOp(p.Spec.GpuLocalIdx(dim))  => Fold.asLong(dim).isDefined
      case p.Expr.SpecOp(p.Spec.GpuGlobalIdx(dim)) => Fold.asLong(dim).isDefined
      case _                                       => true
    }

  private def isDimZero(dim: p.Term): Boolean = Fold.asLong(dim).contains(0L)

  // makes every declared symbol unique so hoisted declarations cannot be captured or merged by shadowing
  private def uniquify(entry: p.Function): List[p.Stmt] = {
    val supply = NameSupply((params(entry) ::: Reserved).map(_.symbol))

    type Env = Map[p.Named, p.Named]

    def declare(n: p.Named, env: Env): (p.Named, Env) =
      supply.fresh(n.symbol) match {
        case n.symbol => (n, env - n)
        case symbol =>
          val fresh = n.copy(symbol = symbol)
          (fresh, env + (n -> fresh))
      }

    def renamed(env: Env)(n: p.Named): p.Named = env.getOrElse(n, n)
    def rooted(env: Env)(region: p.Region): p.Region = region match {
      case p.Region.Rooted(root) => p.Region.Rooted(renamed(env)(root))
      case other                 => other
    }

    def sub[A](a: A, env: Env)(using Traversal[A, p.Term], Traversal[A, p.Expr]): A =
      if (env.isEmpty) a
      else
        a.modifyAll[p.Term] {
          case p.Term.Select(root, steps, tpe)          => p.Term.Select(renamed(env)(root), steps, tpe)
          case p.Term.NullPtrConst(comp, space, region) => p.Term.NullPtrConst(comp, space, rooted(env)(region))
          case other                                    => other
        }.modifyAll[p.Expr] {
          case p.Expr.RefTo(lhs, idx, comp, space, region) => p.Expr.RefTo(lhs, idx, comp, space, rooted(env)(region))
          case p.Expr.Alloc(comp, size, space, region)     => p.Expr.Alloc(comp, size, space, rooted(env)(region))
          case other                                       => other
        }

    def block(stmts: List[p.Stmt], env: Env): List[p.Stmt] =
      stmts
        .foldLeft((List.empty[p.Stmt], env)) { case ((done, scope), s) =>
          val (out, next) = stmt(s, scope)
          (out :: done, next)
        }
        ._1
        .reverse

    def stmt(s: p.Stmt, env: Env): (p.Stmt, Env) = s match {
      case p.Stmt.Var(n, init, mut) =>
        val (renamed, next) = declare(n, env)
        (p.Stmt.Var(renamed, init.map(sub[p.Expr](_, env)), mut), next)
      case p.Stmt.Mut(lhs, rhs) => (p.Stmt.Mut(sub[p.Term.Select](lhs, env), sub[p.Expr](rhs, env)), env)
      case p.Stmt.Update(lhs, idx, v) =>
        (p.Stmt.Update(sub[p.Term.Select](lhs, env), sub[p.Term](idx, env), sub[p.Term](v, env)), env)
      case p.Stmt.While(c, b)         => (p.Stmt.While(sub[p.Term](c, env), block(b, env)), env)
      case p.Stmt.Cond(c, t, f)       => (p.Stmt.Cond(sub[p.Term](c, env), block(t, env), block(f, env)), env)
      case p.Stmt.Return(e)           => (p.Stmt.Return(sub[p.Expr](e, env)), env)
      case p.Stmt.Break | p.Stmt.Cont => (s, env)
      case p.Stmt.ForRange(i, lb, ub, st, b) =>
        val (renamed, next) = declare(i, env)
        (
          p.Stmt.ForRange(renamed, sub[p.Term](lb, env), sub[p.Term](ub, env), sub[p.Term](st, env), block(b, next)),
          env
        )
      case p.Stmt.Annotated(inner, pos, comment) =>
        val (out, next) = stmt(inner, env)
        (p.Stmt.Annotated(out, pos, comment), next)
      case other => throw IllegalStateException(s"GroupFission: unexpected ${constructName(other)} while renaming")
    }

    block(entry.body, Map.empty)
  }

  private def hoistLocals(body: List[p.Stmt]): (List[p.Stmt], List[p.Stmt]) = {
    val hoisted = List.newBuilder[p.Stmt]
    def go(stmts: List[p.Stmt]): List[p.Stmt] = {
      val out = List.newBuilder[p.Stmt]
      stmts.foreach {
        case p.Stmt.Var(n, init, mut) if isLocalArray(n.tpe) =>
          hoisted += p.Stmt.Var(n, None, mut)
          out ++= init.map(p.Stmt.Mut(sel(n), _))
        case p.Stmt.Cond(c, t, f)                  => out += p.Stmt.Cond(c, go(t), go(f))
        case p.Stmt.While(c, b)                    => out += p.Stmt.While(c, go(b))
        case p.Stmt.ForRange(i, lb, ub, st, b)     => out += p.Stmt.ForRange(i, lb, ub, st, go(b))
        case p.Stmt.Annotated(inner, pos, comment) => out ++= go(List(inner)).map(p.Stmt.Annotated(_, pos, comment))
        case other                                 => out += other
      }
      out.result()
    }
    val rest = go(body)
    (hoisted.result(), rest)
  }

  private def rewriteIds(body: List[p.Stmt]): (List[p.Stmt], Set[p.Named]) = {
    val used = body
      .collectWhere[p.Expr] {
        case p.Expr.SpecOp(p.Spec.GpuGlobalIdx(dim)) if isDimZero(dim)  => Base
        case p.Expr.SpecOp(p.Spec.GpuGroupIdx(dim)) if isDimZero(dim)   => GroupId
        case p.Expr.SpecOp(p.Spec.GpuGroupSize(dim)) if isDimZero(dim)  => Groups
        case p.Expr.SpecOp(p.Spec.GpuGlobalSize(dim)) if isDimZero(dim) => Global
        case p.Expr.SpecOp(p.Spec.GpuLocalSize(dim)) if isDimZero(dim)  => Lanes
      }
      .toSet
    val out = body.modifyAll[p.Expr] {
      case p.Expr.SpecOp(p.Spec.GpuLocalIdx(dim)) if isDimZero(dim) => p.Expr.Alias(sel(Lid))
      case p.Expr.SpecOp(p.Spec.GpuGlobalIdx(dim)) if isDimZero(dim) =>
        p.Expr.IntrOp(p.Intr.Add(sel(Base), sel(Lid), U32))
      case p.Expr.SpecOp(p.Spec.GpuGroupIdx(dim)) if isDimZero(dim)   => p.Expr.Alias(sel(GroupId))
      case p.Expr.SpecOp(p.Spec.GpuGroupSize(dim)) if isDimZero(dim)  => p.Expr.Alias(sel(Groups))
      case p.Expr.SpecOp(p.Spec.GpuGlobalSize(dim)) if isDimZero(dim) => p.Expr.Alias(sel(Global))
      case p.Expr.SpecOp(p.Spec.GpuLocalSize(dim)) if isDimZero(dim)  => p.Expr.Alias(sel(Lanes))
      case other                                                      => other
    }
    (out, used)
  }

  // a field of a captured struct is the same in every lane, so it is read once instead of once per lane iteration
  private def hoistCaptures(
      entry: p.Function,
      body: List[p.Stmt],
      fresh: (String, p.Type) => p.Named
  ): (List[p.Stmt], List[p.Stmt]) = {
    val roots = params(entry).map(_.symbol).toSet
    val hoistable: PartialFunction[p.Term, (p.Named, List[p.PathStep], p.Type)] = {
      case p.Term.Select(root, steps, tpe)
          if roots(root.symbol) && steps.nonEmpty && steps.forall {
            case p.PathStep.Field(_) => true
            case _                   => false
          } &&
            GroupState.scalar(tpe) =>
        (root, steps, tpe)
    }
    val keys  = body.collectWhere[p.Term](hoistable).distinctBy((root, steps, _) => (root, steps))
    val names = keys.map((root, steps, tpe) => (root, steps) -> fresh("#gf_field", tpe)).toMap
    val out = body.modifyAll[p.Term] {
      case term if hoistable.isDefinedAt(term) =>
        val (root, steps, tpe) = hoistable(term)
        p.Term.Select(names((root, steps)), Nil, tpe)
      case other => other
    }
    val decls = keys.map { case (root, steps, tpe) =>
      p.Stmt.Var(names((root, steps)), Some(p.Expr.Alias(p.Term.Select(root, steps, tpe))))
    }
    (decls, out)
  }

  @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
  private def laneBody(body: List[p.Stmt]): List[p.Stmt] = {
    var discards = 0L
    def onReturn(e: p.Expr): List[p.Stmt] = e match {
      case p.Expr.Alias(_) => Nil
      case other =>
        discards += 1
        List(p.Stmt.Var(p.Named(s"#gf_ret_$discards", p.Type.Unit0), Some(other)))
    }
    val (stmts, last) = body.lastOption match {
      case Some(p.Stmt.Return(e)) => (body.init, onReturn(e))
      case _                      => (body, Nil)
    }
    if (!stmts.exists(ReturnUnwind.containsReturn(_))) stmts ::: last
    else {
      val exit = sel(Exit)
      val tail = if (last.isEmpty) Nil else List(p.Stmt.Cond(exit, Nil, last))
      p.Stmt.Var(Exit, Some(p.Expr.Alias(p.Term.Bool1Const(false))), isMutable = true) ::
        ReturnUnwind(stmts, exit, onReturn(_), () => p.Named(s"#gf_pending_$discards", p.Type.Bool1)) ::: tail
    }
  }

  // a work-group call shares the entry parameters between lanes, so a lane that writes one gets its own copy
  private def privatise(
      entry: p.Function,
      body: List[p.Stmt],
      fresh: (String, p.Type) => p.Named
  ): Either[String, List[p.Stmt]] = {
    val written = body.flatMap(_.collectWhere[p.Stmt] {
      case p.Stmt.Mut(p.Term.Select(root, steps, _), _) if ownStorage(root, steps) => root.symbol
      case p.Stmt.Update(p.Term.Select(root, steps, tpe), _, _) if !tpe.isPtr && !steps.contains(p.PathStep.Deref) =>
        root.symbol
    }) ::: body.flatMap(_.collectWhere[p.Expr] { case r: p.Expr.RefTo => addressOfOwn(r) }).flatten
    val writtenSet = written.toSet
    val copies     = params(entry).filter(n => writtenSet(n.symbol))
    if (copies.exists(_.tpe.isArr))
      Left("a lane writes a by-value array parameter")
    else if (copies.isEmpty) Right(body)
    else {
      val env  = copies.map(n => n.symbol -> fresh(s"${n.symbol}#gf_lane", n.tpe)).toMap
      val init = copies.map(n => p.Stmt.Var(env(n.symbol), Some(p.Expr.Alias(sel(n))), isMutable = true))
      Right(init ::: renameRoots(body, env))
    }
  }

  private def prepare(entry: p.Function): Either[String, Prepared] = {
    val renamed = uniquify(entry)
    val taken =
      Set
        .from(params(entry).map(_.symbol) ::: Reserved.map(_.symbol)) ++ StmtBinders.declarations(renamed).map(_.symbol)
    val supply                                      = NameSupply(taken)
    val suffixes                                    = Iterator.from(0)
    def fresh(prefix: String, tpe: p.Type): p.Named = p.Named(supply.fresh(s"$prefix${suffixes.next()}"), tpe)
    privatise(entry, renamed, fresh(_, _)).map { body =>
      val (locals, rest)      = hoistLocals(body)
      val (identified, ids)   = rewriteIds(rest)
      val (fields, rewritten) = hoistCaptures(entry, identified, fresh(_, _))
      val groupId             = ids(GroupId) || ids(Base)
      val reads = List(
        Option.when(groupId)(p.Stmt.Var(GroupId, Some(spec(p.Spec.GpuGroupIdx(u32(0)))))),
        Option.when(ids(Base))(p.Stmt.Var(Base, Some(p.Expr.IntrOp(p.Intr.Mul(sel(GroupId), sel(Lanes), U32))))),
        Option.when(ids(Groups))(p.Stmt.Var(Groups, Some(spec(p.Spec.GpuGroupSize(u32(0)))))),
        Option.when(ids(Global))(p.Stmt.Var(Global, Some(spec(p.Spec.GpuGlobalSize(u32(0))))))
      ).flatten
      Prepared(
        entry,
        locals ::: p.Stmt.Var(Lanes, Some(spec(p.Spec.GpuLocalSize(u32(0))))) :: reads ::: fields,
        rewritten,
        fresh(_, _)
      )
    }
  }

  private def checkHoisted(entry: p.Function, driver: List[p.Stmt]): Unit =
    driver
      .flatMap(_.collectAll[p.Stmt])
      .collectFirst { case v @ p.Stmt.Var(n, _, _) if isLocalArray(n.tpe) => v }
      .foreach(v =>
        throw IllegalStateException(s"GroupFission: ${entry.name.repr}: local array ${v.name.repr} was not hoisted")
      )

  private def toGroup(entry: p.Function, prepared: Prepared): p.Function = {
    val loop = p.Stmt.ForRange(Lid, u32(0), sel(Lanes), u32(1), laneBody(prepared.body))
    checkHoisted(entry, List(loop))
    entry.copy(body = prepared.prologue ::: List(loop, p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))))
  }

  private def position(pos: Option[p.SourcePosition]): String =
    pos.fold("")(x => s" at ${x.file}:${x.line}${x.col.fold("")(c => s":$c")}")

  override def apply(program: p.Program, log: Log): p.Program = lower(program, log, uniform = true)

  def lower(program: p.Program, log: Log, uniform: Boolean): p.Program = program.entry match {
    case Some(entry)
        if entry.convention == p.CallConvention.OffloadEntry &&
          !program.metadata.exists(_.key == p.Conventions.HostAbiMeta + entry.name.fqcn) =>
      checkInvariants(entry)
      val name = entry.name.fqcn
      def marked(f: p.Function, abi: Abi, extra: List[p.MetaEntry] = Nil, defs: List[p.StructDef] = Nil) =
        program.copy(
          entry = Some(f),
          defs = program.defs ::: defs,
          metadata = program.metadata ::: p.MetaEntry(p.Conventions.HostAbiMeta + name, abi.value.toString) :: extra
        )
      def declined(reason: String) = {
        log.info(s"$name: $reason, lane abi")
        marked(entry, Abi.Lane)
      }
      WaitLoops.find(entry) match {
        case Some(pos) =>
          val note =
            s"kernel $name: loop${position(pos)} waits on a volatile or atomic value; launching with one thread per lane"
          log.info(note)
          marked(entry, Abi.Lane, List(p.MetaEntry(p.Conventions.HostAbiNoteMeta + name, note)))
        case None if !entry.body.exists(hasBarrier(_)) && !observesGroup(entry) =>
          log.info(s"$name: no group structure observed, flat abi")
          marked(entry, Abi.Flat)
        case None if entry.rtn != p.Type.Unit0 || !rewritable(entry) => declined("lane loops cannot express the entry")
        case None if entry.body.exists(hasBarrier(_)) =>
          prepare(entry).flatMap { prepared =>
            val fissioned = if (uniform) GroupUniform(prepared, program.defs) else Left("disabled")
            fissioned match {
              case Right(lowered) =>
                log.info(s"$name: barriers agree across lanes, ${lowered.regions} lane loops")
                Right(lowered)
              case Left(reason) =>
                if (uniform) log.info(s"$name: $reason, region machine")
                GroupRegions(prepared, program.defs).map { lowered =>
                  log.info(s"$name: split into ${lowered.regions} regions")
                  lowered
                }
            }
          } match {
            case Left(reason) => declined(reason)
            case Right(lowered) =>
              checkHoisted(entry, lowered.driver)
              marked(entry.copy(body = lowered.prologue ::: lowered.driver), Abi.Group, defs = lowered.defs)
          }
        case None =>
          prepare(entry) match {
            case Left(reason) => declined(reason)
            case Right(prepared) =>
              log.info(s"$name: lowered to one call per work-group")
              marked(toGroup(entry, prepared), Abi.Group)
          }
      }
    case _ => program
  }
}
