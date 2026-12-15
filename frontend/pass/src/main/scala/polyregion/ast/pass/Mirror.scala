package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *}
import polyregion.ast.PolyAST.Conventions.RuntimeAbi

object Mirror {
  val PreludeName: String  = p.Conventions.Reflect.MirrorPrelude
  val PostludeName: String = p.Conventions.Reflect.MirrorPostlude
}

// XXX keep this header when editing the pass: update it, do not remove it
// appends host prelude/postlude functions that deep-mirror a pointer capture to the device and read mutations
// back, walking the capture struct field-by-field and emitting SMA mirror ABI calls; every pointer field is
// null-guarded so only live pointers are mirrored/patched
// examples:
//   no capture struct       ->  prelude: alloc(capture); postlude: read_alloc(capture)
//   struct { int *p; }      ->  d = ensure_min(p, sizeof int); patch(remote, offsetof p, d)     // read_alloc(p)
//   struct { float **pp; }  ->  d = ensure_deep(pp, depth); patch(...)                          // read_deep(pp, depth)
//   struct { Node *n; }     ->  pool_reset; pool_ptr(self-offsets); mirror_graph(n); patch(...) // read_graph(n)
//   struct { Inner *q; }    ->  ensure(q); patch(...); for k in pointee_bytes/sizeof Inner: mirror q[k] fields
//   struct { Inner v; }     ->  recurse v's pointer fields at offsetof v, no patch (inline value)
// edge cases:
//   null pointer field          ->  guarded out, not mirrored or patched
//   already-seen struct sym     ->  not recursed (cycle/dup guard via seen set)
//   scalar pointee, O3-reused   ->  ensure_min floors at AST size so a stale-small reflect record can't truncate
//   array-of-structs pointee    ->  element count = max(pointee_bytes / sizeof elem, min(pointee_bytes, 1))
//   postlude read-alloc dedup   ->  visit_clear resets the visited set per postlude
//   union with a tag            ->  pointer members walked only while the host-side tag selects them
//   read-only member            ->  ensured read-only, and not read back
case class Mirror(id: String = "") extends ProgramPass derives PassArgCodec {

  override def phase: p.Pass.Phase = p.Pass.Phase.PostMono

  private def captureStruct(program: p.Program): Option[(p.Type.Struct, p.StructDef)] =
    program.entry.flatMap(captureRoot(_)).flatMap((_, s) => program.defs.find(_.name == s.name).map(s -> _))

  def apply(program: p.Program, log: Log): p.Program = {
    val capture = p.Named("capture", BytePtr)
    val size    = p.Named("size", U64)
    val walk    = MirrorWalk(program)
    import walk.*

    val (remote, remoteDecl) =
      vlet("remote", U64, call(RuntimeAbi.SmaAlloc, List(sel(capture), sel(size), p.Term.IntS32Const(0)), U64))

    val (preludeFn, postludeFn) = captureStruct(program) match {
      case None =>
        val m           = hostFn(preludeName(id), U64, List(remoteDecl, p.Stmt.Return(p.Expr.Alias(sel(remote)))))
        val (_, rdDecl) = vlet("#d", p.Type.Unit0, call(RuntimeAbi.SmaReadAlloc, List(sel(capture)), p.Type.Unit0))
        val u = hostFn(postludeName(id), p.Type.Unit0, List(rdDecl, p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))))
        (m, u)

      case Some((structTpe, sdef)) =>
        val capturePtr = p.Type.Ptr(structTpe, p.Type.Space.Global)

        val (typed, typedDecl) = typedCapture(capture, capturePtr)
        val mirrorFields =
          mirror(
            MirrorTarget(sel(remote), p.Term.IntU64Const(0L)),
            typed,
            Nil,
            sdef,
            structTpe,
            "c",
            Set(sdef.name)
          )
        val m = hostFn(
          preludeName(id),
          U64,
          remoteDecl :: typedDecl :: mirrorFields ::: List(p.Stmt.Return(p.Expr.Alias(sel(remote))))
        )

        val (utyped, utypedDecl) = typedCapture(capture, capturePtr)
        // clear the visited set so read_alloc dedups within this postlude only
        val (_, vcDecl)    = vlet("#vc", p.Type.Unit0, call(RuntimeAbi.SmaVisitClear, Nil, p.Type.Unit0))
        val readbackFields = readback(utyped, Nil, sdef, "c", Set(sdef.name))
        val u = hostFn(
          postludeName(id),
          p.Type.Unit0,
          utypedDecl :: vcDecl :: readbackFields ::: List(p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const)))
        )
        (m, u)
    }

    program.copy(functions = program.functions ::: List(preludeFn, postludeFn))
  }
}

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
case class MirrorTarget(base: p.Term, offset: p.Term)

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
private case class EnsureCall(rw: String, ro: String) {
  def apply(readOnly: Boolean): String = if (readOnly) ro else rw
}

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
private val EnsureDeep = EnsureCall(RuntimeAbi.SmaEnsureDeep, RuntimeAbi.SmaEnsureDeepRO)
@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
private val EnsureMin = EnsureCall(RuntimeAbi.SmaEnsureMin, RuntimeAbi.SmaEnsureMinRO)
@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
private val Ensure = EnsureCall(RuntimeAbi.SmaEnsure, RuntimeAbi.SmaEnsureRO)

@SuppressWarnings(Array("bonsai:data-clump", "scalafix:FilenameConventions.top-level-filename"))
class MirrorWalk(program: p.Program) {

  private val defsByName = program.defs.distinctBy(_.name).map(d => d.name -> d).toMap

  private def add(a: p.Term, b: p.Term): p.Expr                = p.Expr.IntrOp(p.Intr.Add(a, b, U64))
  private def u64v(name: String, e: p.Expr): (p.Named, p.Stmt) = vlet(name, U64, e)
  private def scaled(name: String, k: p.Named, size: Long): (p.Named, p.Stmt) =
    u64v(name, p.Expr.IntrOp(p.Intr.Mul(sel(k), p.Term.IntU64Const(size), U64)))
  private def hostRef(name: String, root: p.Named, steps: List[p.PathStep], tpe: p.Type): (p.Named, p.Stmt) =
    vlet(
      name,
      p.Type.Ptr(tpe, p.Type.Space.Global),
      p.Expr.RefTo(p.Term.Select(root, steps, tpe), None, tpe, p.Type.Space.Global, p.Region.Opaque)
    )

  private def fieldTarget(
      target: MirrorTarget,
      structTpe: p.Type,
      mn: String,
      tag: String
  ): (List[p.Stmt], MirrorTarget) = {
    val (ofn, ofDecl)  = u64v(s"of_$tag", p.Expr.OffsetOf(structTpe, mn))
    val (off, offDecl) = u64v(s"off_$tag", add(target.offset, sel(ofn)))
    List(ofDecl, offDecl) -> target.copy(offset = sel(off))
  }

  private def hostArrayOf(hostRoot: p.Named, steps: List[p.PathStep], arr: p.Type.Arr, tag: String): (p.Named, p.Stmt) =
    vlet(
      s"ah_$tag",
      p.Type.Ptr(arr, p.Type.Space.Global),
      p.Expr.RefTo(p.Term.Select(hostRoot, steps, arr), None, arr, p.Type.Space.Global, p.Region.Opaque)
    )

  // shared per-pointer-field preamble: bind fp/fpi/nn/fp8 for `hostRoot.steps.mn` and null-guard `inner`
  // (which gets the field pointer + its byte-ptr cast) in a Cond on non-null
  def ptrFieldGuard(
      hostRoot: p.Named,
      steps: List[p.PathStep],
      tag: String,
      comp: p.Type,
      space: p.Type.Space
  )(inner: (p.Named, p.Named) => List[p.Stmt]): List[p.Stmt] = {
    val ptrTpe = p.Type.Ptr(comp, space)
    val (fp, fpDecl) =
      vlet(s"fp_$tag", ptrTpe, p.Expr.Alias(p.Term.Select(hostRoot, steps, ptrTpe)))
    val (fpi, fpiDecl) = u64v(s"fpi_$tag", p.Expr.Cast(sel(fp), U64))
    val (nn, nnDecl) = vlet(s"nn_$tag", p.Type.Bool1, p.Expr.IntrOp(p.Intr.LogicNeq(sel(fpi), p.Term.IntU64Const(0L))))
    val (fp8, fp8Decl) = vlet(s"fp8_$tag", BytePtr, p.Expr.Cast(sel(fp), BytePtr))
    List(fpDecl, fpiDecl, nnDecl, p.Stmt.Cond(sel(nn), fp8Decl :: inner(fp, fp8), Nil))
  }

  def structDefOf(sym: p.Sym): Option[p.StructDef] = defsByName.get(sym)

  def hasPointers(sym: p.Sym, seen: Set[p.Sym]): Boolean = structHasPointers(defsByName, sym, seen)
  def pointeeBearing(comp: p.Type): Boolean = comp match {
    case s: p.Type.Struct => hasPointers(s.name, Set.empty)
    case _                => false
  }
  def ptrDepth(t: p.Type): Int = t match {
    case p.Type.Ptr(comp, _) => 1 + ptrDepth(comp)
    case _                   => 0
  }

  // a tagged union's pointer members are only walked while its discriminant, read from the host bytes, selects them
  @SuppressWarnings(Array("bonsai:linear-in-loop"))
  private def whenTagMatches(hostRoot: p.Named, hostSteps: List[p.PathStep], sdef: p.StructDef, prefix: String)(
      f: p.Named => List[p.Stmt]
  ): List[p.Stmt] = sdef.unionTag match {
    case None => sdef.members.flatMap(f)
    case Some(tag) =>
      val structTpe = p.Type.Struct(sdef.name, Nil)
      val tagName   = s"${prefix}_#tag"
      val base: (List[p.Stmt], p.Term) = hostSteps match {
        case Nil => Nil -> sel(hostRoot)
        case _ =>
          val (ref, refDecl) = hostRef(s"${tagName}_ref", hostRoot, hostSteps, structTpe)
          List(refDecl) -> sel(ref)
      }
      val (bytes, bytesDecl) = vlet(s"${tagName}_bytes", BytePtr, p.Expr.Cast(base._2, BytePtr))
      val loads = (0 until tag.widthInBytes).toList.map { i =>
        val (b, bDecl) =
          vlet(
            s"${tagName}_b$i",
            p.Type.IntU8,
            p.Expr.Index(sel(bytes), p.Term.IntU64Const((tag.offsetInBytes + i).toLong), p.Type.IntU8)
          )
        val (w, wDecl)   = u64v(s"${tagName}_w$i", p.Expr.Cast(sel(b), U64))
        val (sh, shDecl) = u64v(s"${tagName}_s$i", p.Expr.IntrOp(p.Intr.BSL(sel(w), p.Term.IntU64Const(8L * i), U64)))
        (List(bDecl, wDecl, shDecl), sel(sh))
      }
      val (word, wordDecls) = loads.tail.foldLeft((loads.head._2: p.Term, loads.head._1)) {
        case ((acc, decls), (more, term)) =>
          val (or, orDecl) = u64v(s"${tagName}_or${decls.size}", p.Expr.IntrOp(p.Intr.BOr(acc, term, U64)))
          (sel(or), decls ::: more ::: List(orDecl))
      }
      val (masked, maskedDecl) =
        u64v(s"${tagName}_m", p.Expr.IntrOp(p.Intr.BAnd(word, p.Term.IntU64Const(tag.mask), U64)))
      val value = p.Term.IntU64Const(tag.value)
      val test = tag.test match {
        case p.UnionTag.Test.Eq => p.Intr.LogicEq(sel(masked), value)
        case p.UnionTag.Test.Ne => p.Intr.LogicNeq(sel(masked), value)
        case p.UnionTag.Test.Lt => p.Intr.LogicLt(sel(masked), value)
        case p.UnionTag.Test.Ge => p.Intr.LogicGte(sel(masked), value)
      }
      val (live, liveDecl) = vlet(s"${tagName}_live", p.Type.Bool1, p.Expr.IntrOp(test))
      base._1 ::: bytesDecl :: wordDecls ::: List(maskedDecl, liveDecl) ::: sdef.members.flatMap { m =>
        val stmts = f(m)
        if (stmts.isEmpty || !typeHasPointers(defsByName, m.tpe, Set.empty)) stmts
        else List(p.Stmt.Cond(sel(live), stmts, Nil))
      }
  }

  @SuppressWarnings(Array("bonsai:complexity"))
  def mirror(
      target: MirrorTarget,
      hostRoot: p.Named,
      hostSteps: List[p.PathStep], //
      sdef: p.StructDef,
      structTpe: p.Type,
      prefix: String,
      seen: Set[p.Sym],
      readOnly: Boolean = false
  ): List[p.Stmt] = whenTagMatches(hostRoot, hostSteps, sdef, prefix) { m =>
    val mn         = m.symbol
    val tag        = s"${prefix}_$mn"
    val memberIsRO = readOnly || sdef.readOnlyMembers.contains(mn)
    m.tpe match {
      case p.Type.Ptr(comp, space) =>
        val (offset, nested) = fieldTarget(target, structTpe, mn, tag)
        offset ::: mirrorPointer(
          nested,
          hostRoot,
          hostSteps :+ p.PathStep.Field(mn),
          comp,
          space,
          tag,
          seen,
          memberIsRO
        )
      case s: p.Type.Struct if !seen(s.name) && hasPointers(s.name, Set.empty) =>
        val (offset, nested) = fieldTarget(target, structTpe, mn, tag)
        structDefOf(s.name).toList.flatMap(d =>
          offset ::: mirror(
            nested,
            hostRoot,
            hostSteps :+ p.PathStep.Field(mn),
            d,
            m.tpe,
            tag,
            seen + s.name,
            memberIsRO
          )
        )
      case arr: p.Type.Arr if typeHasPointers(defsByName, arr, Set.empty) =>
        val (offset, nested)      = fieldTarget(target, structTpe, mn, tag)
        val (hostArray, hostDecl) = hostArrayOf(hostRoot, hostSteps :+ p.PathStep.Field(mn), arr, tag)
        offset ::: hostDecl :: mirrorArray(nested, hostArray, arr, tag, seen, memberIsRO)
      case _ => Nil
    }
  }

  private def patchTo(target: MirrorTarget, tag: String): p.Named => List[p.Stmt] =
    (dev: p.Named) =>
      List(
        vlet(
          s"p_$tag",
          p.Type.Unit0,
          call(RuntimeAbi.SmaPatch, List(target.base, target.offset, sel(dev)), p.Type.Unit0)
        )._2
      )

  private def mirrorPointer(
      target: MirrorTarget,
      hostRoot: p.Named,
      steps: List[p.PathStep],
      comp: p.Type,
      space: p.Type.Space,
      tag: String,
      seen: Set[p.Sym],
      readOnly: Boolean
  ): List[p.Stmt] =
    ptrFieldGuard(hostRoot, steps, tag, comp, space) { (fp, fp8) =>
      val ptrTpe = p.Type.Ptr(comp, space)
      val patch  = patchTo(target, tag)
      comp match {
        // straight-line code can't unroll a runtime-length chain; mirror the whole graph at runtime
        case s: p.Type.Struct if structDefOf(s.name).exists(isPoolableNode(_)) =>
          val nd    = structDefOf(s.name).get
          val reset = vlet(s"#grreset_$tag", p.Type.Unit0, call(RuntimeAbi.SmaPoolReset, Nil, p.Type.Unit0))._2
          val ptrDecls = selfPtrMembers(nd).flatMap { sp =>
            val (o, od) = u64v(s"#gro_${tag}_${sp.symbol}", p.Expr.OffsetOf(comp, sp.symbol))
            List(
              od,
              vlet(
                s"#grp_${tag}_${sp.symbol}",
                p.Type.Unit0,
                call(RuntimeAbi.SmaPoolPtr, List(sel(o)), p.Type.Unit0)
              )._2
            )
          }
          val (dev, devDecl) = u64v(s"dev_$tag", call(RuntimeAbi.SmaMirrorGraph, List(sel(fp8)), U64))
          reset :: ptrDecls ::: devDecl :: patch(dev)
        case _ =>
          val depth = ptrDepth(comp)
          val ensureCall =
            if (depth > 0)
              call(EnsureDeep(readOnly), List(sel(fp8), p.Term.IntU64Const(depth.toLong)), U64)
            // floor a scalar pointee at its AST size; O3 stack-slot reuse leaves polyreflect's
            // record stale-small, truncating the mirror
            else
              ScalarTypes.bytesOf(comp) match {
                case Some(sz) =>
                  call(EnsureMin(readOnly), List(sel(fp8), p.Term.IntU64Const(sz.toLong)), U64)
                case None =>
                  call(Ensure(readOnly), List(sel(fp8)), U64)
              }
          val (dev, devDecl) = u64v(s"dev_$tag", ensureCall)
          val sub = comp match {
            case s: p.Type.Struct if !seen(s.name) && pointeeBearing(comp) =>
              structDefOf(s.name).toList.flatMap { d =>
                // a Ptr(struct-with-pointers) may address an array; mirror each element's pointer
                // fields. count = pointee bytes / sizeof(elem), floored at 1 for a single object
                val elemSize       = sizeAlignOf(program, comp)._1.toLong
                val (psz, pszDecl) = u64v(s"#psz_$tag", call(RuntimeAbi.SmaPointeeSize, List(sel(fp8)), U64))
                val (whole, wholeDecl) =
                  u64v(s"#pwh_$tag", p.Expr.IntrOp(p.Intr.Div(sel(psz), p.Term.IntU64Const(elemSize), U64)))
                val (single, singleDecl) =
                  u64v(s"#psg_$tag", p.Expr.IntrOp(p.Intr.Min(sel(psz), p.Term.IntU64Const(1L), U64)))
                val (cnt, cntDecl) =
                  u64v(s"#cnt_$tag", p.Expr.IntrOp(p.Intr.Max(sel(whole), sel(single), U64)))
                val k = p.Named(s"#k_$tag", U64)
                val (eh, ehDecl) = vlet(
                  s"#eh_$tag",
                  ptrTpe,
                  p.Expr.RefTo(p.Term.Select(fp, Nil, ptrTpe), Some(sel(k)), comp, space, p.Region.Opaque)
                )
                val (offK, offKDecl) = scaled(s"#offk_$tag", k, elemSize)
                val loopBody =
                  ehDecl :: offKDecl ::
                    mirror(
                      MirrorTarget(sel(dev), sel(offK)),
                      eh,
                      Nil,
                      d,
                      comp,
                      tag,
                      seen + s.name,
                      readOnly
                    )
                List(
                  pszDecl,
                  wholeDecl,
                  singleDecl,
                  cntDecl,
                  p.Stmt.ForRange(k, p.Term.IntU64Const(0L), sel(cnt), p.Term.IntU64Const(1L), loopBody)
                )
              }
            case _ => Nil
          }
          devDecl :: patch(dev) ::: sub
      }
    }

  private def hostElement(hostArray: p.Named, comp: p.Type, prefix: String): (p.Named, p.Named, p.Stmt) = {
    val k = p.Named(s"#k_$prefix", U64)
    val (element, elementDecl) = vlet(
      s"#e_$prefix",
      p.Type.Ptr(comp, p.Type.Space.Global),
      p.Expr.RefTo(sel(hostArray), Some(sel(k)), comp, p.Type.Space.Global, p.Region.Opaque)
    )
    (k, element, elementDecl)
  }

  private def mirrorArray(
      target: MirrorTarget,
      hostArray: p.Named,
      arr: p.Type.Arr,
      prefix: String,
      seen: Set[p.Sym],
      readOnly: Boolean
  ): List[p.Stmt] = arr match {
    case p.Type.Arr(comp, len, _) =>
      val elemSize = sizeAlignOf(program, comp)._1.toLong
      if (elemSize == 0 || len == 0) Nil
      else {
        val (k, element, elementDecl) = hostElement(hostArray, comp, prefix)
        val (step, stepDecl)          = scaled(s"#o_$prefix", k, elemSize)
        val (off, offsetDecl)         = u64v(s"#ofa_$prefix", add(target.offset, sel(step)))
        val offset                    = target.copy(offset = sel(off))
        val sub = comp match {
          case p.Type.Ptr(c, sp) =>
            mirrorPointer(offset, element, List(p.PathStep.Deref), c, sp, prefix, seen, readOnly)
          case s: p.Type.Struct if !seen(s.name) && hasPointers(s.name, Set.empty) =>
            structDefOf(s.name).toList
              .flatMap(d => mirror(offset, element, Nil, d, comp, prefix, seen + s.name, readOnly))
          case inner: p.Type.Arr => mirrorArray(offset, element, inner, s"${prefix}_n", seen, readOnly)
          case _                 => Nil
        }
        val loop = p.Stmt.ForRange(
          k,
          p.Term.IntU64Const(0L),
          p.Term.IntU64Const(len.toLong),
          p.Term.IntU64Const(1L),
          elementDecl :: stepDecl :: offsetDecl :: sub
        )
        List(loop)
      }
  }

  @SuppressWarnings(Array("bonsai:complexity"))
  def readback(
      hostRoot: p.Named,
      hostSteps: List[p.PathStep],
      sdef: p.StructDef,
      prefix: String,
      seen: Set[p.Sym]
  ): List[p.Stmt] =
    whenTagMatches(hostRoot, hostSteps, sdef, prefix) { m =>
      val mn  = m.symbol
      val tag = s"${prefix}_$mn"
      if (sdef.readOnlyMembers.contains(mn)) Nil
      else
        m.tpe match {
          case p.Type.Ptr(comp, space) =>
            readbackPointer(hostRoot, hostSteps :+ p.PathStep.Field(mn), comp, space, tag, seen)
          case s: p.Type.Struct if !seen(s.name) && hasPointers(s.name, Set.empty) =>
            structDefOf(s.name).toList
              .flatMap(d => readback(hostRoot, hostSteps :+ p.PathStep.Field(mn), d, tag, seen + s.name))
          case arr: p.Type.Arr if typeHasPointers(defsByName, arr, Set.empty) =>
            val (hostArray, hostDecl) = hostArrayOf(hostRoot, hostSteps :+ p.PathStep.Field(mn), arr, tag)
            hostDecl :: readbackArray(hostArray, arr, tag, seen)
          case _ => Nil
        }
    }

  private def readbackPointer(
      hostRoot: p.Named,
      steps: List[p.PathStep],
      comp: p.Type,
      space: p.Type.Space,
      tag: String,
      seen: Set[p.Sym]
  ): List[p.Stmt] =
    ptrFieldGuard(hostRoot, steps, tag, comp, space) { (fp, fp8) =>
      val depth = ptrDepth(comp)
      val pointee = comp match {
        case s: p.Type.Struct if structDefOf(s.name).exists(isPoolableNode(_)) =>
          List(vlet(s"r_$tag", p.Type.Unit0, call(RuntimeAbi.SmaReadGraph, List(sel(fp8)), p.Type.Unit0))._2)
        case _ if depth > 0 =>
          List(
            vlet(
              s"r_$tag",
              p.Type.Unit0,
              call(RuntimeAbi.SmaReadDeep, List(sel(fp8), p.Term.IntU64Const(depth.toLong)), p.Type.Unit0)
            )._2
          )
        case s: p.Type.Struct if !seen(s.name) && pointeeBearing(comp) =>
          val (psz, pszDecl) = u64v(s"#rpsz_$tag", call(RuntimeAbi.SmaPointeeSize, List(sel(fp8)), U64))
          val (inside, insideDecl) =
            vlet(s"#rin_$tag", p.Type.Bool1, p.Expr.IntrOp(p.Intr.LogicNeq(sel(psz), p.Term.IntU64Const(0L))))
          val walk = structDefOf(s.name).toList.flatMap(d => readback(fp, Nil, d, tag, seen + s.name))
          List(pszDecl, insideDecl, p.Stmt.Cond(sel(inside), walk, Nil))
        case _ =>
          List(vlet(s"r_$tag", p.Type.Unit0, call(RuntimeAbi.SmaReadAlloc, List(sel(fp8)), p.Type.Unit0))._2)
      }
      val ptrTpe             = p.Type.Ptr(comp, space)
      val (slot, slotDecl)   = hostRef(s"sl_$tag", hostRoot, steps, ptrTpe)
      val (slot8, slot8Decl) = vlet(s"sl8_$tag", BytePtr, p.Expr.Cast(sel(slot), BytePtr))
      pointee ::: List(
        slotDecl,
        slot8Decl,
        vlet(s"rs_$tag", p.Type.Unit0, call(RuntimeAbi.SmaReadSlot, List(sel(slot8)), p.Type.Unit0))._2
      )
    }

  private def readbackArray(
      hostArray: p.Named,
      arr: p.Type.Arr,
      prefix: String,
      seen: Set[p.Sym]
  ): List[p.Stmt] = arr match {
    case p.Type.Arr(comp, len, _) =>
      if (len == 0) Nil
      else {
        val (k, element, elementDecl) = hostElement(hostArray, comp, prefix)
        val sub = comp match {
          case p.Type.Ptr(c, sp) => readbackPointer(element, List(p.PathStep.Deref), c, sp, prefix, seen)
          case s: p.Type.Struct if !seen(s.name) && hasPointers(s.name, Set.empty) =>
            structDefOf(s.name).toList.flatMap(d => readback(element, Nil, d, prefix, seen + s.name))
          case inner: p.Type.Arr => readbackArray(element, inner, s"${prefix}_n", seen)
          case _                 => Nil
        }
        List(
          p.Stmt.ForRange(
            k,
            p.Term.IntU64Const(0L),
            p.Term.IntU64Const(len.toLong),
            p.Term.IntU64Const(1L),
            elementDecl :: sub
          )
        )
      }
  }

}

def preludeName(id: String): String  = if (id.isEmpty) Mirror.PreludeName else s"${Mirror.PreludeName}_$id"
def postludeName(id: String): String = if (id.isEmpty) Mirror.PostludeName else s"${Mirror.PostludeName}_$id"

// runtime::Type tag, kept in sync with the generated C enum via p.Enums.Type.value
@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
private def runtimeTag(t: p.Type): Long = (t match {
  case p.Type.Ptr(_, _) => Some(p.Enums.Type.Ptr)
  case p.Type.Bool1     => Some(p.Enums.Type.Bool1)
  case p.Type.IntU8     => Some(p.Enums.Type.IntU8); case p.Type.IntU16    => Some(p.Enums.Type.IntU16)
  case p.Type.IntU32    => Some(p.Enums.Type.IntU32); case p.Type.IntU64   => Some(p.Enums.Type.IntU64)
  case p.Type.IntS8     => Some(p.Enums.Type.IntS8); case p.Type.IntS16    => Some(p.Enums.Type.IntS16)
  case p.Type.IntS32    => Some(p.Enums.Type.IntS32); case p.Type.IntS64   => Some(p.Enums.Type.IntS64)
  case p.Type.Float16   => Some(p.Enums.Type.Float16); case p.Type.Float32 => Some(p.Enums.Type.Float32)
  case p.Type.Float64   => Some(p.Enums.Type.Float64)
  case _                => None
}).fold(0L)(_.value.toLong)
@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
def scalarTagOf(t: p.Type): Long = t match { case p.Type.Ptr(_, _) => 0L; case _ => runtimeTag(t) }

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
private def sizeAlignOf(program: p.Program, t: p.Type): (Int, Int) = t match {
  case p.Type.Struct(n, _) =>
    program.defs.find(_.name == n) match {
      case None => (0, 1)
      // union members overlap: widest member, not the running sum
      case Some(d) if d.isUnion =>
        val (maxS, maxA) = d.members.foldLeft((0, 1)) { case ((maxS, maxA), m) =>
          val (s, a) = sizeAlignOf(program, m.tpe)
          (math.max(maxS, s), math.max(maxA, a))
        }
        ((maxS + maxA - 1) / maxA * maxA, maxA)
      case Some(d) =>
        val (off, maxA) = d.members.foldLeft((0, 1)) { case ((off, maxA), m) =>
          val (s, a) = sizeAlignOf(program, m.tpe)
          ((off + a - 1) / a * a + s, math.max(maxA, a))
        }
        ((off + maxA - 1) / maxA * maxA, maxA)
    }
  case p.Type.Arr(c, len, _) => val (s, a) = sizeAlignOf(program, c); (s * len, a)
  case other                 => val s = ScalarTypes.bytesOf(other).getOrElse(8); (s, s)
}

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
def hostFn(name: String, rtn: p.Type, body: List[p.Stmt]): p.Function =
  p.Function(
    p.FunctionDecl(
      p.Sym(List(name)),
      Nil,
      None,
      List(p.Arg(p.Named("capture", BytePtr)), p.Arg(p.Named("size", U64))),
      Nil,
      Nil,
      rtn,
      p.Function.Affinity.Host
    ),
    body,
    p.Function.Visibility.Exported,
    p.Function.FpMode.Relaxed,
    convention = p.CallConvention.RegularCall
  )

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
def selfPtrMembers(sdef: p.StructDef): List[p.Named] = sdef.members.filter { m =>
  m.tpe match { case p.Type.Ptr(p.Type.Struct(n, _), _) => n == sdef.name; case _ => false }
}
@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
def isPoolableNode(sdef: p.StructDef): Boolean =
  selfPtrMembers(sdef).nonEmpty && sdef.members.forall { m =>
    m.tpe match {
      case p.Type.Ptr(p.Type.Struct(n, _), _) => n == sdef.name
      case t                                  => scalarTagOf(t) != 0
    }
  }

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
def typeHasPointers(defs: Map[p.Sym, p.StructDef], t: p.Type, seen: Set[p.Sym]): Boolean =
  TypeShape.hasPointer(t, s => defs.get(s.name).map(_.members.map(_.tpe)), seen)

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
def structHasPointers(defs: Map[p.Sym, p.StructDef], sym: p.Sym, seen: Set[p.Sym]): Boolean =
  typeHasPointers(defs, p.Type.Struct(sym, Nil), seen)
