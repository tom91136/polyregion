package polyregion.ast

import polyregion.ast.PolyAST as p
import polyregion.ast.PolyAST.Conventions.RuntimeAbi

import scala.collection.mutable

@SuppressWarnings(Array("bonsai:loop-boxing"))
object Interpreter {

  enum V {
    case I(v: Long); case D(v: Double); case U

    def asI: Long   = this match { case I(x) => x; case D(d) => d.toLong; case U => 0 }
    def asD: Double = this match { case D(d) => d; case I(x) => x.toDouble; case U => 0 }
  }

  case class AssertionRaised(code: Long, message: String) extends RuntimeException(message)

  class StepsExhausted extends Error("step budget exhausted")

  private class Ret(val v: V) extends scala.util.control.ControlThrowable
  private object Brk          extends scala.util.control.ControlThrowable
  private object Cnt          extends scala.util.control.ControlThrowable
  private object Rth          extends scala.util.control.ControlThrowable
  private class Rse(
      val v: V,
      val address: Option[Long],
      val exceptionKind: p.ExceptionKind,
      val cleanup: List[p.Stmt]
  ) extends scala.util.control.ControlThrowable

  type Foreign = (name: String, args: List[(p.Type, V)], rtn: p.Type) => V

  object Vm {
    val noForeign: Foreign = (n, _, _) => sys.error(s"ForeignCall $n not supported (phase 1)")
  }

  class Vm(
      val program: p.Program,
      val globalId: Long = 0,
      val globalSize: Long = 1,
      steps: Long = Long.MaxValue
  ) {

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    var foreign: Foreign = Vm.noForeign

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private var stepsLeft = steps
    private val budgeted  = steps != Long.MaxValue

    private def countStep(): Unit =
      if (budgeted) { if (stepsLeft == 0) throw StepsExhausted(); stepsLeft -= 1 }

    private val defs        = program.defs.map(d => d.name -> d).toMap
    private val baseByField = program.defs.map(d => s"${p.Conventions.BaseFieldPrefix}_${d.name.fqcn}" -> d).toMap
    private val fns         = (program.entry.toList ::: program.functions).map(f => f.name -> f).toMap

    // device allocations live in a disjoint range so the kernel cannot reach host memory by accident;
    // an unmirrored or unpatched pointer surviving into the kernel trips the deviceMode guard below
    private val DeviceBase = 1L << 40
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private var hbuf = Array.ofDim[Byte](1 << 16)
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private var dbuf = Array.ofDim[Byte](1 << 16)
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private var htop = 8L
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private var dtop   = DeviceBase + 8L
    private val allocs = mutable.TreeMap.empty[Long, Long]

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    var deviceMode: Boolean = false
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    var barrierCount: Long = 0L
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    var localSize: Long = 1L
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    var groupIdx: Long = 0L

    def alloc(n: Long): Long = if (deviceMode) allocDevice(n)
    else {
      val a = htop
      htop += (math.max(n, 0) + 7) / 8 * 8
      while (htop > hbuf.length) hbuf = java.util.Arrays.copyOf(hbuf, hbuf.length * 2)
      allocs(a) = math.max(n, 0)
      a
    }
    def allocDevice(n: Long): Long = {
      val a = dtop
      dtop += (math.max(n, 0) + 7) / 8 * 8
      while (dtop - DeviceBase > dbuf.length) dbuf = java.util.Arrays.copyOf(dbuf, dbuf.length * 2)
      allocs(a) = math.max(n, 0)
      a
    }
    def allocOf(t: p.Type, count: Long = 1): Long = alloc(sizeOf(t) * count)

    @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
    def findAlloc(addr: Long): (Long, Long) = allocs.maxBefore(addr + 1) match {
      case Some((b, sz)) if addr < b + sz => (b, sz)
      case _                              => sys.error(s"no allocation for $addr")
    }
    private def bufFor(addr: Long): (Array[Byte], Int) =
      if (addr >= DeviceBase) (dbuf, (addr - DeviceBase).toInt) else (hbuf, addr.toInt)
    @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
    def copy(dst: Long, src: Long, n: Long): Unit = {
      val (sa, so)  = bufFor(src)
      val (da, dof) = bufFor(dst)
      System.arraycopy(sa, so, da, dof, n.toInt)
    }
    def loadPtr(addr: Long): Long           = loadBits(addr, 8)
    def storePtr(addr: Long, v: Long): Unit = storeBits(addr, 8, v)

    def sizeOf(t: p.Type): Long = t match {
      case p.Type.Bool1 | p.Type.IntU8 | p.Type.IntS8     => 1
      case p.Type.IntU16 | p.Type.IntS16 | p.Type.Float16 => 2
      case p.Type.IntU32 | p.Type.IntS32 | p.Type.Float32 => 4
      case p.Type.IntU64 | p.Type.IntS64 | p.Type.Float64 => 8
      case p.Type.Unit0                                   => 0
      case p.Type.Ptr(_, _)                               => 8
      case p.Type.Arr(c, n, _)                            => stride(c) * n
      case p.Type.Struct(s, _)                            => layout(s)._2
      case _                                              => sys.error(s"no size for $t")
    }

    def alignOf(t: p.Type): Long = t match {
      case p.Type.Ptr(_, _)    => 8
      case p.Type.Arr(c, _, _) => alignOf(c)
      case p.Type.Struct(s, _) => defs(s).members.foldLeft(1L)((m, x) => math.max(m, alignOf(x.tpe)))
      case _                   => math.max(1, sizeOf(t))
    }

    private def stride(c: p.Type): Long         = alignUp(sizeOf(c), alignOf(c))
    private def alignUp(x: Long, a: Long): Long = if (a <= 1) x else (x + a - 1) / a * a

    private val layoutMemo = mutable.Map.empty[p.Sym, (Map[String, Long], Long)]
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private var callDepth = 0
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private def layout(s: p.Sym): (Map[String, Long], Long) = layoutMemo.getOrElseUpdate(
      s, {
        var off  = 0L
        var maxA = 1L
        val offs = List.newBuilder[(String, Long)]
        defs(s).members.foreach { m =>
          val a = alignOf(m.tpe)
          off = alignUp(off, a)
          val o = off
          off += sizeOf(m.tpe)
          maxA = math.max(maxA, a)
          offs += m.symbol -> o
        }
        (offs.result().toMap, alignUp(off, maxA))
      }
    )
    def offsetOf(s: p.Sym, field: String): Long            = layout(s)._1(field)
    private def memberTpe(s: p.Sym, field: String): p.Type = defs(s).members.find(_.symbol == field).get.tpe
    private def structSym(t: p.Type): p.Sym = t match {
      case p.Type.Ptr(p.Type.Struct(s, _), _) => s
      case p.Type.Struct(s, _)                => s
      case _                                  => sys.error(s"not a struct $t")
    }

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private def storeBits(addr: Long, n: Int, bits: Long): Unit = {
      if (deviceMode && addr < DeviceBase) sys.error(s"device kernel wrote host address $addr (unmirrored pointer)")
      val (buf, off) = bufFor(addr)
      var i          = 0
      var x          = bits
      while (i < n) { buf(off + i) = (x & 0xff).toByte; x >>>= 8; i += 1 }
    }
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private def loadBits(addr: Long, n: Int): Long = {
      if (deviceMode && addr < DeviceBase) sys.error(s"device kernel read host address $addr (unmirrored pointer)")
      val (buf, off) = bufFor(addr)
      var i          = n - 1
      var x          = 0L
      while (i >= 0) { x = (x << 8) | (buf(off + i) & 0xffL); i -= 1 }
      x
    }

    def store(addr: Long, v: V, t: p.Type): Unit = storeBits(addr, sizeOf(t).toInt, encode(v, t))
    def load(addr: Long, t: p.Type): V = t match {
      case p.Type.Struct(_, _) | p.Type.Arr(_, _, _) => sys.error(s"cannot load aggregate $t as a value")
      case _                                         => decode(loadBits(addr, sizeOf(t).toInt), t)
    }
    def decodeBits(bits: Long, t: p.Type): V = decode(bits, t)

    private def isFloat(t: p.Type) = t match {
      case p.Type.Float16 | p.Type.Float32 | p.Type.Float64 => true; case _ => false
    }
    private def isSigned(t: p.Type) = t match {
      case p.Type.IntS8 | p.Type.IntS16 | p.Type.IntS32 | p.Type.IntS64 => true; case _ => false
    }
    private def cmpI(t: p.Type)(a: Long, b: Long): Int =
      if (isSigned(t)) java.lang.Long.compare(a, b) else java.lang.Long.compareUnsigned(a, b)

    private def encode(v: V, t: p.Type): Long = t match {
      case p.Type.Float32 => java.lang.Float.floatToIntBits(v.asD.toFloat) & 0xffffffffL
      case p.Type.Float64 => java.lang.Double.doubleToLongBits(v.asD)
      case _              => v.asI
    }
    private def decode(bits: Long, t: p.Type): V = t match {
      case p.Type.Float32 => V.D(java.lang.Float.intBitsToFloat((bits & 0xffffffffL).toInt).toDouble)
      case p.Type.Float64 => V.D(java.lang.Double.longBitsToDouble(bits))
      case p.Type.Unit0   => V.U
      case _              => V.I(narrow(bits, t))
    }
    private def narrow(x: Long, t: p.Type): Long = {
      val n = sizeOf(t).toInt
      if (n >= 8) x
      else if (isSigned(t)) x << (64 - n * 8) >> (64 - n * 8)
      else x & ((1L << (n * 8)) - 1)
    }

    private class Frame {
      val slots: mutable.Map[String, Long] = mutable.Map.empty[String, Long]
    }

    def call(name: p.Sym, args: List[(p.Type, V)]): V = {
      countStep()
      val f      = fns.getOrElse(name, sys.error(s"no function $name"))
      val fr     = Frame()
      val params = f.decl.flatParams
      params.zip(args).foreach { case (a, (_, v)) =>
        val slot = allocOf(a.named.tpe)
        fr.slots(a.named.symbol) = slot
        store(slot, v, a.named.tpe)
      }
      callDepth += 1
      try { f.body.foreach(exec(_, fr)); V.U }
      catch {
        case r: Ret => r.v
        case r: Rse =>
          if (callDepth == 1) runCleanup(r, fr)
          throw r
      } finally callDepth -= 1
    }
    def call(name: String, args: List[(p.Type, V)]): V = call(p.Sym(List(name)), args)

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private def exec(s: p.Stmt, fr: Frame): Unit = s match {
      case p.Stmt.Var(n, e, _) =>
        val slot = allocOf(n.tpe)
        fr.slots(n.symbol) = slot
        e.foreach(ex => store(slot, eval(ex, fr), n.tpe))
      case p.Stmt.Mut(sel, e) =>
        val (addr, t) = resolve(sel.root, sel.steps, fr)
        store(addr, eval(e, fr), t)
      case p.Stmt.Update(sel, idx, value) =>
        val (addr, t) = resolve(sel.root, sel.steps, fr)
        val (b, c) = t match {
          case p.Type.Ptr(c, _)    => (loadBits(addr, 8), c)
          case p.Type.Arr(c, _, _) => (addr, c)
          case x                   => (addr, x)
        }
        store(b + evalT(idx, fr).asI * sizeOf(c), evalT(value, fr), c)
      case p.Stmt.While(cond, body) =>
        try
          while (evalT(cond, fr).asI != 0) {
            countStep()
            try body.foreach(exec(_, fr))
            catch { case Cnt => () }
          }
        catch { case Brk => () }
      case p.Stmt.ForRange(ind, lb, ub, step, body) =>
        val slot = allocOf(ind.tpe)
        fr.slots(ind.symbol) = slot
        var i  = evalT(lb, fr).asI
        val u  = evalT(ub, fr).asI
        val st = evalT(step, fr).asI
        try
          while (i < u) {
            countStep()
            store(slot, V.I(i), ind.tpe);
            try body.foreach(exec(_, fr))
            catch { case Cnt => () }; i += st
          }
        catch { case Brk => () }
      case p.Stmt.Cond(c, t, e) => if (evalT(c, fr).asI != 0) t.foreach(exec(_, fr)) else e.foreach(exec(_, fr))
      case p.Stmt.Return(e)     => throw Ret(eval(e, fr))
      case p.Stmt.Break         => throw Brk
      case p.Stmt.Cont          => throw Cnt
      case p.Stmt.Annotated(inner, _, _) => exec(inner, fr)
      case p.Stmt.Raise(value, exceptionKind, cleanup) =>
        if (isAggregate(value.tpe)) {
          val slot = allocOf(value.tpe)
          copy(slot, addressOf(value, fr), sizeOf(value.tpe))
          throw Rse(V.U, Some(slot), exceptionKind, cleanup)
        } else throw Rse(evalT(value, fr), None, exceptionKind, cleanup)
      case p.Stmt.Rethrow => throw Rth
      case p.Stmt.Try(body, handlers, fin) =>
        var pending = Option.empty[Rse]
        def runProtected(): Unit =
          try body.foreach(exec(_, fr))
          catch {
            case r: Rse =>
              try dispatch(r, handlers, fr)
              catch {
                case next: Rse =>
                  pending = Some(next)
                  throw next
              }
          }
        try runProtected()
        finally
          try fin.foreach(exec(_, fr))
          catch {
            case replacement: Rse =>
              pending.filterNot(_ eq replacement).foreach(runCleanup(_, fr))
              throw replacement
            case exit: Ret =>
              pending.foreach(runCleanup(_, fr))
              throw exit
            case Brk =>
              pending.foreach(runCleanup(_, fr))
              throw Brk
            case Cnt =>
              pending.foreach(runCleanup(_, fr))
              throw Cnt
          }
    }

    private def isAggregate(t: p.Type): Boolean = t match {
      case p.Type.Struct(_, _) | p.Type.Arr(_, _, _) => true
      case _                                         => false
    }

    private def projection(from: p.Type, to: p.Type): Option[List[String]] =
      if (from == to) Some(Nil)
      else
        (from, to) match {
          case (s: p.Type.Struct, target: p.Type.Struct) =>
            defs
              .get(s.name)
              .view
              .flatMap(_.members)
              .collect {
                case p.Named(name, parent: p.Type.Struct, _) if name.startsWith(p.Conventions.BaseFieldPrefix) =>
                  name -> parent
              }
              .flatMap { (name, parent) =>
                val direct = baseByField.get(name)
                if (direct.exists(d => d.name == target.name || (d.name != parent.name && d.parents.contains(target))))
                  Some(List(name))
                else projection(parent, to).map(name :: _)
              }
              .headOption
          case _ => None
        }

    private val convertible = p.Handler.convertible(defs, projection(_, _).isDefined)

    private def catches(r: Rse, handler: p.Handler): Boolean =
      handler.caught.forall(_.catches(r.exceptionKind)(convertible))

    private def project(source: Long, from: p.Type.Struct, to: p.Type.Struct): Long =
      projection(from, to).get
        .foldLeft(source -> from: (Long, p.Type)) { case ((addr, current), field) =>
          val sym  = structSym(current)
          val next = memberTpe(sym, field)
          (addr + offsetOf(sym, field)) -> next
        }
        ._1

    private def runCleanup(r: Rse, fr: Frame): Unit = if (r.cleanup.nonEmpty) {
      val slot = r.address.getOrElse {
        val slot = allocOf(r.exceptionKind.tpe)
        store(slot, r.v, r.exceptionKind.tpe)
        slot
      }
      val symbol   = p.Conventions.ExceptionValue
      val previous = fr.slots.put(symbol, slot)
      try r.cleanup.foreach(exec(_, fr))
      finally
        previous match {
          case Some(shadowed) => fr.slots(symbol) = shadowed
          case None           => fr.slots.remove(symbol)
        }
    }

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private def dispatch(r: Rse, handlers: List[p.Handler], fr: Frame): Unit =
      handlers.find(catches(r, _)) match {
        case None => throw r
        case Some(h) =>
          h.binder.foreach { b =>
            val slot = allocOf(b.tpe)
            fr.slots(b.symbol) = slot
            (r.exceptionKind.tpe, h.caught.map(_.tpe)) match {
              case (from: p.Type.Ptr, Some(to: p.Type.Ptr)) if from != to =>
                val source = r.v.asI
                val adjusted = (from.comp, to.comp) match {
                  case (p.Type.Nothing, _) if from.space == p.Type.Space.Constant => 0L
                  case (_, p.Type.Unit0)                                          => source
                  case (p.Type.Struct(_, _), p.Type.Struct(_, _)) if source == 0  => 0L
                  case (a: p.Type.Struct, z: p.Type.Struct)                       => project(source, a, z)
                  case _ => sys.error(s"invalid pointer catch $from -> $to")
                }
                store(slot, V.I(adjusted), b.tpe)
              case _ =>
                h.caught.flatMap(c => r.address.map(_ -> c.tpe)) match {
                  case Some((source, caught)) =>
                    val projected = (r.exceptionKind.tpe, caught) match {
                      case (from: p.Type.Struct, to: p.Type.Struct) => project(source, from, to)
                      case _                                        => source
                    }
                    b.tpe match {
                      case p.Type.Ptr(component, _) if component == caught => store(slot, V.I(projected), b.tpe)
                      case _ if isAggregate(b.tpe)                         => copy(slot, projected, sizeOf(b.tpe))
                      case _                                               => store(slot, r.v, b.tpe)
                    }
                  case None => store(slot, r.v, b.tpe)
                }
            }
          }
          var rethrows = false
          try h.body.foreach(exec(_, fr))
          catch {
            case Rth =>
              rethrows = true
              throw r
          } finally if (!rethrows) runCleanup(r, fr)
      }

    private def eval(e: p.Expr, fr: Frame): V = e match {
      case p.Expr.Alias(t)              => evalT(t, fr)
      case p.Expr.IntrOp(op)            => intr(op, fr)
      case p.Expr.MathOp(op)            => mathOp(op, fr)
      case p.Expr.SpecOp(op)            => spec(op, fr)
      case p.Expr.Cast(from, as)        => cast(evalT(from, fr), from.tpe, as)
      case p.Expr.BitCast(from, as)     => decode(encode(evalT(from, fr), from.tpe), as)
      case p.Expr.Index(lhs, idx, comp) => load(base(lhs, fr) + evalT(idx, fr).asI * sizeOf(comp), comp)
      case p.Expr.RefTo(lhs, idx, comp, _, _) =>
        val b = idx match { case Some(_) => base(lhs, fr); case None => addressOf(lhs, fr) }
        V.I(idx.fold(b)(k => b + evalT(k, fr).asI * sizeOf(comp)))
      case p.Expr.Alloc(comp, size, _, _) => V.I(alloc(sizeOf(comp) * evalT(size, fr).asI))
      case ivk @ p.Expr.Invoke(receiver = recv, args = args) =>
        call(ivk.calleeName, recv.toList.map(t => t.tpe -> evalT(t, fr)) ::: args.map(t => t.tpe -> evalT(t, fr)))
      case p.Expr.ForeignCall(name, args, rtn) => foreign(name, args.map(t => t.tpe -> evalT(t, fr)), rtn)
      case p.Expr.OffsetOf(st, field)          => V.I(offsetOf(structSym(st), field))
      case p.Expr.SizeOf(t)                    => V.I(sizeOf(t))
    }

    private def evalT(t: p.Term, fr: Frame): V = t match {
      case p.Term.Float16Const(v)       => V.D(v.toDouble)
      case p.Term.Float32Const(v)       => V.D(v.toDouble)
      case p.Term.Float64Const(v)       => V.D(v)
      case p.Term.IntU8Const(v)         => V.I(v & 0xffL)
      case p.Term.IntU16Const(v)        => V.I(v.toLong)
      case p.Term.IntU32Const(v)        => V.I(v.toLong & 0xffffffffL)
      case p.Term.IntU64Const(v)        => V.I(v)
      case p.Term.IntS8Const(v)         => V.I(v.toLong)
      case p.Term.IntS16Const(v)        => V.I(v.toLong)
      case p.Term.IntS32Const(v)        => V.I(v.toLong)
      case p.Term.IntS64Const(v)        => V.I(v)
      case p.Term.Unit0Const            => V.U
      case p.Term.Bool1Const(v)         => V.I(if (v) 1 else 0)
      case p.Term.NullPtrConst(_, _, _) => V.I(0)
      case p.Term.StringConst(s) =>
        val addr = alloc(s.length + 1L)
        s.zipWithIndex.foreach((c, i) => storeBits(addr + i, 1, c.toLong))
        storeBits(addr + s.length, 1, 0L)
        V.I(addr)
      case p.Term.Poison(_) => sys.error("poison evaluated")
      case p.Term.Defer(tpe) =>
        tpe.kind match {
          case p.Type.Kind.Fractional   => V.D(0)
          case p.Type.Kind.Integral     => V.I(0)
          case _ if tpe == p.Type.Unit0 => V.U
          case _                        => V.I(0)
        }
      case s: p.Term.Select => val (a, lt) = resolve(s.root, s.steps, fr); load(a, lt)
    }

    private def base(lhs: p.Term, fr: Frame): Long = lhs.tpe match {
      case p.Type.Ptr(_, _) => evalT(lhs, fr).asI
      case _                => addressOf(lhs, fr)
    }
    private def addressOf(t: p.Term, fr: Frame): Long = t match {
      case s: p.Term.Select => resolve(s.root, s.steps, fr)._1
      case _                => sys.error("no address for term")
    }

    private def resolve(root: p.Named, steps: List[p.PathStep], fr: Frame): (Long, p.Type) =
      steps.foldLeft((fr.slots(root.symbol), root.tpe)) { case ((addr, t), s) => step(addr, t, s, fr) }
    private def step(addr: Long, t: p.Type, s: p.PathStep, fr: Frame): (Long, p.Type) = s match {
      case CellPointer.Marker => (addr, t)
      case p.PathStep.Field(name) =>
        t match {
          case p.Type.Ptr(p.Type.Struct(sn, _), _) => (loadBits(addr, 8) + offsetOf(sn, name), memberTpe(sn, name))
          case p.Type.Struct(sn, _)                => (addr + offsetOf(sn, name), memberTpe(sn, name))
          case _                                   => sys.error(s"field on $t")
        }
      case p.PathStep.Deref        => indexStep(addr, t, 0)
      case p.PathStep.Index(k)     => indexStep(addr, t, k.toLong)
      case p.PathStep.IndexDyn(it) => indexStep(addr, t, evalT(it, fr).asI)
    }
    private def indexStep(addr: Long, t: p.Type, i: Long): (Long, p.Type) = t match {
      case p.Type.Ptr(c, _)    => (loadBits(addr, 8) + i * sizeOf(c), c)
      case p.Type.Arr(c, _, _) => (addr + i * sizeOf(c), c)
      case _                   => sys.error(s"index on $t")
    }

    private def binN(a: p.Term, b: p.Term, r: p.Type, fr: Frame)(
        fi: (Long, Long) => Long
    )(fd: (Double, Double) => Double): V =
      if (isFloat(r)) V.D(fd(evalT(a, fr).asD, evalT(b, fr).asD))
      else V.I(narrow(fi(evalT(a, fr).asI, evalT(b, fr).asI), r))
    private def cmp(a: p.Term, b: p.Term, fr: Frame)(
        fi: (Long, Long) => Boolean
    )(fd: (Double, Double) => Boolean): V = {
      val r = if (isFloat(a.tpe)) fd(evalT(a, fr).asD, evalT(b, fr).asD) else fi(evalT(a, fr).asI, evalT(b, fr).asI)
      V.I(if (r) 1 else 0)
    }

    private def intr(op: p.Intr, fr: Frame): V = op match {
      case p.Intr.Add(a, b, r) => binN(a, b, r, fr)(_ + _)(_ + _)
      case p.Intr.Sub(a, b, r) => binN(a, b, r, fr)(_ - _)(_ - _)
      case p.Intr.Mul(a, b, r) => binN(a, b, r, fr)(_ * _)(_ * _)
      case p.Intr.Div(a, b, r) =>
        binN(a, b, r, fr)((x, y) => if (isSigned(r)) x / y else java.lang.Long.divideUnsigned(x, y))(_ / _)
      case p.Intr.Rem(a, b, r) =>
        binN(a, b, r, fr)((x, y) => if (isSigned(r)) x % y else java.lang.Long.remainderUnsigned(x, y))(_ % _)
      case p.Intr.Min(a, b, r) =>
        binN(a, b, r, fr)((x, y) => if (cmpI(r)(x, y) <= 0) x else y)((x, y) => math.min(x, y))
      case p.Intr.Max(a, b, r) =>
        binN(a, b, r, fr)((x, y) => if (cmpI(r)(x, y) >= 0) x else y)((x, y) => math.max(x, y))
      case p.Intr.BAnd(a, b, r) => V.I(narrow(evalT(a, fr).asI & evalT(b, fr).asI, r))
      case p.Intr.BOr(a, b, r)  => V.I(narrow(evalT(a, fr).asI | evalT(b, fr).asI, r))
      case p.Intr.BXor(a, b, r) => V.I(narrow(evalT(a, fr).asI ^ evalT(b, fr).asI, r))
      case p.Intr.BSL(a, b, r)  => V.I(narrow(evalT(a, fr).asI << evalT(b, fr).asI, r))
      case p.Intr.BSR(a, b, r) =>
        V.I(
          narrow(
            if (isSigned(r)) evalT(a, fr).asI >> evalT(b, fr).asI else evalT(a, fr).asI >>> evalT(b, fr).asI,
            r
          )
        )
      case p.Intr.BZSR(a, b, r) => V.I(narrow(evalT(a, fr).asI >>> evalT(b, fr).asI, r))
      case p.Intr.PopCount(a, r) =>
        val bits  = sizeOf(r).toInt * 8
        val value = evalT(a, fr).asI
        V.I(java.lang.Long.bitCount(if (bits >= 64) value else value & ((1L << bits) - 1)).toLong)
      case p.Intr.BNot(a, r)     => V.I(narrow(~evalT(a, fr).asI, r))
      case p.Intr.Pos(a, _)      => evalT(a, fr)
      case p.Intr.Neg(a, r)      => if (isFloat(r)) V.D(-evalT(a, fr).asD) else V.I(narrow(-evalT(a, fr).asI, r))
      case p.Intr.LogicNot(a)    => V.I(if (evalT(a, fr).asI == 0) 1 else 0)
      case p.Intr.LogicAnd(a, b) => V.I(if (evalT(a, fr).asI != 0 && evalT(b, fr).asI != 0) 1 else 0)
      case p.Intr.LogicOr(a, b)  => V.I(if (evalT(a, fr).asI != 0 || evalT(b, fr).asI != 0) 1 else 0)
      case p.Intr.LogicEq(a, b)  => cmp(a, b, fr)(_ == _)(_ == _)
      case p.Intr.LogicNeq(a, b) => cmp(a, b, fr)(_ != _)(_ != _)
      case p.Intr.LogicLt(a, b)  => cmp(a, b, fr)(cmpI(a.tpe)(_, _) < 0)(_ < _)
      case p.Intr.LogicLte(a, b) => cmp(a, b, fr)(cmpI(a.tpe)(_, _) <= 0)(_ <= _)
      case p.Intr.LogicGt(a, b)  => cmp(a, b, fr)(cmpI(a.tpe)(_, _) > 0)(_ > _)
      case p.Intr.LogicGte(a, b) => cmp(a, b, fr)(cmpI(a.tpe)(_, _) >= 0)(_ >= _)
    }

    private def mathOp(op: p.Math, fr: Frame): V = {
      def u(x: p.Term)(f: Double => Double) = V.D(f(evalT(x, fr).asD))
      op match {
        case p.Math.Abs(x, r) =>
          if (isFloat(r)) V.D(math.abs(evalT(x, fr).asD)) else V.I(narrow(math.abs(evalT(x, fr).asI), r))
        case p.Math.Sin(x, _)      => u(x)(math.sin(_))
        case p.Math.Cos(x, _)      => u(x)(math.cos(_))
        case p.Math.Tan(x, _)      => u(x)(math.tan(_))
        case p.Math.Asin(x, _)     => u(x)(math.asin(_))
        case p.Math.Acos(x, _)     => u(x)(math.acos(_))
        case p.Math.Atan(x, _)     => u(x)(math.atan(_))
        case p.Math.Sinh(x, _)     => u(x)(math.sinh(_))
        case p.Math.Cosh(x, _)     => u(x)(math.cosh(_))
        case p.Math.Tanh(x, _)     => u(x)(math.tanh(_))
        case p.Math.Signum(x, _)   => u(x)(math.signum(_))
        case p.Math.Round(x, _)    => u(x)(d => math.round(d).toDouble)
        case p.Math.Ceil(x, _)     => u(x)(math.ceil(_))
        case p.Math.Floor(x, _)    => u(x)(math.floor(_))
        case p.Math.Rint(x, _)     => u(x)(math.rint(_))
        case p.Math.Sqrt(x, _)     => u(x)(math.sqrt(_))
        case p.Math.Cbrt(x, _)     => u(x)(math.cbrt(_))
        case p.Math.Exp(x, _)      => u(x)(math.exp(_))
        case p.Math.Expm1(x, _)    => u(x)(math.expm1(_))
        case p.Math.Log(x, _)      => u(x)(math.log(_))
        case p.Math.Log1p(x, _)    => u(x)(math.log1p(_))
        case p.Math.Log10(x, _)    => u(x)(math.log10(_))
        case p.Math.Pow(x, y, _)   => V.D(math.pow(evalT(x, fr).asD, evalT(y, fr).asD))
        case p.Math.Atan2(x, y, _) => V.D(math.atan2(evalT(x, fr).asD, evalT(y, fr).asD))
        case p.Math.Hypot(x, y, _) => V.D(math.hypot(evalT(x, fr).asD, evalT(y, fr).asD))
        case p.Math.Fma(x, y, z, r) =>
          val (a, b, c) = (evalT(x, fr).asD, evalT(y, fr).asD, evalT(z, fr).asD)
          if (r == p.Type.Float32) V.D(java.lang.Math.fma(a.toFloat, b.toFloat, c.toFloat).toDouble)
          else V.D(java.lang.Math.fma(a, b, c))
      }
    }

    private def spec(op: p.Spec, fr: Frame): V = op match {
      case p.Spec.GpuGlobalIdx(_)  => V.I(globalId)
      case p.Spec.GpuGlobalSize(_) => V.I(globalSize)
      case p.Spec.GpuGroupIdx(_)   => V.I(groupIdx)
      case p.Spec.GpuGroupSize(_)  => V.I(globalSize / localSize)
      case p.Spec.GpuLocalIdx(_)   => V.I(0)
      case p.Spec.GpuLocalSize(_)  => V.I(localSize)
      case p.Spec.GpuBarrierGlobal | p.Spec.GpuBarrierLocal | p.Spec.GpuBarrierAll =>
        barrierCount += 1
        V.U
      case p.Spec.Assert(code, message) =>
        throw AssertionRaised(evalT(code, fr).asI, message match { case p.Term.StringConst(m) => m; case _ => "" })
      case _ => V.U
    }

    private def cast(v: V, from: p.Type, to: p.Type): V =
      if (isFloat(to) && !isFloat(from)) V.D(v.asI.toDouble)
      else if (!isFloat(to) && isFloat(from)) V.I(narrow(if (sizeOf(to) >= 8) v.asD.toLong else v.asD.toInt.toLong, to))
      else if (isFloat(to)) V.D(v.asD)
      else V.I(narrow(v.asI, to))
  }

  class Sma(vm: Vm) {
    private val table   = mutable.Map.empty[Long, (Long, Long)]
    private val visited = mutable.Set.empty[Long]

    private val poolOffsets = mutable.ArrayBuffer.empty[Long]

    private def ensureBase(local: Long, minSize: Long): Long = {
      val (b, sz) = vm.findAlloc(local)
      val want    = math.max(sz, minSize)
      table.get(b) match {
        case Some((d, ds)) if ds >= want => d
        case _                           => val d = vm.allocDevice(want); vm.copy(d, b, sz); table(b) = (d, want); d
      }
    }
    private def ensure(local: Long, minSize: Long): Long = {
      val (b, _) = vm.findAlloc(local); ensureBase(local, minSize) + (local - b)
    }

    // mirror `depth` levels of pointer indirection, patching each device copy's pointer slots to point
    // at the mirrored child buffers (a single-heap model would leave host pointers and never fault)
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private def ensureDeep(local: Long, depth: Long): Long = {
      val (b, sz) = vm.findAlloc(local)
      val dev     = ensure(local, 0)
      if (depth > 0) {
        var i = 0L
        while (local + (i + 1) * 8 <= b + sz) {
          val host = vm.loadPtr(local + i * 8)
          if (host != 0) vm.storePtr(dev + i * 8, ensureDeep(host, depth - 1))
          i += 1
        }
      }
      dev
    }
    private def readAlloc(local: Long): Unit = {
      val (b, sz) = vm.findAlloc(local)
      if (!visited(b)) { visited += b; table.get(b).foreach { case (d, _) => vm.copy(b, d, sz) } }
    }
    private def readSlot(slot: Long): Unit = {
      val (b, _) = vm.findAlloc(slot)
      table.get(b).foreach { case (d, _) =>
        val dev = vm.loadPtr(d + (slot - b))
        val host =
          if (dev == 0) 0L
          else
            table
              .collectFirst { case (hb, (db, ds)) if dev >= db && dev < db + ds => hb + (dev - db) }
              .getOrElse(vm.loadPtr(slot))
        vm.storePtr(slot, host)
      }
    }
    // mirror of ensureDeep: read leaf data back, recursing through host pointers (never copy the device
    // pointer slots back - they hold device addresses)
    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private def readDeep(local: Long, depth: Long): Unit =
      if (depth == 0) readAlloc(local)
      else {
        val (b, sz) = vm.findAlloc(local)
        var i       = 0L
        while (local + (i + 1) * 8 <= b + sz) {
          val host = vm.loadPtr(local + i * 8)
          if (host != 0) readDeep(host, depth - 1)
          i += 1
        }
      }

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    private var graphNodes = Vector.empty[Long]
    private def discover(root: Long): Vector[Long] = {
      val nodes = mutable.ArrayBuffer.empty[Long]
      val seen  = mutable.HashSet.empty[Long]
      def go(n: Long): Unit =
        if (n != 0 && seen.add(n)) { nodes += n; poolOffsets.foreach(off => go(vm.loadPtr(n + off))) }
      go(root); nodes.toVector
    }

    private def mirrorGraph(root: Long): Long = if (root == 0) 0L
    else {
      val nodes = discover(root)
      val dmap  = nodes.map(n => n -> ensureBase(n, 0)).toMap
      nodes.foreach { n =>
        val d = dmap(n)
        poolOffsets.foreach { off =>
          val child = vm.loadPtr(n + off)
          vm.storePtr(d + off, if (child == 0) 0L else dmap(child))
        }
      }
      graphNodes = nodes
      dmap(root)
    }
    @SuppressWarnings(Array("bonsai:complexity"))
    private def readGraph(): Unit = graphNodes.foreach { host =>
      val (b, sz) = vm.findAlloc(host)
      if (!visited(b)) {
        visited += b
        val saved = poolOffsets.map(off => vm.loadPtr(host + off))
        table.get(b).foreach { case (d, _) => vm.copy(b, d, sz) }
        poolOffsets.zip(saved).foreach { case (off, ptr) => vm.storePtr(host + off, ptr) }
      }
    }

    val handler: Foreign = (name, args, _) => {
      def a(i: Int): Long = args(i)._2 match { case V.I(x) => x; case V.D(d) => d.toLong; case V.U => 0L }
      name match {
        case RuntimeAbi.SmaAlloc =>
          val (local, size) = (a(0), a(1))
          V.I(table.get(local) match {
            case Some((d, _)) => d
            case _            => val d = vm.allocDevice(size); vm.copy(d, local, size); table(local) = (d, size); d
          })
        case RuntimeAbi.SmaEnsure      => V.I(ensure(a(0), 0))
        case RuntimeAbi.SmaEnsureMin   => V.I(ensure(a(0), a(1)))
        case RuntimeAbi.SmaEnsureDeep  => V.I(ensureDeep(a(0), a(1)))
        case RuntimeAbi.SmaPointeeSize => val (b, sz) = vm.findAlloc(a(0)); V.I(b + sz - a(0))
        case RuntimeAbi.SmaPatch       => vm.storePtr(a(0) + a(1), a(2)); V.U
        case RuntimeAbi.SmaReadAlloc   => readAlloc(a(0)); V.U
        case RuntimeAbi.SmaReadDeep    => readDeep(a(0), a(1)); V.U
        case RuntimeAbi.SmaReadSlot    => readSlot(a(0)); V.U
        case RuntimeAbi.SmaVisitClear  => visited.clear(); V.U
        case RuntimeAbi.SmaMirrorGraph => V.I(mirrorGraph(a(0)))
        case RuntimeAbi.SmaReadGraph   => readGraph(); V.U
        case RuntimeAbi.SmaPoolReset   => poolOffsets.clear(); V.U
        case RuntimeAbi.SmaPoolPtr     => poolOffsets += a(0); V.U
        case other                     => sys.error(s"unsupported foreign $other")
      }
    }
  }
}
