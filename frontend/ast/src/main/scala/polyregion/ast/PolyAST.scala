package polyregion.ast

import scala.annotation.targetName
import scala.collection.immutable.ArraySeq
import polyregion.ast.PolyAST.Type.Space
import polyregion.ast.PolyAST.Type.Kind

object PolyAST {

  trait NoIdentity {
    @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
    override def equals(that: Any): Boolean = that != null && that.getClass == this.getClass
    override def hashCode(): Int            = getClass.hashCode
  }

  object Sym {
    def apply(raw: String): Sym = {
      require(raw.trim.nonEmpty)
      Sym(raw.trim.split('.').toList)
    }
    def unapply(xs: List[String]): Option[(Sym, String)] =
      xs.lastOption.map(x => Sym(xs.init) -> x)
  }

  case class Sym(fqn: List[String]) derives MsgPack.Codec {
    @targetName("append")
    infix def :+(s: String): Sym = Sym(fqn :+ s)
    @targetName("concat")
    infix def ~(s: Sym): Sym = Sym(fqn ++ s.fqn)
    def last: String         = fqn.last
    def fqcn: String         = fqn.mkString(".")
  }

  object Type {
    extension (space: Space) {
      def canonicalName: String = space match {
        case Space.Global   => ""
        case Space.Local    => "^Local"
        case Space.Private  => "^Private"
        case Space.Constant => "^Constant"
      }
    }

    extension (t: Type) {
      def canonicalName: String = t match {
        case Type.Struct(name, args) => s"${name.fqcn}<${args.map(_.canonicalName).mkString(",")}>"
        case Type.Ptr(c, s)          => s"${c.canonicalName}*${s.canonicalName}"
        case Type.Arr(c, l, s)       => s"${c.canonicalName}[$l]${s.canonicalName}"
        case Type.Var(name, size)    => size.fold(s"#$name")(n => s"#$name:size=$n")
        case Type.FnRef(name)        => s"&${name.fqcn}"
        case Type.Exec(tv, args, rtn) =>
          s"<${tv.map(_.canonicalName).mkString(",")}>(${args.map(_.canonicalName).mkString(",")}) => ${rtn.canonicalName}"
        case Type.Float16 => "F16"
        case Type.Float32 => "F32"
        case Type.Float64 => "F64"
        case Type.IntU8   => "U8"
        case Type.IntU16  => "U16"
        case Type.IntU32  => "U32"
        case Type.IntU64  => "U64"
        case Type.IntS8   => "I8"
        case Type.IntS16  => "I16"
        case Type.IntS32  => "I32"
        case Type.IntS64  => "I64"
        case Type.Nothing => "Nothing"
        case Type.Unit0   => "Unit0"
        case Type.Bool1   => "Bool1"
      }
    }

    enum Space derives MsgPack.Codec { case Global, Local, Private, Constant }
    enum Kind derives MsgPack.Codec  { case None, Ref, Integral, Fractional  }
  }

  case class SourcePosition(file: String, line: Int, col: Option[Int]) derives MsgPack.Codec

  case class Origin(
      pos: Option[SourcePosition] = None,
      source: Option[String] = None,
      inlinedFrom: Option[Sym] = None
  ) extends NoIdentity derives MsgPack.Codec

  case class Named(symbol: String, tpe: Type, origin: Origin = Origin()) derives MsgPack.Codec

  enum Type(val kind: Type.Kind) derives MsgPack.Codec {
    case Float16 extends Type(Type.Kind.Fractional)
    case Float32 extends Type(Type.Kind.Fractional)
    case Float64 extends Type(Type.Kind.Fractional)

    case IntU8  extends Type(Type.Kind.Integral)
    case IntU16 extends Type(Type.Kind.Integral)
    case IntU32 extends Type(Type.Kind.Integral)
    case IntU64 extends Type(Type.Kind.Integral)

    case IntS8  extends Type(Type.Kind.Integral)
    case IntS16 extends Type(Type.Kind.Integral)
    case IntS32 extends Type(Type.Kind.Integral)
    case IntS64 extends Type(Type.Kind.Integral)

    case Nothing extends Type(Type.Kind.None)
    case Unit0   extends Type(Type.Kind.None)
    case Bool1   extends Type(Type.Kind.Integral)

    case Struct(name: Sym, args: List[Type])             extends Type(Type.Kind.Ref)
    case Ptr(comp: Type, space: Type.Space)              extends Type(Type.Kind.Ref)
    case Arr(comp: Type, length: Int, space: Type.Space) extends Type(Type.Kind.Ref)

    case Var(name: String, exactSizeInBytes: Option[Int] = None)    extends Type(Type.Kind.None)
    case Exec(tpeVars: List[Type.Var], args: List[Type], rtn: Type) extends Type(Type.Kind.None)
    case FnRef(name: Sym)                                           extends Type(Type.Kind.None)
  }

  enum Region derives MsgPack.Codec {
    case Rooted(root: Named)
    case Opaque
  }

  enum PathStep derives MsgPack.Codec {
    case Field(name: String)
    case Deref
    case Index(idx: Int)
    case IndexDyn(idx: Term)
  }

  @SuppressWarnings(Array("bonsai:identical-cases"))
  enum Term(val tpe: Type) derives MsgPack.Codec {
    case Float16Const(value: Float)  extends Term(Type.Float16)
    case Float32Const(value: Float)  extends Term(Type.Float32)
    case Float64Const(value: Double) extends Term(Type.Float64)

    case IntU8Const(value: Byte)  extends Term(Type.IntU8)
    case IntU16Const(value: Char) extends Term(Type.IntU16)
    case IntU32Const(value: Int)  extends Term(Type.IntU32)
    case IntU64Const(value: Long) extends Term(Type.IntU64)

    case IntS8Const(value: Byte)   extends Term(Type.IntS8)
    case IntS16Const(value: Short) extends Term(Type.IntS16)
    case IntS32Const(value: Int)   extends Term(Type.IntS32)
    case IntS64Const(value: Long)  extends Term(Type.IntS64)

    case Unit0Const                                                  extends Term(Type.Unit0)
    case Bool1Const(value: Boolean)                                  extends Term(Type.Bool1)
    case NullPtrConst(comp: Type, space: Type.Space, region: Region) extends Term(Type.Ptr(comp, space))
    case StringConst(value: String) extends Term(Type.Ptr(Type.IntS8, Type.Space.Constant))
    case Poison(t: Type)            extends Term(t)

    /** Holds a type-dependent value until specialisation makes its representation concrete. */
    case Defer(t: Type) extends Term(t)

    case Select(root: Named, steps: List[PathStep], override val tpe: Type) extends Term(tpe)
  }

  @SuppressWarnings(Array("bonsai:identical-cases"))
  enum Expr(val tpe: Type) derives MsgPack.Codec {
    case Alias(ref: Term)                        extends Expr(ref.tpe)
    case SpecOp(op: Spec)                        extends Expr(op.tpe)
    case MathOp(op: Math)                        extends Expr(op.tpe)
    case IntrOp(op: Intr)                        extends Expr(op.tpe)
    case Cast(from: Term, as: Type)              extends Expr(as)
    case BitCast(from: Term, as: Type)           extends Expr(as)
    case Index(lhs: Term, idx: Term, comp: Type) extends Expr(comp)
    case RefTo(lhs: Term, idx: Option[Term], comp: Type, space: Type.Space, region: Region)
        extends Expr(Type.Ptr(comp, space))
    case Alloc(comp: Type, size: Term, space: Type.Space, region: Region) extends Expr(Type.Ptr(comp, space))
    case Invoke(
        callee: Type,
        tpeArgs: List[Type],
        receiver: Option[Term],
        args: List[Term],
        rtn: Type
    )                                                           extends Expr(rtn)
    case ForeignCall(name: String, args: List[Term], rtn: Type) extends Expr(rtn)
    case OffsetOf(structTpe: Type, field: String)               extends Expr(Type.IntU64)
    case SizeOf(forTpe: Type)                                   extends Expr(Type.IntU64)
  }

  case class ExceptionKind(tpe: Type, sourceName: String) derives MsgPack.Codec {
    def catches(raised: ExceptionKind)(convertible: (Type, Type) => Boolean): Boolean =
      if (tpe == raised.tpe) sourceName == raised.sourceName
      else
        (tpe, raised.tpe) match {
          case (Type.Ptr(_, _), Type.Ptr(Type.Nothing, Type.Space.Constant)) => true
          case (caught: Type.Ptr, Type.Ptr(_, _))                            => convertible(raised.tpe, caught)
          case _                                                             => convertible(raised.tpe, tpe)
        }
  }

  object Handler {
    def convertible(defs: Map[Sym, StructDef], projects: (Type, Type) => Boolean)(raised: Type, caught: Type): Boolean =
      (raised, caught) match {
        case (s: Type.Struct, Type.Struct(_, _)) =>
          defs.get(s.name).exists(_.parents.contains(caught)) && projects(raised, caught)
        case (Type.Ptr(Type.Nothing, Type.Space.Constant), Type.Ptr(_, _))        => true
        case (Type.Ptr(from, _), Type.Ptr(Type.Unit0, _)) if from != Type.Nothing => true
        case (Type.Ptr(from: Type.Struct, _), Type.Ptr(to: Type.Struct, _)) =>
          defs.get(from.name).exists(_.parents.contains(to)) && projects(from, to)
        case _ => false
      }

    def validationErrors(handler: Handler): List[String] = {
      val binder = (handler.caught, handler.binder) match {
        case (None, Some(_)) => List("catch-all handler cannot bind a value")
        case (Some(caught), Some(value)) if !(value.tpe == caught.tpe || (value.tpe match {
              case Type.Ptr(component, _) => component == caught.tpe
              case _                      => false
            })) =>
          List(s"handler binder type ${value.tpe.repr} does not match caught type ${caught.tpe.repr}")
        case _ => Nil
      }
      val identity =
        handler.caught.toList.flatMap(x => Option.when(x.sourceName.trim.isEmpty)("handler source identity is empty"))
      binder ::: identity
    }
  }

  case class Handler(
      caught: Option[ExceptionKind], // `caught` of None is a catch-all and `binder` of None discards the raised value
      binder: Option[Named],
      body: List[Stmt]
  ) derives MsgPack.Codec

  @SuppressWarnings(Array("bonsai:field-stutter"))
  enum Stmt derives MsgPack.Codec {
    case Var(name: Named, expr: Option[Expr], isMutable: Boolean = false)
    case Mut(name: Term.Select, expr: Expr)
    case Update(lhs: Term.Select, idx: Term, value: Term)
    case While(cond: Term, body: List[Stmt])
    case ForRange(induction: Named, lbIncl: Term, ubExcl: Term, step: Term, body: List[Stmt])

    case Break
    case Cont
    case Cond(cond: Term, trueBr: List[Stmt], falseBr: List[Stmt])
    case Return(value: Expr)
    case Annotated(inner: Stmt, pos: Option[SourcePosition] = None, comment: Option[String] = None)
    case Try(body: List[Stmt], handlers: List[Handler], fin: List[Stmt])
    case Raise(value: Term, exceptionKind: ExceptionKind, cleanup: List[Stmt] = Nil)
    case Rethrow
  }

  case class Overload(args: List[Type] = Nil, rtn: Type = Type.Nothing) derives MsgPack.Codec

  enum AtomicOp derives MsgPack.Codec  { case Xchg, Add, Sub, And, Or, Xor, Min, Max       }
  enum MemScope derives MsgPack.Codec  { case Subgroup, Workgroup, Device, System          }
  enum MemOrder derives MsgPack.Codec  { case Relaxed, Acquire, Release, AcqRel, SeqCst    }
  enum Direction derives MsgPack.Codec { case LocalToRemote, RemoteToLocal, RemoteToRemote }

  object Spec {
    inline def ContextType: Type.Ptr       = Type.Ptr(Type.IntU8, Type.Space.Global)
    inline def GpuIndex: List[Overload]    = List(Overload(List(Type.IntU32), Type.IntU32))
    inline def NullaryUnit: List[Overload] = List(Overload(List.empty[Type], Type.Unit0))
    inline def NullaryU32: List[Overload]  = List(Overload(List.empty[Type], Type.IntU32))
    inline def AssertSig: List[Overload] = List(
      Overload(List(Type.IntU32, Type.Ptr(Type.IntS8, Type.Space.Constant)), Type.Unit0)
    )
    inline def Unchecked: List[Overload] = List.empty[Overload]
  }
  @SuppressWarnings(Array("bonsai:common-factor", "bonsai:identical-cases"))
  enum Spec(val overloads: List[Overload], val terms: List[Term], val tpe: Type) derives MsgPack.Codec {
    case Assert(code: Term, message: Term) extends Spec(Spec.AssertSig, List(code, message), Type.Unit0)
    case GpuBarrierGlobal                  extends Spec(Spec.NullaryUnit, List.empty[Term], Type.Unit0)
    case GpuBarrierLocal                   extends Spec(Spec.NullaryUnit, List.empty[Term], Type.Unit0)
    case GpuBarrierAll                     extends Spec(Spec.NullaryUnit, List.empty[Term], Type.Unit0)
    case GpuFenceGlobal                    extends Spec(Spec.NullaryUnit, List.empty[Term], Type.Unit0)
    case GpuFenceLocal                     extends Spec(Spec.NullaryUnit, List.empty[Term], Type.Unit0)
    case GpuFenceAll                       extends Spec(Spec.NullaryUnit, List.empty[Term], Type.Unit0)
    case GpuGlobalIdx(dim: Term)           extends Spec(Spec.GpuIndex, List(dim), Type.IntU32)
    case GpuGlobalSize(dim: Term)          extends Spec(Spec.GpuIndex, List(dim), Type.IntU32)
    case GpuGroupIdx(dim: Term)            extends Spec(Spec.GpuIndex, List(dim), Type.IntU32)
    case GpuGroupSize(dim: Term)           extends Spec(Spec.GpuIndex, List(dim), Type.IntU32)
    case GpuLocalIdx(dim: Term)            extends Spec(Spec.GpuIndex, List(dim), Type.IntU32)
    case GpuLocalSize(dim: Term)           extends Spec(Spec.GpuIndex, List(dim), Type.IntU32)
    case GpuLaneIdx                        extends Spec(Spec.NullaryU32, List.empty[Term], Type.IntU32)
    case GpuSubgroupSize                   extends Spec(Spec.NullaryU32, List.empty[Term], Type.IntU32)
    case GpuShuffleDown(value: Term, delta: Term, width: Term, mask: Term, rtn: Type)
        extends Spec(Spec.Unchecked, List(value, delta, width, mask), rtn)
    case GpuShuffleUp(value: Term, delta: Term, width: Term, mask: Term, rtn: Type)
        extends Spec(Spec.Unchecked, List(value, delta, width, mask), rtn)
    case GpuShuffleIdx(value: Term, srcLane: Term, width: Term, mask: Term, rtn: Type)
        extends Spec(Spec.Unchecked, List(value, srcLane, width, mask), rtn)
    case GpuShuffleXor(value: Term, laneMask: Term, width: Term, mask: Term, rtn: Type)
        extends Spec(Spec.Unchecked, List(value, laneMask, width, mask), rtn)
    case GpuSubgroupBarrier(mask: Term)
        extends Spec(List(Overload(List(Type.IntU32), Type.Unit0)), List(mask), Type.Unit0)
    case GpuBallot(mask: Term, pred: Term)
        extends Spec(List(Overload(List(Type.IntU32, Type.Bool1), Type.IntU32)), List(mask, pred), Type.IntU32)
    case GpuVoteAny(mask: Term, pred: Term)
        extends Spec(List(Overload(List(Type.IntU32, Type.Bool1), Type.Bool1)), List(mask, pred), Type.Bool1)
    case GpuVoteAll(mask: Term, pred: Term)
        extends Spec(List(Overload(List(Type.IntU32, Type.Bool1), Type.Bool1)), List(mask, pred), Type.Bool1)
    case GpuAtomicRMW(op: AtomicOp, ptr: Term, value: Term, scope: MemScope, order: MemOrder, rtn: Type)
        extends Spec(Spec.Unchecked, List(ptr, value), rtn)
    case GpuAtomicCAS(ptr: Term, expected: Term, desired: Term, scope: MemScope, order: MemOrder, rtn: Type)
        extends Spec(Spec.Unchecked, List(ptr, expected, desired), rtn)
    case GpuGroupReduce(op: AtomicOp, value: Term, rtn: Type)        extends Spec(Spec.Unchecked, List(value), rtn)
    case GpuGroupInclusiveScan(op: AtomicOp, value: Term, rtn: Type) extends Spec(Spec.Unchecked, List(value), rtn)
    case GpuGroupExclusiveScan(op: AtomicOp, value: Term, rtn: Type) extends Spec(Spec.Unchecked, List(value), rtn)
    case GpuVolatileLoad(ptr: Term, rtn: Type)                       extends Spec(Spec.Unchecked, List(ptr), rtn)
    case GpuVolatileStore(ptr: Term, value: Term) extends Spec(Spec.Unchecked, List(ptr, value), Type.Unit0)
    case RemoteLaunch(
        context: Term,
        kernel: Term,
        tpeArgs: List[Type],
        gridX: Term,
        gridY: Term,
        gridZ: Term,
        blockX: Term,
        blockY: Term,
        blockZ: Term,
        shmem: Term,
        args: List[Term]
    ) extends Spec(
          Spec.Unchecked,
          context :: kernel :: gridX :: gridY :: gridZ :: blockX :: blockY :: blockZ :: shmem :: args,
          Type.Unit0
        )
    case RemoteAlloc(context: Term, bytes: Term)
        extends Spec(Spec.Unchecked, List(context, bytes), Type.Ptr(Type.IntU8, Type.Space.Global))
    case RemoteTempAlloc(context: Term, bytes: Term)
        extends Spec(Spec.Unchecked, List(context, bytes), Type.Ptr(Type.IntU8, Type.Space.Global))
    case RemoteFree(context: Term, ptr: Term) extends Spec(Spec.Unchecked, List(context, ptr), Type.Unit0)
    case RemoteMemcpy(context: Term, dst: Term, src: Term, bytes: Term, direction: Direction)
        extends Spec(Spec.Unchecked, List(context, dst, src, bytes), Type.Unit0)
    case RemoteSync(context: Term) extends Spec(Spec.Unchecked, List(context), Type.Unit0)
    case RemoteExtent(context: Term, ptr: Term, bytes: Term)
        extends Spec(Spec.Unchecked, List(context, ptr, bytes), Type.Unit0)
  }

  object Intr {
    inline def UnaryUniformNumeric: List[Overload] = List(
      Overload(List(Type.Float16), Type.Float16),
      Overload(List(Type.Float32), Type.Float32),
      Overload(List(Type.Float64), Type.Float64),
      Overload(List(Type.IntU8), Type.IntU8),
      Overload(List(Type.IntU16), Type.IntU16),
      Overload(List(Type.IntU32), Type.IntU32),
      Overload(List(Type.IntU64), Type.IntU64),
      Overload(List(Type.IntS8), Type.IntS8),
      Overload(List(Type.IntS16), Type.IntS16),
      Overload(List(Type.IntS32), Type.IntS32),
      Overload(List(Type.IntS64), Type.IntS64)
    )

    inline def BinaryUniformNumeric: List[Overload] = List(
      Overload(List(Type.Float16, Type.Float16), Type.Float16),
      Overload(List(Type.Float32, Type.Float32), Type.Float32),
      Overload(List(Type.Float64, Type.Float64), Type.Float64),
      Overload(List(Type.IntU8, Type.IntU8), Type.IntU8),
      Overload(List(Type.IntU16, Type.IntU16), Type.IntU16),
      Overload(List(Type.IntU32, Type.IntU32), Type.IntU32),
      Overload(List(Type.IntU64, Type.IntU64), Type.IntU64),
      Overload(List(Type.IntS8, Type.IntS8), Type.IntS8),
      Overload(List(Type.IntS16, Type.IntS16), Type.IntS16),
      Overload(List(Type.IntS32, Type.IntS32), Type.IntS32),
      Overload(List(Type.IntS64, Type.IntS64), Type.IntS64)
    )

    inline def BinaryUniformIntegral: List[Overload] = List(
      Overload(List(Type.IntU8, Type.IntU8), Type.IntU8),
      Overload(List(Type.IntU16, Type.IntU16), Type.IntU16),
      Overload(List(Type.IntU32, Type.IntU32), Type.IntU32),
      Overload(List(Type.IntU64, Type.IntU64), Type.IntU64),
      Overload(List(Type.IntS8, Type.IntS8), Type.IntS8),
      Overload(List(Type.IntS16, Type.IntS16), Type.IntS16),
      Overload(List(Type.IntS32, Type.IntS32), Type.IntS32),
      Overload(List(Type.IntS64, Type.IntS64), Type.IntS64)
    )

    inline def UnaryUniformIntegral: List[Overload] = List(
      Overload(List(Type.IntU8), Type.IntU8),
      Overload(List(Type.IntU16), Type.IntU16),
      Overload(List(Type.IntU32), Type.IntU32),
      Overload(List(Type.IntU64), Type.IntU64),
      Overload(List(Type.IntS8), Type.IntS8),
      Overload(List(Type.IntS16), Type.IntS16),
      Overload(List(Type.IntS32), Type.IntS32),
      Overload(List(Type.IntS64), Type.IntS64)
    )

    inline def BinaryUniformLogic: List[Overload] = List(
      Overload(List(Type.Float16, Type.Float16), Type.Bool1),
      Overload(List(Type.Float32, Type.Float32), Type.Bool1),
      Overload(List(Type.Float64, Type.Float64), Type.Bool1),
      Overload(List(Type.IntU8, Type.IntU8), Type.Bool1),
      Overload(List(Type.IntU16, Type.IntU16), Type.Bool1),
      Overload(List(Type.IntU32, Type.IntU32), Type.Bool1),
      Overload(List(Type.IntU64, Type.IntU64), Type.Bool1),
      Overload(List(Type.IntS8, Type.IntS8), Type.Bool1),
      Overload(List(Type.IntS16, Type.IntS16), Type.Bool1),
      Overload(List(Type.IntS32, Type.IntS32), Type.Bool1),
      Overload(List(Type.IntS64, Type.IntS64), Type.Bool1)
    )
    inline def UnaryUniformSIntegral: List[Overload] = List(
      Overload(List(Type.IntS8), Type.IntS8),
      Overload(List(Type.IntS16), Type.IntS16),
      Overload(List(Type.IntS32), Type.IntS32),
      Overload(List(Type.IntS64), Type.IntS64)
    )

    inline def BinaryUniformBool: List[Overload] = List(Overload(List(Type.Bool1, Type.Bool1), Type.Bool1))
    inline def GpuIndex: List[Overload]          = List(Overload(List(Type.IntU32), Type.IntU32))
    inline def NullaryUnit: List[Overload]       = List(Overload(List.empty[Type], Type.Unit0))
  }
  @SuppressWarnings(Array("bonsai:common-factor", "bonsai:identical-cases"))
  enum Intr(val overloads: List[Overload], val terms: List[Term], val tpe: Type) derives MsgPack.Codec {
    case BNot(x: Term, rtn: Type)          extends Intr(Intr.UnaryUniformIntegral, List(x), rtn)
    case LogicNot(x: Term)                 extends Intr(Intr.BinaryUniformBool, List(x), Type.Bool1)
    case Pos(x: Term, rtn: Type)           extends Intr(Intr.BinaryUniformNumeric, List(x), rtn)
    case Neg(x: Term, rtn: Type)           extends Intr(Intr.BinaryUniformNumeric, List(x), rtn)
    case Add(x: Term, y: Term, rtn: Type)  extends Intr(Intr.BinaryUniformNumeric, List(x, y), rtn)
    case Sub(x: Term, y: Term, rtn: Type)  extends Intr(Intr.BinaryUniformNumeric, List(x, y), rtn)
    case Mul(x: Term, y: Term, rtn: Type)  extends Intr(Intr.BinaryUniformNumeric, List(x, y), rtn)
    case Div(x: Term, y: Term, rtn: Type)  extends Intr(Intr.BinaryUniformNumeric, List(x, y), rtn)
    case Rem(x: Term, y: Term, rtn: Type)  extends Intr(Intr.BinaryUniformNumeric, List(x, y), rtn)
    case Min(x: Term, y: Term, rtn: Type)  extends Intr(Intr.BinaryUniformNumeric, List(x, y), rtn)
    case Max(x: Term, y: Term, rtn: Type)  extends Intr(Intr.BinaryUniformNumeric, List(x, y), rtn)
    case BAnd(x: Term, y: Term, rtn: Type) extends Intr(Intr.BinaryUniformIntegral, List(x, y), rtn)
    case BOr(x: Term, y: Term, rtn: Type)  extends Intr(Intr.BinaryUniformIntegral, List(x, y), rtn)
    case BXor(x: Term, y: Term, rtn: Type) extends Intr(Intr.BinaryUniformIntegral, List(x, y), rtn)
    case BSL(x: Term, y: Term, rtn: Type)  extends Intr(Intr.BinaryUniformIntegral, List(x, y), rtn)
    case BSR(x: Term, y: Term, rtn: Type)  extends Intr(Intr.BinaryUniformIntegral, List(x, y), rtn)
    case BZSR(x: Term, y: Term, rtn: Type) extends Intr(Intr.BinaryUniformIntegral, List(x, y), rtn)
    case PopCount(x: Term, rtn: Type)      extends Intr(Intr.UnaryUniformIntegral, List(x), rtn)
    case LogicAnd(x: Term, y: Term)        extends Intr(Intr.BinaryUniformBool, List(x, y), Type.Bool1)
    case LogicOr(x: Term, y: Term)         extends Intr(Intr.BinaryUniformBool, List(x, y), Type.Bool1)
    case LogicEq(x: Term, y: Term)         extends Intr(Intr.BinaryUniformLogic, List(x, y), Type.Bool1)
    case LogicNeq(x: Term, y: Term)        extends Intr(Intr.BinaryUniformLogic, List(x, y), Type.Bool1)
    case LogicLte(x: Term, y: Term)        extends Intr(Intr.BinaryUniformLogic, List(x, y), Type.Bool1)
    case LogicGte(x: Term, y: Term)        extends Intr(Intr.BinaryUniformLogic, List(x, y), Type.Bool1)
    case LogicLt(x: Term, y: Term)         extends Intr(Intr.BinaryUniformLogic, List(x, y), Type.Bool1)
    case LogicGt(x: Term, y: Term)         extends Intr(Intr.BinaryUniformLogic, List(x, y), Type.Bool1)
  }

  object Math {
    inline def UnaryUniformFractional: List[Overload] = List(
      Overload(List(Type.Float16), Type.Float16),
      Overload(List(Type.Float32), Type.Float32),
      Overload(List(Type.Float64), Type.Float64)
    )
    inline def BinaryUniformFractional: List[Overload] = List(
      Overload(List(Type.Float16, Type.Float16), Type.Float16),
      Overload(List(Type.Float32, Type.Float32), Type.Float32),
      Overload(List(Type.Float64, Type.Float64), Type.Float64)
    )
    inline def TernaryUniformFractional: List[Overload] = List(
      Overload(List(Type.Float16, Type.Float16, Type.Float16), Type.Float16),
      Overload(List(Type.Float32, Type.Float32, Type.Float32), Type.Float32),
      Overload(List(Type.Float64, Type.Float64, Type.Float64), Type.Float64)
    )
  }
  @SuppressWarnings(Array("bonsai:common-factor", "bonsai:identical-cases"))
  enum Math(val overloads: List[Overload], val terms: List[Term], val tpe: Type) derives MsgPack.Codec {
    case Abs(x: Term, rtn: Type)                   extends Math(Intr.BinaryUniformNumeric, List(x), rtn)
    case Sin(x: Term, rtn: Type)                   extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Cos(x: Term, rtn: Type)                   extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Tan(x: Term, rtn: Type)                   extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Asin(x: Term, rtn: Type)                  extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Acos(x: Term, rtn: Type)                  extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Atan(x: Term, rtn: Type)                  extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Sinh(x: Term, rtn: Type)                  extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Cosh(x: Term, rtn: Type)                  extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Tanh(x: Term, rtn: Type)                  extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Signum(x: Term, rtn: Type)                extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Round(x: Term, rtn: Type)                 extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Ceil(x: Term, rtn: Type)                  extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Floor(x: Term, rtn: Type)                 extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Rint(x: Term, rtn: Type)                  extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Sqrt(x: Term, rtn: Type)                  extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Cbrt(x: Term, rtn: Type)                  extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Exp(x: Term, rtn: Type)                   extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Expm1(x: Term, rtn: Type)                 extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Log(x: Term, rtn: Type)                   extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Log1p(x: Term, rtn: Type)                 extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Log10(x: Term, rtn: Type)                 extends Math(Math.UnaryUniformFractional, List(x), rtn)
    case Pow(x: Term, y: Term, rtn: Type)          extends Math(Math.BinaryUniformFractional, List(x, y), rtn)
    case Atan2(x: Term, y: Term, rtn: Type)        extends Math(Math.BinaryUniformFractional, List(x, y), rtn)
    case Hypot(x: Term, y: Term, rtn: Type)        extends Math(Math.BinaryUniformFractional, List(x, y), rtn)
    case Fma(x: Term, y: Term, z: Term, rtn: Type) extends Math(Math.TernaryUniformFractional, List(x, y, z), rtn)
  }

  case class Signature(
      name: Sym,
      tpeVars: List[Type.Var],
      receiver: Option[Type],
      args: List[Type],
      moduleCaptures: List[Type],
      termCaptures: List[Type],
      rtn: Type
  ) derives MsgPack.Codec

  object Arg {
    enum Access derives MsgPack.Codec { case Read, Write, ReadWrite }

    @SuppressWarnings(Array("bonsai:identical-cases"))
    enum SizeExpr derives MsgPack.Codec {
      case Param(index: Int)
      case Const(value: Long)
      case Add(lhs: SizeExpr, rhs: SizeExpr)
      case Mul(lhs: SizeExpr, rhs: SizeExpr)
      case Min(lhs: SizeExpr, rhs: SizeExpr)
      case Result(bound: SizeExpr)
    }

    @SuppressWarnings(Array("bonsai:identical-cases"))
    enum Extent derives MsgPack.Codec {
      case Elements(size: SizeExpr)
      case Bytes(size: SizeExpr)
    }

    case class Boundary(access: Access, extent: Extent) derives MsgPack.Codec
  }
  case class Arg(named: Named, pos: Option[SourcePosition] = None, boundary: Option[Arg.Boundary] = None)
      derives MsgPack.Codec
  object UnionTag {
    enum Test derives MsgPack.Codec { case Eq, Ne, Lt, Ge }
  }
  case class UnionTag(offsetInBytes: Int, widthInBytes: Int, mask: Long, value: Long, test: UnionTag.Test)
      derives MsgPack.Codec
  case class StructDef(
      name: Sym,
      tpeVars: List[Type.Var],
      members: List[Named],
      parents: List[Type.Struct],
      isUnion: Boolean = false,
      unionTag: Option[UnionTag] = None,
      readOnlyMembers: List[String] = Nil
  ) derives MsgPack.Codec

  case class Mirror(
      source: Sym,
      sourceParents: List[Sym],
      structDef: StructDef,
      functions: List[Function],
      dependencies: List[StructDef]
  ) derives MsgPack.Codec

  object Function {
    enum Visibility derives MsgPack.Codec { case Internal, Exported }
    enum FpMode derives MsgPack.Codec     { case Relaxed, Strict    }
    enum Affinity derives MsgPack.Codec   { case Offload, Host      }
  }
  case class FunctionDecl(
      name: Sym,
      tpeVars: List[Type.Var],
      receiver: Option[Arg],
      args: List[Arg],
      moduleCaptures: List[Arg],
      termCaptures: List[Arg],
      rtn: Type,
      affinity: Function.Affinity
  ) derives MsgPack.Codec

  enum CallConvention derives MsgPack.Codec { case RegularCall, OffloadEntry }

  case class Function(
      decl: FunctionDecl,
      body: List[Stmt],
      visibility: Function.Visibility,
      fpMode: Function.FpMode,
      convention: CallConvention,
      implements: Option[Sym] = None,
      requiredCapabilities: List[String] = Nil
  ) derives MsgPack.Codec {
    export decl.{affinity, args, moduleCaptures, name, receiver, rtn, termCaptures, tpeVars}
  }

  case class MetaEntry(key: String, value: String) derives MsgPack.Codec
  case class Interface(name: Sym, declarations: List[FunctionDecl], metadata: List[MetaEntry] = Nil)
      derives MsgPack.Codec

  object Program {
    case class TypeSize(tpe: Type, sizeInBytes: Int) derives MsgPack.Codec

    case class LinkRequest(
        packages: List[Package],
        consumer: Program,
        capabilities: List[String] = Nil,
        typeSizes: List[TypeSize] = Nil,
        stackDepth: Option[Int] = None,
        logicalAddressing: Boolean = false
    ) derives MsgPack.Codec
  }

  case class Program(
      entry: Option[Function],
      functions: List[Function],
      defs: List[StructDef],
      phase: Pass.Phase = Pass.Phase.Initial,
      metadata: List[MetaEntry] = Nil
  ) derives MsgPack.Codec {
    def hostFunctions: List[Function]     = functions.filter(_.affinity == Function.Affinity.Host)
    def offloadFunctions: List[Function]  = functions.filter(_.affinity == Function.Affinity.Offload)
    def meta(key: String): Option[String] = metadata.find(_.key == key).map(_.value)
  }

  object Package {
    case class Fragment(identity: String, program: Program) derives MsgPack.Codec

    case class LinkRequest(
        interface: Interface,
        fragments: List[Fragment],
        capabilities: List[String] = Nil,
        pruneUnimplementedDeclarations: Boolean = false
    ) derives MsgPack.Codec
  }

  case class Package(interface: Interface, program: Program) derives MsgPack.Codec

  object StructLayout {
    case class Member(name: Named, offsetInBytes: Long, sizeInBytes: Long) derives MsgPack.Codec
  }
  case class StructLayout(
      name: String,
      sizeInBytes: Long,
      alignment: Long,
      members: List[StructLayout.Member]
  ) derives MsgPack.Codec

  object Compile {
    case class Module(
        moduleName: String,
        format: Int,
        kind: Int,
        target: Int,
        features: List[String],
        image: ArraySeq[Byte]
    ) derives MsgPack.Codec

    case class Root(
        name: String,
        modules: List[String],
        implementations: List[String] = Nil,
        unfit: List[String] = Nil
    ) derives MsgPack.Codec

    case class Bundle(
        hostObject: ArraySeq[Byte],
        remoteModules: List[Module],
        implementations: List[String] = Nil,
        unfit: List[String] = Nil,
        roots: List[Root] = Nil
    ) derives MsgPack.Codec

    case class Event(
        epochMillis: Long,
        elapsedNanos: Long,
        name: String,
        data: String,
        items: List[Event] = Nil
    ) derives MsgPack.Codec

    case class Result(
        binary: Option[ArraySeq[Byte]],
        features: List[String],
        events: List[Event],
        layouts: List[StructLayout],
        messages: String,
        entryArgs: List[Named] = Nil,
        scratch: List[String] = Nil
    ) derives MsgPack.Codec
  }

  object Pass {
    enum Phase derives MsgPack.Codec { case Initial, PostMono }
    case class Arg(name: String, value: String) derives MsgPack.Codec
    case class Spec(name: String, args: List[Arg]) derives MsgPack.Codec
    case class Pipeline(steps: List[Spec]) derives MsgPack.Codec
    case class RunResult(program: Program, event: Compile.Event) derives MsgPack.Codec
  }

  object PolyPassAbi {

    inline val Version    = 2
    inline val Prefix     = "polypass_"
    inline val EnvPlugins = "POLYPASS_PLUGINS"

    object Status {
      inline val Ok            = 0
      inline val AllocFailed   = 1
      inline val PipelineError = 2
      inline val UnknownPass   = 3
      inline val AbiMismatch   = 4
    }
    def docs(d: String): Nothing = ???

    object AbiVersion {
      def apply(): Int = docs("ABI version the plugin was built against; polyc refuses mismatched plugins.")
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object PassCount {
      def apply(): Long                   = docs("Number of passes this plugin contributes.")
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object PassName {
      def apply(i: Long): String =
        docs("Bare identifier of the i-th pass (e.g. \"FullOpt\"). Process-lifetime; NULL if i out of range.")
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object PassDescr {
      def apply(i: Long): String =
        docs("Optional human-readable description of the i-th pass; may return NULL or \"\".")
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object RunPasses {
      def apply(steps: List[String], in: Array[Byte]): Array[Byte] = docs(
        "Run the NULL-terminated `steps` list against `in` (msgpack Program); steps share in-process state. On Ok, *out is a malloc'd PassRunResult; caller frees via " +
          Free.Name + "."
      )
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object LastError {
      def apply(): String = docs(
        "NUL-terminated diagnostic for the most recent non-Ok status. Valid until the next " + RunPasses.Name +
          " call; NULL when no error is set."
      )
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object Free {
      @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
      def apply(ptr: Any): Unit           = docs("Release a buffer returned by " + RunPasses.Name + ".")
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }
  }

  object PolyPackageAbi {

    inline val Version = 3
    inline val Prefix  = "polypackage_"

    object Status {
      inline val Ok          = 0
      inline val AllocFailed = 1
      inline val Invalid     = 2
      inline val AbiMismatch = 3
    }
    def docs(d: String): Nothing = ???

    object AbiVersion {
      def apply(): Int                    = docs("ABI version of the non-composable package service.")
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object LinkPackage {
      def apply(request: Array[Byte]): Array[Byte] = docs(
        "Link a versioned PackageLinkRequest into a Package encoded with the package-service wire schema."
      )
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object LinkProgram {
      def apply(request: Array[Byte]): Array[Byte] = docs(
        "Link a versioned ProgramLinkRequest into a Program encoded with the package-service wire schema."
      )
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object SelectImplementations {
      def apply(request: Array[Byte]): Array[Byte] = docs(
        "Resolve the implementation each root of a versioned ProgramLinkRequest binds, as link-implementation metadata of an empty Program."
      )
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object LastError {
      def apply(): String = docs(
        "NUL-terminated diagnostic for the most recent failed package operation; NULL when no error is set."
      )
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object Free {
      @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
      def apply(ptr: Any): Unit           = docs("Release a buffer returned by a package operation.")
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }
  }

  object PolyJitAbi {

    inline val Version = 3
    inline val Prefix  = "polyc_jit_"

    object Status {
      inline val Ok     = 0
      inline val Failed = 1
    }
    def docs(d: String): Nothing = ???

    object AbiVersion {
      def apply(): Int = docs(
        "ABI version the JIT compiler was built against; the runtime refuses mismatched compilers."
      )
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    // Runtime capture constant keyed by #this field path and canonical type name.
    @SuppressWarnings(Array("scalafix:MutableExposure.exposed-mutable"))
    case class SpecConst(field: String, typeName: String, data: Array[Byte])

    object Compile {
      def apply(
          program: Array[Byte],
          target: Int,
          arch: String,
          pipelineSpec: String,
          opt: Int,
          specialise: List[SpecConst]
      ): Array[Byte] =
        docs(
          "Compile a msgpack Program. Free the result with " + Free.Name + "."
        )
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object LastError {
      def apply(): String = docs(
        "NUL-terminated diagnostic for the most recent non-Ok status; valid until the next " + Compile.Name + " call, NULL when none."
      )
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }

    object Free {
      @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
      def apply(ptr: Any): Unit           = docs("Release a buffer returned by " + Compile.Name + ".")
      transparent inline def Name: String = AbiMacros.cName[this.type](Prefix)
    }
  }

  object Conventions {
    inline val EntryName               = "_main"
    inline val ThisReceiver            = "#this"
    inline val CaptureArg              = "#capture"
    inline val EnvCapture              = "#env"
    inline val TermCaptureStruct       = "#term_capture"
    inline val ArenaRoot               = "#aroot"
    inline val ErrorArg                = "#error"
    inline val AssertedFlag            = "#asserted"
    inline val ExceptionValue          = "#exception"
    inline val ExceptionWhat           = "#exception_what"
    inline val ExceptionCode           = "#exception_code"
    inline val ExceptionWhatSuffix     = "#what"
    inline val ExceptionCodeSuffix     = "#code"
    inline val ElementBoundary         = "#element"
    inline val BaseFieldPrefix         = "#base"
    inline val CellSlotField           = "#cell"
    inline val DispatchTag             = "#tag"
    inline val DispatchTagMeta         = "#dispatch_tag:"
    inline val EmptyStructStorageField = "#empty_struct_storage"
    inline val KernelBundleType        = "KernelBundle"
    inline val LinkImplementationMeta  = "#link_implementation:"
    inline val LinkUnfitMeta           = "#link_unfit:"
    inline val LinkCallableMeta        = "#link_callable:"
    inline val HostAbiMeta             = "#host_abi:"
    inline val HostAbiNoteMeta         = "#host_abi_note:"
    inline val HostGroupState          = "__polyregion_host_group_state"
    inline val SemanticsMeta           = "#semantics"
    inline val SemanticsJvm            = "jvm"

    def assertMessageLimit: Int = 1024

    object Macros {
      inline val PolyreflectTrackAnnotation     = "polyreflect-track"
      inline val PolyreflectRtProtectAnnotation = "polyreflect-rt-protect"
      inline val PolyreflectRtOdrAnnotation     = "polyreflect-rt-odr"
      inline val PolyregionLocalAnnotation      = "__polyregion_local"
      inline val PolyregionElementAnnotation    = "__polyregion_element"
    }
    object RuntimeAbi {
      inline val SmaAlloc        = "polyrt_sma_alloc"
      inline val SmaEnsure       = "polyrt_sma_ensure"
      inline val SmaEnsureMin    = "polyrt_sma_ensure_min"
      inline val SmaEnsureDeep   = "polyrt_sma_ensure_deep"
      inline val SmaEnsureRO     = "polyrt_sma_ensure_ro"
      inline val SmaEnsureMinRO  = "polyrt_sma_ensure_min_ro"
      inline val SmaEnsureDeepRO = "polyrt_sma_ensure_deep_ro"
      inline val SmaPointeeSize  = "polyrt_sma_pointee_size"
      inline val SmaPatch        = "polyrt_sma_patch"
      inline val SmaReadAlloc    = "polyrt_sma_read_alloc"
      inline val SmaReadDeep     = "polyrt_sma_read_deep"
      inline val SmaReadSlot     = "polyrt_sma_read_slot"
      inline val SmaVisitClear   = "polyrt_sma_visit_clear"
      inline val SmaMirrorGraph  = "polyrt_sma_mirror_graph"
      inline val SmaReadGraph    = "polyrt_sma_read_graph"
      inline val SmaPoolReset    = "polyrt_sma_pool_reset"
      inline val SmaPoolPtr      = "polyrt_sma_pool_ptr"
    }
    object HostAbi {
      inline val BuiltinAssert          = "__polyregion_builtin_assert"
      inline val RemoteLaunchMarshalled = "polyrt_remote_launch_marshalled"
      inline val RemoteMalloc           = "polyrt_remote_malloc"
      inline val RemoteTempMalloc       = "polyrt_remote_temp_malloc"
      inline val RemoteFree             = "polyrt_remote_free"
      inline val RemoteMemcpy           = "polyrt_remote_memcpy"
      inline val RemoteSync             = "polyrt_remote_sync"
      inline val RemoteExtent           = "polyrt_remote_extent"
      inline val RemoteFailed           = "polyrt_remote_failed"
      inline val ErrorMessage           = "polyrt_error_message"
      inline val DeviceComputeUnits     = "polyrt_device_compute_units"
      inline val DeviceCudaMajor        = "polyrt_device_cuda_architecture_major"
      inline val DeviceCudaMinor        = "polyrt_device_cuda_architecture_minor"
      inline val DeviceGlobalMemory     = "polyrt_device_global_memory_bytes"
      inline val DeviceKind             = "polyrt_device_kind"
      inline val DeviceLocalMemory      = "polyrt_device_local_memory_bytes"
      inline val DeviceMaxThreads       = "polyrt_device_max_threads_per_block_u64"
      inline val DeviceMemset           = "polyrt_device_memset"
      inline val DeviceSubgroupSize     = "polyrt_device_subgroup_size"
      inline val DeviceUsmAcquire       = "polyrt_device_usm_host_acquire"
      inline val DeviceUsmRelease       = "polyrt_device_usm_host_release"
      inline val HostFree               = "polyrt_host_free"
      inline val HostNew                = "polyrt_host_new"
    }
    object Reflect {
      inline val MirrorBitcodeGlobal = "polyregion_mirror_bc"
      inline val MirrorPrelude       = "__polyregion_mirror_prelude"
      inline val MirrorPostlude      = "__polyregion_mirror_postlude"

      inline val FlagVerbose     = "polyreflect-verbose"
      inline val FlagEarly       = "polyreflect-early"
      inline val FlagLate        = "polyreflect-late"
      inline val PassRecordAlloc = "polyreflect-record-alloc"
      inline val PassStack       = "polyreflect-stack"
      inline val PassMem         = "polyreflect-mem"
      inline val PassLinkMirror  = "polyreflect-link-mirror"
      inline val PassProtectRt   = "polyreflect-protect-rt"
      inline val PassInterpose   = "polyreflect-interpose"
    }
  }

  object Enums {

    private def fourCC(a: Char, b: Char, c: Char, d: Char): Int =
      (a & 0xff) | ((b & 0xff) << 8) | ((c & 0xff) << 16) | ((d & 0xff) << 24)

    enum AssertCode(val value: Int) extends Variant {
      def namespace: String  = "invoke"
      def cppExport: Boolean = true
      case Error             extends AssertCode(fourCC('E', 'R', 'R', 'O'))
      case Assert            extends AssertCode(fourCC('A', 'S', 'R', 'T'))
      case RecursionLimit    extends AssertCode(fourCC('R', 'L', 'I', 'M'))
      case Exception         extends AssertCode(fourCC('E', 'X', 'C', 'P'))
      case Arithmetic        extends AssertCode(fourCC('A', 'R', 'I', 'T'))
      case JvmException      extends AssertCode(fourCC('J', 'E', 'X', 'C'))
      case Runtime           extends AssertCode(fourCC('R', 'N', 'T', 'M'))
      case Allocation        extends AssertCode(fourCC('A', 'L', 'L', 'C'))
      case Unknown(raw: Int) extends AssertCode(raw)
    }

    case class JavaMirror(pkg: String, name: String)
    trait Variant {
      def value: Int
      def namespace: String
      def cppExport: Boolean
      def javaMirror: Option[JavaMirror] = None
      def java: Option[String]           = None
      def javaSize: Option[String]       = None
      final def name: String             = toString
      final def cppName: String          = getClass.getSuperclass.getSimpleName
    }

    enum Backend(val value: Int) extends Variant {
      def namespace: String  = "invoke"
      def cppExport: Boolean = true
      case CUDA              extends Backend(0)
      case HIP               extends Backend(1)
      case HSA               extends Backend(2)
      case OpenCL            extends Backend(3)
      case Vulkan            extends Backend(4)
      case Metal             extends Backend(5)
      case SharedObject      extends Backend(6)
      case RelocatableObject extends Backend(7)
      case LevelZero         extends Backend(8)
    }

    enum Access(val value: Int, override val java: Option[String]) extends Variant {
      def namespace: String                       = "invoke"
      def cppExport: Boolean                      = false
      override def javaMirror: Option[JavaMirror] = Some(JavaMirror("runtime", "Access"))
      case RW extends Access(1, Some("RW"))
      case RO extends Access(2, Some("RO"))
      case WO extends Access(3, Some("WO"))
    }

    enum Target(val value: Int, override val java: Option[String]) extends Variant {
      def namespace: String                       = "compiletime"
      def cppExport: Boolean                      = true
      override def javaMirror: Option[JavaMirror] = Some(JavaMirror("compiler", "Target"))
      case Object_LLVM_HOST            extends Target(10, Some("LLVM_HOST"))
      case Object_LLVM_x86_64          extends Target(11, Some("LLVM_X86_64"))
      case Object_LLVM_AArch64         extends Target(12, Some("LLVM_AARCH64"))
      case Object_LLVM_ARM             extends Target(13, Some("LLVM_ARM"))
      case Object_LLVM_NVPTX64         extends Target(20, Some("LLVM_NVPTX64"))
      case Object_LLVM_AMDGCN          extends Target(21, Some("LLVM_AMDGCN"))
      case Object_LLVM_SPIRV32_Kernel  extends Target(22, Some("LLVM_SPIRV32_KERNEL"))
      case Object_LLVM_SPIRV64_Kernel  extends Target(23, Some("LLVM_SPIRV64_KERNEL"))
      case Object_LLVM_SPIRV_GLCompute extends Target(24, Some("LLVM_SPIRV_GLCOMPUTE"))
      case Source_C_C11                extends Target(30, Some("C_C11"))
      case Source_C_OpenCL1_1          extends Target(31, Some("C_OpenCL1_1"))
      case Source_C_Metal1_0           extends Target(32, Some("C_Metal1_0"))
      case Source_C_OpenCL2_0          extends Target(33, Some("C_OpenCL2_0"))
    }

    enum OptLevel(val value: Int, override val java: Option[String]) extends Variant {
      def namespace: String                       = "compiletime"
      def cppExport: Boolean                      = true
      override def javaMirror: Option[JavaMirror] = Some(JavaMirror("compiler", "Opt"))
      case O0    extends OptLevel(10, Some("O0"))
      case O1    extends OptLevel(11, Some("O1"))
      case O2    extends OptLevel(12, Some("O2"))
      case O3    extends OptLevel(13, Some("O3"))
      case Ofast extends OptLevel(14, Some("Ofast"))
    }

    enum Type(val value: Int, override val java: Option[String] = None, override val javaSize: Option[String] = None)
        extends Variant {
      def namespace: String                       = "runtime"
      def cppExport: Boolean                      = true
      override def javaMirror: Option[JavaMirror] = Some(JavaMirror("runtime", "Type"))
      case Void    extends Type(1, Some("VOID"), Some("0"))
      case Bool1   extends Type(2, Some("BOOL"), Some("Byte.BYTES"))
      case IntU8   extends Type(3)
      case IntU16  extends Type(4, Some("CHAR"), Some("Character.BYTES"))
      case IntU32  extends Type(5)
      case IntU64  extends Type(6)
      case IntS8   extends Type(7, Some("BYTE"), Some("Byte.BYTES"))
      case IntS16  extends Type(8, Some("SHORT"), Some("Short.BYTES"))
      case IntS32  extends Type(9, Some("INT"), Some("Integer.BYTES"))
      case IntS64  extends Type(10, Some("LONG"), Some("Long.BYTES"))
      case Float16 extends Type(11)
      case Float32 extends Type(12, Some("FLOAT"), Some("Float.BYTES"))
      case Float64 extends Type(13, Some("DOUBLE"), Some("Double.BYTES"))
      case Ptr     extends Type(14, Some("PTR"), Some("Long.BYTES"))
      case Scratch extends Type(15)
    }

    enum PlatformKind(val value: Int) extends Variant {
      def namespace: String  = "runtime"
      def cppExport: Boolean = true
      case HostThreaded extends PlatformKind(1)
      case Managed      extends PlatformKind(2)
    }

    enum ModuleFormat(val value: Int) extends Variant {
      def namespace: String  = "runtime"
      def cppExport: Boolean = true
      case Source          extends ModuleFormat(1)
      case Object          extends ModuleFormat(2)
      case DSO             extends ModuleFormat(3)
      case PTX             extends ModuleFormat(4)
      case HSACO           extends ModuleFormat(5)
      case SPIRV_Kernel    extends ModuleFormat(6)
      case SPIRV_GLCompute extends ModuleFormat(7)
    }

    // refusals are ordered by severity, so the worst outcome of several attempts is the largest value
    enum LoadOutcome(val value: Int, override val java: Option[String]) extends Variant {
      def namespace: String                       = "runtime"
      def cppExport: Boolean                      = true
      override def javaMirror: Option[JavaMirror] = Some(JavaMirror("runtime", "LoadOutcome"))
      case Loaded     extends LoadOutcome(0, Some("LOADED"))
      case Format     extends LoadOutcome(1, Some("FORMAT"))
      case Lacks      extends LoadOutcome(2, Some("LACKS"))
      case Unprepared extends LoadOutcome(3, Some("UNPREPARED"))
      case NoDevice   extends LoadOutcome(4, Some("NO_DEVICE"))
    }

    val All: List[Variant] =
      Backend.values.toList ++ Access.values.toList ++ Target.values.toList ++ OptLevel.values.toList ++
        Type.values.toList ++ PlatformKind.values.toList ++ ModuleFormat.values.toList ++ LoadOutcome.values.toList ++
        List(
          AssertCode.Error,
          AssertCode.Assert,
          AssertCode.RecursionLimit,
          AssertCode.Exception,
          AssertCode.Arithmetic,
          AssertCode.JvmException,
          AssertCode.Runtime,
          AssertCode.Allocation
        )
  }

  extension (s: Sym) {
    def repr: String = s.fqcn
  }

  extension (t: SourcePosition) {
    def repr: String = s"${t.file}:${t.line}${t.col.fold("")(c => s":$c")}"
  }

  extension (t: Type.Space) {
    def repr: String = t.canonicalName
  }

  extension (o: AtomicOp) {
    def repr: String = o match {
      case AtomicOp.Xchg => "Xchg"
      case AtomicOp.Add  => "Add"
      case AtomicOp.Sub  => "Sub"
      case AtomicOp.And  => "And"
      case AtomicOp.Or   => "Or"
      case AtomicOp.Xor  => "Xor"
      case AtomicOp.Min  => "Min"
      case AtomicOp.Max  => "Max"
    }
  }

  extension (s: MemScope) {
    def repr: String = s match {
      case MemScope.Subgroup  => "subgroup"
      case MemScope.Workgroup => "workgroup"
      case MemScope.Device    => "device"
      case MemScope.System    => "system"
    }
  }

  extension (o: MemOrder) {
    def repr: String = o match {
      case MemOrder.Relaxed => "relaxed"
      case MemOrder.Acquire => "acquire"
      case MemOrder.Release => "release"
      case MemOrder.AcqRel  => "acqrel"
      case MemOrder.SeqCst  => "seqcst"
    }
  }

  extension (d: Direction) {
    def repr: String = d match {
      case Direction.LocalToRemote  => "localToRemote"
      case Direction.RemoteToLocal  => "remoteToLocal"
      case Direction.RemoteToRemote => "remoteToRemote"
    }
  }

  extension (r: Region) {
    def repr: String = r match {
      case Region.Rooted(root) => s"@${root.symbol}"
      case Region.Opaque       => "@opaque"
    }
  }

  extension (k: Type.Kind) {
    def repr: String = k match {
      case Kind.None       => "None"
      case Kind.Ref        => "Ref"
      case Kind.Integral   => "Integral"
      case Kind.Fractional => "Fractional"
    }
  }

  extension (s: PathStep) {
    def repr: String = s match {
      case PathStep.Field(name)   => s".$name"
      case PathStep.Deref         => "->*"
      case PathStep.Index(idx)    => s"[$idx]"
      case PathStep.IndexDyn(idx) => s"[${idx.repr}]"
    }
  }

  extension (t: Type) {
    def repr: String = t.canonicalName
  }

  extension (n: Named) {
    def repr: String = s"${n.symbol}"
  }

  extension (t: Term) {
    def repr: String = t match {
      case Term.Float16Const(x) => s"f16($x)"
      case Term.Float32Const(x) => s"f32($x)"
      case Term.Float64Const(x) => s"f64($x)"

      case Term.IntU8Const(x)  => s"u8($x)"
      case Term.IntU16Const(x) => s"u16($x)"
      case Term.IntU32Const(x) => s"u32($x)"
      case Term.IntU64Const(x) => s"u64($x)"

      case Term.IntS8Const(x)  => s"i8($x)"
      case Term.IntS16Const(x) => s"i16($x)"
      case Term.IntS32Const(x) => s"i32($x)"
      case Term.IntS64Const(x) => s"i64($x)"

      case Term.Unit0Const                     => "unit0(())"
      case Term.Bool1Const(x)                  => s"bool1($x)"
      case Term.NullPtrConst(x, space, region) => s"nullptr[${x.repr}, ${space.repr}${region.repr}]"
      case Term.StringConst(value)             => s"str($value)"
      case Term.Poison(t)                      => s"__poison__ /* poison of type ${t.repr} */"
      case Term.Defer(t)                       => s"__defer__ /* deferred value of type ${t.repr} */"
      case Term.Select(root, steps, tpe) =>
        s"${root.symbol}: ${root.tpe.repr}${steps.map(_.repr).mkString("")}"
    }
  }

  extension (e: Expr) {
    def repr: String = e match {
      case Expr.Alias(ref) => ref.repr
      case Expr.SpecOp(op) =>
        op match {
          case Spec.Assert(code, msg)             => s"'assert(${code.repr}, ${msg.repr})"
          case Spec.GpuBarrierGlobal              => "'gpuBarrierGlobal"
          case Spec.GpuBarrierLocal               => "'gpuBarrierLocal"
          case Spec.GpuBarrierAll                 => "'gpuBarrierAll"
          case Spec.GpuFenceGlobal                => "'gpuFenceGlobal"
          case Spec.GpuFenceLocal                 => "'gpuFenceLocal"
          case Spec.GpuFenceAll                   => "'gpuFenceAll"
          case Spec.GpuGlobalIdx(dim)             => s"'gpuGlobalIdx(${dim.repr})"
          case Spec.GpuGlobalSize(dim)            => s"'gpuGlobalSize(${dim.repr})"
          case Spec.GpuGroupIdx(dim)              => s"'gpuGroupIdx(${dim.repr})"
          case Spec.GpuGroupSize(dim)             => s"'gpuGroupSize(${dim.repr})"
          case Spec.GpuLocalIdx(dim)              => s"'gpuLocalIdx(${dim.repr})"
          case Spec.GpuLocalSize(dim)             => s"'gpuLocalSize(${dim.repr})"
          case Spec.GpuLaneIdx                    => "'gpuLaneIdx"
          case Spec.GpuSubgroupSize               => "'gpuSubgroupSize"
          case Spec.GpuShuffleDown(v, d, w, m, _) => s"'gpuShuffleDown(${v.repr}, ${d.repr}, ${w.repr}, ${m.repr})"
          case Spec.GpuShuffleUp(v, d, w, m, _)   => s"'gpuShuffleUp(${v.repr}, ${d.repr}, ${w.repr}, ${m.repr})"
          case Spec.GpuShuffleIdx(v, s, w, m, _)  => s"'gpuShuffleIdx(${v.repr}, ${s.repr}, ${w.repr}, ${m.repr})"
          case Spec.GpuShuffleXor(v, l, w, m, _)  => s"'gpuShuffleXor(${v.repr}, ${l.repr}, ${w.repr}, ${m.repr})"
          case Spec.GpuSubgroupBarrier(m)         => s"'gpuSubgroupBarrier(${m.repr})"
          case Spec.GpuBallot(m, p)               => s"'gpuBallot(${m.repr}, ${p.repr})"
          case Spec.GpuVoteAny(m, p)              => s"'gpuVoteAny(${m.repr}, ${p.repr})"
          case Spec.GpuVoteAll(m, p)              => s"'gpuVoteAll(${m.repr}, ${p.repr})"
          case Spec.GpuAtomicRMW(rmwOp, p, v, s, o, _) =>
            s"'gpuAtomic${rmwOp.repr}(${p.repr}, ${v.repr}, ${s.repr}, ${o.repr})"
          case Spec.GpuAtomicCAS(p, e, d, s, o, _) =>
            s"'gpuAtomicCAS(${p.repr}, ${e.repr}, ${d.repr}, ${s.repr}, ${o.repr})"
          case Spec.GpuGroupReduce(reduceOp, v, _) => s"'gpuGroupReduce${reduceOp.repr}(${v.repr})"
          case Spec.GpuGroupInclusiveScan(inclusiveOp, v, _) =>
            s"'gpuGroupInclusiveScan${inclusiveOp.repr}(${v.repr})"
          case Spec.GpuGroupExclusiveScan(exclusiveOp, v, _) =>
            s"'gpuGroupExclusiveScan${exclusiveOp.repr}(${v.repr})"
          case Spec.RemoteLaunch(c, k, ts, gx, gy, gz, bx, by, bz, sh, as) =>
            s"'remoteLaunch(${c.repr}, ${k.repr}[${ts
                .map(_.repr)
                .mkString(", ")}], <${gx.repr}, ${gy.repr}, ${gz.repr}>, <${bx.repr}, ${by.repr}, ${bz.repr}>, ${sh.repr}, [${as.map(_.repr).mkString(", ")}])"
          case Spec.RemoteAlloc(c, b)     => s"'remoteAlloc(${c.repr}, ${b.repr})"
          case Spec.RemoteTempAlloc(c, b) => s"'remoteTempAlloc(${c.repr}, ${b.repr})"
          case Spec.RemoteFree(c, p)      => s"'remoteFree(${c.repr}, ${p.repr})"
          case Spec.RemoteMemcpy(c, d, s, b, k) =>
            s"'remoteMemcpy(${c.repr}, ${d.repr}, ${s.repr}, ${b.repr}, ${k.repr})"
          case Spec.RemoteSync(c)          => s"'remoteSync(${c.repr})"
          case Spec.RemoteExtent(c, p, b)  => s"'remoteExtent(${c.repr}, ${p.repr}, ${b.repr})"
          case Spec.GpuVolatileLoad(p, _)  => s"'gpuVolatileLoad(${p.repr})"
          case Spec.GpuVolatileStore(p, v) => s"'gpuVolatileStore(${p.repr}, ${v.repr})"
        }
      case Expr.MathOp(op) =>
        op match {
          case Math.Abs(x, _)       => s"'abs(${x.repr})"
          case Math.Sin(x, _)       => s"'sin(${x.repr})"
          case Math.Cos(x, _)       => s"'cos(${x.repr})"
          case Math.Tan(x, _)       => s"'tan(${x.repr})"
          case Math.Asin(x, _)      => s"'asin(${x.repr})"
          case Math.Acos(x, _)      => s"'acos(${x.repr})"
          case Math.Atan(x, _)      => s"'atan(${x.repr})"
          case Math.Sinh(x, _)      => s"'sinh(${x.repr})"
          case Math.Cosh(x, _)      => s"'cosh(${x.repr})"
          case Math.Tanh(x, _)      => s"'tanh(${x.repr})"
          case Math.Signum(x, _)    => s"'signum(${x.repr})"
          case Math.Round(x, _)     => s"'round(${x.repr})"
          case Math.Ceil(x, _)      => s"'ceil(${x.repr})"
          case Math.Floor(x, _)     => s"'floor(${x.repr})"
          case Math.Rint(x, _)      => s"'rint(${x.repr})"
          case Math.Sqrt(x, _)      => s"'sqrt(${x.repr})"
          case Math.Cbrt(x, _)      => s"'cbrt(${x.repr})"
          case Math.Exp(x, _)       => s"'exp(${x.repr})"
          case Math.Expm1(x, _)     => s"'expm1(${x.repr})"
          case Math.Log(x, _)       => s"'log(${x.repr})"
          case Math.Log1p(x, _)     => s"'log1p(${x.repr})"
          case Math.Log10(x, _)     => s"'log10(${x.repr})"
          case Math.Pow(x, y, _)    => s"'pow(${x.repr}, ${y.repr})"
          case Math.Atan2(x, y, _)  => s"'atan2(${x.repr}, ${y.repr})"
          case Math.Hypot(x, y, _)  => s"'hypot(${x.repr}, ${y.repr})"
          case Math.Fma(x, y, z, _) => s"'fma(${x.repr}, ${y.repr}, ${z.repr})"
        }
      case Expr.IntrOp(op) =>
        op match {
          case Intr.BNot(x, _)  => s"('~${x.repr})"
          case Intr.LogicNot(x) => s"('!${x.repr})"
          case Intr.Pos(x, _)   => s"('+${x.repr})"
          case Intr.Neg(x, _)   => s"('-${x.repr})"

          case Intr.Add(x, y, _)   => s"(${x.repr} '+ ${y.repr})"
          case Intr.Sub(x, y, _)   => s"(${x.repr} '- ${y.repr})"
          case Intr.Mul(x, y, _)   => s"(${x.repr} '* ${y.repr})"
          case Intr.Div(x, y, _)   => s"(${x.repr} '/ ${y.repr})"
          case Intr.Rem(x, y, _)   => s"(${x.repr} '% ${y.repr})"
          case Intr.Min(x, y, _)   => s"'min(${x.repr}, ${y.repr})"
          case Intr.Max(x, y, _)   => s"'max(${x.repr}, ${y.repr})"
          case Intr.BAnd(x, y, _)  => s"(${x.repr} '& ${y.repr})"
          case Intr.BOr(x, y, _)   => s"(${x.repr} '| ${y.repr})"
          case Intr.BXor(x, y, _)  => s"(${x.repr} '^ ${y.repr})"
          case Intr.BSL(x, y, _)   => s"(${x.repr} '<< ${y.repr})"
          case Intr.BSR(x, y, _)   => s"(${x.repr} '>> ${y.repr})"
          case Intr.BZSR(x, y, _)  => s"(${x.repr} '>>> ${y.repr})"
          case Intr.PopCount(x, _) => s"'popcount(${x.repr})"

          case Intr.LogicAnd(x, y) => s"(${x.repr} '&& ${y.repr})"
          case Intr.LogicOr(x, y)  => s"(${x.repr} '|| ${y.repr})"
          case Intr.LogicEq(x, y)  => s"(${x.repr} '== ${y.repr})"
          case Intr.LogicNeq(x, y) => s"(${x.repr} '!= ${y.repr})"
          case Intr.LogicLte(x, y) => s"(${x.repr} '<= ${y.repr})"
          case Intr.LogicGte(x, y) => s"(${x.repr} '>= ${y.repr})"
          case Intr.LogicLt(x, y)  => s"(${x.repr} '< ${y.repr})"
          case Intr.LogicGt(x, y)  => s"(${x.repr} '> ${y.repr})"
        }

      case Expr.Cast(from, as)        => s"(${from.repr}).to[${as.repr}]"
      case Expr.BitCast(from, as)     => s"(${from.repr}).bits[${as.repr}]"
      case Expr.Index(lhs, idx, comp) => s"(${lhs.repr}).index[${comp.repr}](${idx.repr})"
      case Expr.RefTo(lhs, idx, comp, space, region) =>
        s"(${lhs.repr}).refTo[${comp.repr}, ${space.repr}${region.repr}](${idx.fold("")(_.repr)})"
      case Expr.Alloc(comp, size, space, region) => s"alloc[${comp.repr}, ${space.repr}${region.repr}](${size.repr})"
      case Expr.Invoke(callee, tpeArgs, receiver, args, rtn) =>
        s"${receiver.fold("")(r => s"${r.repr}.")}${callee.repr}<${tpeArgs.map(_.repr).mkString(",")}>(${args
            .map(_.repr)
            .mkString(", ")}): ${rtn.repr}"
      case Expr.ForeignCall(name, args, rtn) => s"$name(${args.map(_.repr).mkString(", ")}): ${rtn.repr}"
      case Expr.OffsetOf(tpe, field)         => s"offsetof(${tpe.repr}, $field)"
      case Expr.SizeOf(tpe)                  => s"sizeof(${tpe.repr})"
    }
  }

  extension (stmt: Stmt) {
    def repr: String = stmt match {
      case Stmt.Var(name, rhs, isMutable) =>
        s"${if (isMutable) "var" else "val"} ${name.symbol}: ${name.tpe.repr} = ${rhs.fold("_")(_.repr)}"
      case Stmt.Mut(name, expr)         => s"${name.repr} = ${expr.repr}"
      case Stmt.Update(lhs, idx, value) => s"(${lhs.repr}).update(${idx.repr}) = ${value.repr}"
      case Stmt.While(cond, body) =>
        s"while(${cond.repr})${"{"}\n${body.map(_.repr).mkString("\n").indent(2)}\n${"}"}"
      case Stmt.ForRange(ind, lb, ub, step, body) =>
        s"for(${ind.symbol}: ${ind.tpe.repr} = ${lb.repr}; < ${ub.repr}; += ${step.repr})${"{"}\n${body.map(_.repr).mkString("\n").indent(2)}\n${"}"}"
      case Stmt.Break        => "break;"
      case Stmt.Cont         => "continue;"
      case Stmt.Return(expr) => s"return ${expr.repr}"
      case Stmt.Cond(cond, trueBr, falseBr) =>
        s"if(${cond.repr}) ${"{"}\n${trueBr.map(_.repr).mkString("\n").indent(2)}\n${"}"}${
            if (falseBr.isEmpty) ""
            else
              s" else ${"{"}\n${falseBr
                  .map(_.repr)
                  .mkString("\n")
                  .indent(2)}\n${"}"}"
          }"
      case Stmt.Annotated(inner, pos, comment) =>
        s"${inner.repr}${pos.fold("")(p => s" /* ${p.repr} */")}${comment.fold("")(c => s" /* $c */")}"
      case Stmt.Raise(value, exceptionKind, _) => s"raise ${value.repr} /* ${exceptionKind.sourceName} */"
      case Stmt.Rethrow                        => "rethrow"
      case Stmt.Try(body, handlers, fin) =>
        s"try ${"{"}\n${body.map(_.repr).mkString("\n").indent(2)}\n${"}"}${handlers.map(_.repr).mkString("")}${
            if (fin.isEmpty) ""
            else s" finally ${"{"}\n${fin.map(_.repr).mkString("\n").indent(2)}\n${"}"}"
          }"
    }
  }

  extension (h: Handler) {
    def repr: String =
      s" catch (${h.binder.fold("")(b => s"${b.symbol}: ")}${h.caught.fold("_")(_.tpe.repr)}${h.caught
          .fold("")(x => s" /* ${x.sourceName} */")}) ${"{"}\n${h.body
          .map(_.repr)
          .mkString("\n")
          .indent(2)}\n${"}"}"
  }

  extension (a: Arg) {
    def repr: String =
      s"${a.named.symbol}: ${a.named.tpe.repr}${a.boundary
          .fold("")(b => s" /* ${b.access.repr} ${b.extent.repr} */")}${a.pos.fold("")(s => s" /* ${s.repr} */")}"
  }

  extension (a: Arg.Access) {
    def repr: String = a match {
      case Arg.Access.Read      => "read"
      case Arg.Access.Write     => "write"
      case Arg.Access.ReadWrite => "read-write"
    }
  }

  extension (s: Arg.SizeExpr) {
    def repr: String = s match {
      case Arg.SizeExpr.Param(index)  => s"arg[$index]"
      case Arg.SizeExpr.Const(value)  => value.toString
      case Arg.SizeExpr.Add(lhs, rhs) => s"(${lhs.repr} + ${rhs.repr})"
      case Arg.SizeExpr.Mul(lhs, rhs) => s"(${lhs.repr} * ${rhs.repr})"
      case Arg.SizeExpr.Min(lhs, rhs) => s"min(${lhs.repr}, ${rhs.repr})"
      case Arg.SizeExpr.Result(bound) => s"min(result, ${bound.repr})"
    }
  }

  extension (e: Arg.Extent) {
    def repr: String = e match {
      case Arg.Extent.Elements(size) => s"elements(${size.repr})"
      case Arg.Extent.Bytes(size)    => s"bytes(${size.repr})"
    }
  }

  extension (v: Function.Visibility) {
    def repr: String = v match {
      case Function.Visibility.Internal => "Internal"
      case Function.Visibility.Exported => "Exported"
    }
  }

  extension (m: Function.FpMode) {
    def repr: String = m match {
      case Function.FpMode.Relaxed => "FPRelaxed"
      case Function.FpMode.Strict  => "FPStrict"
    }
  }

  extension (a: Function.Affinity) {
    def repr: String = a match {
      case Function.Affinity.Offload => "Offload"
      case Function.Affinity.Host    => "Host"
    }
  }

  extension (c: CallConvention) {
    def repr: String = c match {
      case CallConvention.RegularCall  => "RegularCall"
      case CallConvention.OffloadEntry => "OffloadEntry"
    }
  }

  extension (f: Signature) {
    def repr: String =
      s"def ${f.receiver.fold("")(r => s"${r.repr}.")}${f.name.repr}<${f.tpeVars
          .map(_.repr)
          .mkString(",")}>(${f.args.map(_.repr).mkString(", ")}): ${f.rtn.repr} /* mod=${f.moduleCaptures
          .map(_.repr)
          .mkString(",")} term=${f.termCaptures.map(_.repr).mkString(",")} */"
  }

  extension (f: Function) {
    def repr: String =
      s"${f.decl.repr} /* vis=${f.visibility.repr} fp=${f.fpMode.repr} convention=${f.convention.repr} implements=${f.implements
          .fold("")(_.repr)} requires=${f.requiredCapabilities.mkString(",")} */ ${"{"}\n${f.body
          .map(_.repr)
          .mkString("\n")
          .indent(2)}\n${"}"}"
  }

  extension (f: FunctionDecl) {
    def repr: String =
      s"def ${f.receiver.fold("")(r => s"${r.repr}.")}${f.name.repr}<${f.tpeVars.map(_.repr).mkString(",")}>(${f.args
          .map(_.repr)
          .mkString(", ")}): ${f.rtn.repr} /* affinity=${f.affinity.repr} mod=${f.moduleCaptures
          .map(_.repr)
          .mkString(",")} term=${f.termCaptures.map(_.repr).mkString(",")} */"
  }

  extension (m: MetaEntry) {
    def repr: String = s"${m.key}=${m.value}"
  }

  extension (l: Interface) {
    def repr: String =
      s"interface ${l.name.repr} ${"{"}\n${l.declarations.map(_.repr).mkString("\n").indent(2)}\n${l.metadata
          .map(_.repr)
          .mkString("\n")
          .indent(2)}\n${"}"}"
  }

  extension (s: StructDef) {
    def repr: String =
      s"class ${s.name.repr}<${s.tpeVars.map(_.repr).mkString(",")}>(${s.members
          .map(m => s"${m.symbol}: ${m.tpe.repr}")
          .mkString(", ")}) <: ${s.parents.map(_.repr).mkString(", ")}"
  }

  extension (s: Program) {
    def repr: String =
      s"${s.defs.map(_.repr).mkString("\n")}\n${s.entry.fold("")(_.repr)}\n${s.functions.map(_.repr).mkString("\n")}"
  }

  extension (l: StructLayout) {
    def repr: String =
      s"StructLayout[${l.name}, sizeInBytes=${l.sizeInBytes}, align=${l.alignment}]${"{"}\n${l.members
          .map(m => s"${m.name.symbol}: ${m.name.tpe.repr} (+${m.offsetInBytes},${m.sizeInBytes})")
          .mkString("\n")
          .indent(2)}\n${"}"}"
  }
}
