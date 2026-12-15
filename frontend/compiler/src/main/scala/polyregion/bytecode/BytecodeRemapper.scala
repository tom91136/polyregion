package polyregion.bytecode

import Lowering.{Of, lowerEach, record}
import cats.Monoid
import cats.data.{Chain, WriterT}
import cats.syntax.all.*
import net.bytebuddy.jar.asm.Opcodes
import org.jetbrains.java.decompiler.code.CodeConstants
import org.jetbrains.java.decompiler.modules.decompiler.StatEdge
import org.jetbrains.java.decompiler.modules.decompiler.exps.FunctionExprent.FunctionType
import org.jetbrains.java.decompiler.modules.decompiler.exps.*
import org.jetbrains.java.decompiler.modules.decompiler.stats.*
import org.jetbrains.java.decompiler.struct.consts.{LinkConstant, PrimitiveConstant}
import org.jetbrains.java.decompiler.struct.gen.{CodeType, MethodDescriptor, VarType}
import polyregion.ast.{PolyAST as p, *}
import polyregion.intrinsic.{IntrinsicTable, Scalar}

import scala.collection.immutable.{ListSet, VectorMap}
import scala.collection.mutable
import scala.jdk.CollectionConverters.*

@SuppressWarnings(Array("scalafix:PackageNaming.redundant-prefix"))
object BytecodeRemapper {

  private val Global = p.Type.Space.Global

  private val RefInvokeStatic = 6

  def symbolOf(owner: String, name: String): p.Sym = p.Sym(s"$owner.$name")

  // a box is its primitive on the device: a lambda's result is boxed by javac and only that, never null
  private val Boxes: Map[String, (String, p.Type)] = ScalarTypes.JvmPrims
    .map(prim => prim.boxed.replace('.', '/') -> (prim.name, prim.tpe))
    .toMap

  private def reflectedOf(t: VarType): Option[p.Type] =
    Option
      .when(t.arrayDim == 0 && t.`type` == CodeType.OBJECT)(ReflectedArrays.elementOf(t.value.replace('/', '.')))
      .flatten

  private def boxedOf(t: VarType): Option[p.Type] =
    Option.when(t.arrayDim == 0 && t.`type` == CodeType.OBJECT)(Boxes.get(t.value).map(_._2)).flatten

  private def boxing(callee: MethodRef): Option[p.Type] =
    Boxes.get(callee.owner.replace('.', '/')).collect {
      case (_, tpe) if callee.name == "valueOf" && callee.desc.startsWith("(") && !callee.desc.startsWith("(Ljava") =>
        tpe
    }

  // the JVM computes on int, long, float and double only, narrower integrals are truncated back by i2b/i2c/i2s
  private def widen(t: p.Type): p.Type = t match {
    case p.Type.Bool1 | p.Type.IntS8 | p.Type.IntS16 | p.Type.IntU16 => p.Type.IntS32
    case other                                                       => other
  }

  private def promote(a: p.Type, b: p.Type): Result[p.Type] = (widen(a), widen(b)) match {
    case (x, y) if x == y                          => x.success
    case (p.Type.Float64, _) | (_, p.Type.Float64) => p.Type.Float64.success
    case (p.Type.Float32, _) | (_, p.Type.Float32) => p.Type.Float32.success
    case (p.Type.IntS64, _) | (_, p.Type.IntS64)   => p.Type.IntS64.success
    case (x, y) => s"No common type for ${x.repr} and ${y.repr} at a binary operator".fail
  }

  private def sanitise(s: String): String = s.map(c => if (c.isLetterOrDigit) c else '_')

  @SuppressWarnings(Array("bonsai:identical-cases"))
  private enum Wrap { case Loop(node: Int); case Blk(node: Int) }

  private def blkId(n: Int): Int  = 2 * n + 1
  private def contId(n: Int): Int = 2 * n + 2

  private def stats(s: Statement): List[Statement] = s.getStats.asScala.toList

  private def descend(s: Statement): List[Statement] = s :: stats(s).flatMap(descend(_))

  private def isJump(e: StatEdge): Boolean =
    e.explicit && e.getType != StatEdge.TYPE_REGULAR && (e.getDestination match {
      case _: DummyExitStatement => false
      case _                     => true
    })

  private def exitEdge(s: Statement): Option[StatEdge] =
    s.getSuccessorEdges(Statement.STATEDGE_DIRECT_ALL).asScala.toList match {
      case e :: Nil => Some(e)
      case _        => None
    }

  // PolyAST's Break only leaves the innermost loop, so a non-loop statement that jumps close on becomes a run-once block
  private def needsBlock(s: Statement): Boolean = s match {
    case _: DoStatement => false
    case _              => s.getLabelEdges.asScala.exists(isJump(_))
  }

  // for and do..while run their condition and increment after the body, so continues route through the jump register
  private def hasTail(d: DoStatement): Boolean =
    d.getLooptype == DoStatement.Type.FOR || d.getLooptype == DoStatement.Type.DO_WHILE

  private def fits(e: StatEdge, ctx: List[Wrap]): Boolean = Option(e.closure).exists { c =>
    if (e.getType == StatEdge.TYPE_CONTINUE) ctx.headOption.contains(Wrap.Loop(c.id))
    else ctx.headOption.exists(w => w == Wrap.Blk(c.id) || w == Wrap.Loop(c.id))
  }

  // a jump past the innermost wrapper cannot use an unlabelled Break, so the function routes jumps through `#jmp`
  private def needsRegister(root: Statement): Boolean = {
    def edges(s: Statement): List[StatEdge] = {
      val ifEdges = s match {
        case f: IfStatement => List(Option(f.getIfEdge), Option(f.getElseEdge)).flatten
        case _              => Nil
      }
      (exitEdge(s).toList ::: ifEdges).filter(isJump(_))
    }
    def go(s: Statement, ctx: List[Wrap]): Boolean = {
      val ctxInner = s match {
        case d: DoStatement     => Wrap.Loop(d.id) :: ctx
        case _ if needsBlock(s) => Wrap.Blk(s.id) :: ctx
        case _                  => ctx
      }
      val tailContinue = s match {
        case d: DoStatement if hasTail(d) =>
          descend(d).exists(x => edges(x).exists(e => e.getType == StatEdge.TYPE_CONTINUE && e.closure == d))
        case _ => false
      }
      tailContinue ||
      stats(s).exists(go(_, ctxInner)) ||
      (s match {
        case f: IfStatement =>
          List(Option(f.getIfEdge), Option(f.getElseEdge)).flatten.filter(isJump(_)).exists(!fits(_, ctxInner))
        case _ => false
      }) ||
      exitEdge(s).filter(isJump(_)).exists(!fits(_, ctx))
    }
    go(root, Nil)
  }

  private case class Closure(impl: MethodRef, captured: List[p.Term], sam: String, samDesc: String)

  private class Classes(own: String, ownBytes: Array[Byte], others: ClassLayouts.ClassBytes) {
    private val seen = mutable.LinkedHashMap.empty[String, p.StructDef]

    private val bytesOf: ClassLayouts.ClassBytes = name => if (name == own) Some(ownBytes) else others(name)

    def structs: List[p.StructDef] = seen.values.toList

    def struct(internal: String): Result[p.StructDef] =
      seen
        .get(internal)
        .fold(ClassLayouts.structOf(internal, bytesOf).map { d =>
          seen(internal) = d; d
        })(_.success)

    def reference(internal: String): Result[p.Type] =
      if (ClassLayouts.isPlatform(internal))
        (s"Cannot lower the JVM type `${internal.replace('/', '.')}`; only primitives, their arrays and classes " +
          "outside the JDK travel to a device").fail
      else struct(internal).map(d => p.Type.Ptr(p.Type.Struct(d.name, Nil), p.Type.Space.Private))

    def typeOf(t: VarType): Result[p.Type] = reflectedOf(t) match {
      case Some(element)                                          => p.Type.Ptr(element, Global).success
      case None if t.arrayDim == 0 && t.`type` == CodeType.OBJECT => reference(t.value)
      case None                                                   => ClassLayouts.typeOf(t)
    }

    // an object lives in the frame of the method that built it, so it cannot leave through a return
    def returned(t: VarType, what: String): Result[p.Type] = boxedOf(t).fold(typeOf(t).flatMap {
      case p.Type.Ptr(p.Type.Struct(name, _), _) =>
        s"Cannot lower `$what`: an object of `${name.repr}` cannot be returned, its storage ends with the call".fail
      case other => other.success
    })(_.success)

    def superOf(internal: String): Result[Option[String]] = ClassLayouts.superOf(internal, bytesOf)

    def accessOf(method: MethodRef): Result[(Int, Option[Int])] = ClassLayouts.accessOf(method, bytesOf)

    def refuseStub(callee: MethodRef): Result[Unit] =
      if (ClassLayouts.isPlatform(callee.owner.replace('.', '/'))) ().success
      else
        ClassLayouts
          .stubOf(callee, bytesOf)
          .toOption
          .flatten
          .orElse(ClassLayouts.linearisedOf(callee, bytesOf).toOption.flatten)
          .traverse_ { identity =>
            ClassLayouts
              .structName(callee.owner, bytesOf)
              .flatMap(owner => StubAnnotations.refusal(s"$owner.${callee.name}", identity).fail)
          }

    def commonAncestor(a: String, b: String): Result[Option[String]] = ClassLayouts.commonAncestor(a, b, bytesOf)

    def stateOf(internal: String): Result[Option[String]] = ClassLayouts.carriedState(internal, bytesOf)
  }

  private object Output {
    given Monoid[Output] with {
      def empty: Output = Output()
      def combine(x: Output, y: Output): Output = Output(
        stmts = x.stmts ++ y.stmts,
        declared = y.declared.foldLeft(x.declared) { case (acc, (k, v)) =>
          if (acc.contains(k)) acc else acc.updated(k, v)
        },
        calls = x.calls ++ y.calls,
        virtualCalls = x.virtualCalls ++ y.virtualCalls,
        allocated = x.allocated ++ y.allocated,
        intrinsics = x.intrinsics ++ y.intrinsics
      )
    }
  }

  private case class Output(
      stmts: Chain[p.Stmt] = Chain.empty,
      declared: VectorMap[String, p.Named] = VectorMap.empty,
      calls: ListSet[MethodRef] = ListSet.empty,
      virtualCalls: ListSet[MethodRef] = ListSet.empty,
      allocated: ListSet[String] = ListSet.empty,
      intrinsics: Chain[p.Function] = Chain.empty
  )

  private type Lowering[A] = Of[Output, A]

  private class Lowerer(rtn: p.Type, register: Boolean, classes: Classes, receiver: Option[String]) {

    private val ids      = Iterator.from(0)
    private val closures = mutable.Map.empty[(Int, Int), Closure]

    private val jmp: p.Term.Select = p.Term.Select(p.Named("#jmp", p.Type.IntS32), Nil, p.Type.IntS32)

    private def fresh(t: p.Type): p.Named = p.Named(s"#v${ids.next()}", t)

    private def emit(s: p.Stmt): Lowering[Unit] = record(Output(stmts = Chain.one(s)))

    private def lift[A](r: Result[A]): Lowering[A] = Lowering.lift(r)

    private def nested[A](l: Lowering[A]): Lowering[(List[p.Stmt], A)] =
      WriterT(l.run.map { case (o, a) => (o.copy(stmts = Chain.empty), (o.stmts.toList, a)) })

    private def declare(symbol: String, t: p.Type): Lowering[p.Named] = {
      val n = p.Named(symbol, t)
      record(Output(declared = VectorMap(symbol -> n))).as(n)
    }

    private def slot(index: Int, version: Int, t: p.Type): Lowering[p.Term.Select] =
      declare(s"l${index}_${version}_${sanitise(t.repr)}", t).map(n => p.Term.Select(n, Nil, t))

    def copies(entries: List[(Int, Int, p.Type)], args: List[p.Arg]): Lowering[Unit] =
      lowerEach(entries.zip(args)) { case ((at, version, tpe), arg) =>
        for {
          target <- slot(at, version, tpe)
          src = p.Term.Select(arg.named, Nil, arg.named.tpe)
          _ <- emit(
            p.Stmt.Mut(target, if (target.tpe == src.tpe) p.Expr.Alias(src) else p.Expr.Cast(src, target.tpe))
          )
        } yield ()
      }

    private def bind(e: p.Expr): Lowering[p.Term] = e match {
      case p.Expr.Alias(t) => t.pure[Lowering]
      case other =>
        val n = fresh(other.tpe)
        emit(p.Stmt.Var(n, Some(other))).as(p.Term.Select(n, Nil, n.tpe): p.Term)
    }

    private def coerce(t: p.Term, target: p.Type): Lowering[p.Term] =
      if (t.tpe == target) t.pure[Lowering] else bind(p.Expr.Cast(t, target))

    // bind folds an alias away, which is wrong for a value read out of a slot about to be written
    private def snapshot(t: p.Term): Lowering[p.Term] = t match {
      case p.Term.Select(_, _, _) =>
        val n = fresh(t.tpe)
        emit(p.Stmt.Var(n, Some(p.Expr.Alias(t)))).as(p.Term.Select(n, Nil, n.tpe): p.Term)
      case other => other.pure[Lowering]
    }

    private def varOf(v: VarExprent): Lowering[p.Term.Select] =
      if (closures.contains((v.getIndex, v.getVersion)))
        lift(
          ("A functional value has no device representation, so it only lowers where it is called directly " +
            "in the method that creates it; it cannot be stored, passed, or returned").fail
        )
      else
        lift(receiver.filter(_ => v.getIndex == 0).fold(classes.typeOf(v.getVarType))(_.fail)).flatMap { t =>
          slot(v.getIndex, v.getVersion, t)
        }

    private def constOf(c: ConstExprent): Result[p.Term] = {
      def num: Result[Scalar] = Option(c.getValue: Any) match {
        case Some(b: Boolean) => Scalar.I(if (b) 1 else 0).success
        case Some(_: String)  => "Unsupported `String` constant; PolyRegion has no device-side String".fail
        case None             => "Unsupported `null` constant; PolyRegion has no device heap".fail
        case Some(other) =>
          Scalar.of(other) match {
            case Some(n) => n.success
            case None    => s"Unsupported constant `${other.getClass.getName}`".fail
          }
      }
      ClassLayouts.typeOf(c.getConstType).flatMap { t =>
        num.flatMap(v =>
          Scalar.constant(t) match {
            case Some(lower) => lower(v).success
            case None        => s"Unsupported constant of type `${t.repr}`".fail
          }
        )
      }
    }

    private def coerced(desc: String, args: List[p.Term]): Lowering[List[p.Term]] =
      for {
        params <- lift(MethodDescriptor.parseDescriptor(desc).params.toList.traverse(classes.typeOf(_)))
        out    <- args.zip(params).traverse((a, t) => coerce(a, t))
      } yield out

    private def arguments(desc: String, exprs: List[Exprent]): Lowering[List[p.Term]] =
      exprs.traverse(expr(_)).flatMap(coerced(desc, _))

    // a constructor is the one instance method called without a receiver lookup: the callee is known
    private def construct(internal: String, desc: String, self: p.Term, exprs: List[Exprent]): Lowering[Unit] = {
      val target = internal.replace('/', '.')
      for {
        args <- arguments(desc, exprs)
        _    <- record(Output(calls = ListSet(MethodRef(target, "<init>", desc))))
        call = p.Expr.Invoke(p.Type.FnRef(symbolOf(target, "<init>")), Nil, Some(self), args, p.Type.Unit0)
        _ <- emit(p.Stmt.Var(fresh(p.Type.Unit0), Some(call)))
      } yield ()
    }

    // a superclass the allocation admitted has no state of its own, so its constructor runs on the subclass's storage
    private def delegate(i: InvocationExprent): Lowering[p.Term] =
      if (i.getClassname == "java/lang/Object") p.Term.Unit0Const.pure[Lowering]
      else
        for {
          _ <-
            lift(
              if (ReflectedArrays.elementOf(i.getClassname.replace('/', '.')).isDefined)
                (s"a HostArray allocated by `${i.getClassname.replace('/', '.')}` is not supported at run time; " +
                  "capture it instead").fail
              else ().success
            )
          ref   <- lift(classes.reference(i.getClassname))
          self  <- expr(i.getInstance)
          typed <- coerce(self, ref)
          _     <- construct(i.getClassname, i.getStringDescriptor, typed, i.getLstParameters.asScala.toList)
        } yield p.Term.Unit0Const

    private def callStatic(callee: MethodRef, args: List[p.Term]): Lowering[p.Term] =
      boxing(callee).zip(args.headOption) match {
        case Some((tpe, value)) => coerce(value, tpe)
        case None =>
          for {
            _ <- lift(
              reflectedOf(MethodDescriptor.parseDescriptor(callee.desc).ret).fold(().success)(_ =>
                s"a HostArray made by `${callee.repr}` is not supported at run time; capture it instead".fail
              )
            )
            call <- callResolved(callee, args)
          } yield call
      }

    private def callResolved(callee: MethodRef, args: List[p.Term]): Lowering[p.Term] = {
      val md = MethodDescriptor.parseDescriptor(callee.desc)
      for {
        _       <- lift(classes.refuseStub(callee))
        rtn     <- lift(classes.returned(md.ret, callee.repr))
        params  <- lift(md.params.toList.traverse(classes.typeOf(_)))
        lowered <- args.zip(params).traverse((a, t) => coerce(a, t))
        call <- IntrinsicTable.resolve(callee.key, lowered) match {
          case Some(IntrinsicTable.Resolved.Inline(expr)) => expr.pure[Lowering]
          case Some(IntrinsicTable.Resolved.Call(fn, invoke)) =>
            record(Output(intrinsics = Chain.one(fn))).as(invoke)
          case None =>
            record(Output(calls = ListSet(callee)))
              .as(p.Expr.Invoke(p.Type.FnRef(symbolOf(callee.owner, callee.name)), Nil, None, lowered, rtn))
        }
        out <- bind(call)
      } yield out
    }

    private def isLambda(i: InvocationExprent): Boolean =
      i.getInvocationType == InvocationExprent.InvocationType.DYNAMIC &&
        Option(i.getBootstrapMethod).exists(_.classname == "java/lang/invoke/LambdaMetafactory")

    // a functional value only exists as the lambda a local was bound to, and is resolved where it is called
    private def closureOf(e: Exprent): Option[Lowering[Closure]] = e match {
      case i: InvocationExprent if isLambda(i) => Some(closure(i))
      case v: VarExprent                       => closures.get((v.getIndex, v.getVersion)).map(_.pure[Lowering])
      case _                                   => None
    }

    private def closure(i: InvocationExprent): Lowering[Closure] =
      i.getBootstrapArguments.asScala.toList match {
        case (sam: PrimitiveConstant) :: (impl: LinkConstant) :: _ if impl.index1 == RefInvokeStatic =>
          i.getLstParameters.asScala.toList
            .traverse(e => expr(e).flatMap(snapshot(_)))
            .map { captured =>
              Closure(
                MethodRef(impl.classname.replace('/', '.'), impl.elementname, impl.descriptor),
                captured,
                i.getName,
                sam.getString
              )
            }
        case _ =>
          lift(
            (s"Unsupported lambda `${i.getName}`: only a lambda over a static method lowers, " +
              "which excludes references to instance methods and lambdas that use `this`").fail
          )
      }

    private def callClosure(c: Closure, i: InvocationExprent): Lowering[p.Term] =
      if (i.getName != c.sam || i.getStringDescriptor != c.samDesc)
        lift(
          (s"Unsupported call `${i.getName}${i.getStringDescriptor}` on a functional value; " +
            s"only `${c.sam}${c.samDesc}` is resolved").fail
        )
      else
        i.getLstParameters.asScala.toList
          .traverse(expr(_))
          .flatMap(args => callStatic(c.impl, c.captured ::: args))

    private def dynamic(i: InvocationExprent): Result[p.Term] = {
      val bootstrap = Option(i.getBootstrapMethod)
      bootstrap.map(b => s"${b.classname}.${b.elementname}") match {
        case Some(
              "java/lang/invoke/StringConcatFactory.makeConcatWithConstants" |
              "java/lang/invoke/StringConcatFactory.makeConcat"
            ) =>
          "Unsupported string concatenation; PolyRegion has no device-side String".fail
        case Some(name) if isLambda(i) =>
          ("A functional value has no device representation, so it only lowers where it is called directly " +
            s"in the method that creates it; it cannot be stored, passed, or returned (`$name`)").fail
        case other =>
          s"Unsupported dynamic call site `${i.getName}` bootstrapped by `${other.fold("")(_.replace('/', '.'))}`".fail
      }
    }

    // a call through a receiver is direct where nothing can override it: a final class or method, or a private one
    // any other is left for the shared devirtualiser, to be given the classes the region can see
    private def reflectedAccess(i: InvocationExprent, recv: p.Term): Option[Lowering[p.Term]] =
      recv.tpe match {
        case p.Type.Ptr(element, _) if ReflectedArrays.ElementTypes(element) =>
          val owner = i.getClassname.replace('/', '.')
          val reflected =
            ReflectedArrays.elementOf(owner).isDefined || owner == "polyregion.jvm.runtime.HostArray"
          if (!reflected) None
          else {
            val args = i.getLstParameters.asScala.toList
            val base = p.Type.Ptr(element, Global)
            (i.getName, args.size) match {
              case (getter, 1) if ReflectedArrays.Getters(getter) =>
                Some(
                  for {
                    index <- expr(args.head)
                    self  <- coerce(recv, base)
                    out   <- bind(p.Expr.Index(self, index, element))
                  } yield out
                )
              case ("set", 2) =>
                recv match {
                  case self: p.Term.Select if self.tpe == base =>
                    Some(
                      for {
                        index  <- expr(args.head)
                        value  <- expr(args(1))
                        stored <- coerce(value, element)
                        _      <- emit(p.Stmt.Update(self, index, stored))
                      } yield p.Term.Unit0Const
                    )
                  case _ => None
                }
              case _ =>
                Some(
                  lift(
                    (s"method `$owner.${i.getName}` on a captured HostArray is not supported at run time; " +
                      "only its get methods and set are lowered").fail
                  )
                )
            }
          }
        case _ => None
      }

    private def callInstance(i: InvocationExprent, recv: p.Term): Lowering[p.Term] =
      Boxes.get(i.getClassname).filter((primitive, _) => i.getName == s"${primitive}Value") match {
        case Some((_, tpe)) => coerce(recv, tpe)
        case None           => reflectedAccess(i, recv).getOrElse(callMember(i, recv))
      }

    private def callMember(i: InvocationExprent, recv: p.Term): Lowering[p.Term] = {
      val target = i.getClassname.replace('/', '.')
      val callee = MethodRef(target, i.getName, i.getStringDescriptor, instance = true)
      def closed(cls: Int, method: Option[Int]): Boolean = method.exists { m =>
        (m & Opcodes.ACC_ABSTRACT) == 0 &&
        ((cls & Opcodes.ACC_FINAL) != 0 || (m & (Opcodes.ACC_FINAL | Opcodes.ACC_PRIVATE)) != 0)
      }
      for {
        ref    <- lift(classes.reference(i.getClassname))
        access <- lift(classes.accessOf(callee))
        direct = closed(access._1, access._2)
        _ <-
          lift(
            if (direct || i.getInvocationType != InvocationExprent.InvocationType.SPECIAL) ().success
            else
              (s"Unsupported call `${callee.repr}`; a `super` call binds to one implementation, " +
                "which only a final class or method guarantees").fail
          )
        self <- recv match {
          case s: p.Term.Select if s.tpe == ref => s.pure[Lowering]
          case other =>
            lift(s"Unsupported call `${callee.repr}`; the receiver is `${other.tpe.repr}`, not `${ref.repr}`".fail)
        }
        args <- i.getLstParameters.asScala.toList.traverse(expr(_)).flatMap(coerced(i.getStringDescriptor, _))
        rtn  <- lift(classes.returned(MethodDescriptor.parseDescriptor(i.getStringDescriptor).ret, callee.repr))
        sym = if (direct) symbolOf(target, i.getName) else callee.sym
        _ <-
          if (direct) record(Output(calls = ListSet(callee)))
          else record(Output(virtualCalls = ListSet(callee)))
        out <- bind(p.Expr.Invoke(p.Type.FnRef(sym), Nil, Some(self), args, rtn))
      } yield out
    }

    private def invoke(i: InvocationExprent): Lowering[p.Term] =
      if (i.getFunctype == InvocationExprent.Type.INIT) delegate(i)
      else if (i.getInvocationType == InvocationExprent.InvocationType.DYNAMIC) lift(dynamic(i))
      else if (i.getInvocationType == InvocationExprent.InvocationType.STATIC) {
        val callee = MethodRef(i.getClassname.replace('/', '.'), i.getName, i.getStringDescriptor)
        for {
          _    <- lift(classes.refuseStub(callee))
          args <- i.getLstParameters.asScala.toList.traverse(expr(_))
          call <- callStatic(callee, args)
        } yield call
      } else
        Option(i.getInstance).flatMap(closureOf(_)) match {
          case Some(c) => c.flatMap(callClosure(_, i))
          case None =>
            Option(i.getInstance).fold(lift(unsupported(i)))(instance => expr(instance).flatMap(callInstance(i, _)))
        }

    private def fieldSelect(f: FieldExprent): Lowering[p.Term.Select] = {
      val where                                 = s"${f.getClassname.replace('/', '.')}.${f.getName}"
      def refused(why: String): Result[Nothing] = s"Unsupported field access `$where`; $why".fail
      for {
        _ <- lift(
          reflectedOf(f.getDescriptor().`type`).fold(().success)(_ =>
            refused("a HostArray read from a field is not supported at run time; capture it instead")
          )
        )
        _    <- lift(if (f.isStatic) refused("static fields have no device storage") else ().success)
        ref  <- lift(classes.reference(f.getClassname))
        sdef <- lift(classes.struct(f.getClassname))
        member <- lift(
          sdef.members.find(_.symbol == f.getName).fold(refused("the layout of its class does not carry it"))(_.success)
        )
        base <- expr(f.getInstance)
        sel <- base match {
          case s: p.Term.Select if s.tpe == ref => s.pure[Lowering]
          case other => lift(refused(s"the receiver is `${other.tpe.repr}`, not `${ref.repr}`"))
        }
      } yield p.Term.Select(sel.root, sel.steps :+ p.PathStep.Deref :+ p.PathStep.Field(member.symbol), member.tpe)
    }

    private def newObject(n: NewExprent): Lowering[p.Term] = {
      val internal = n.getNewType.value
      val what     = internal.replace('/', '.')
      for {
        _         <- lift(classes.reference(internal))
        sdef      <- lift(classes.struct(internal))
        ctor      <- lift(Option(n.getConstructor).failIfEmpty(s"Unsupported allocation of `$what`"))
        parent    <- lift(classes.superOf(internal))
        inherited <- lift(parent.filter(_ != "java/lang/Object").flatTraverse(classes.stateOf(_)))
        _ <- lift(
          inherited.fold(().success)(c =>
            (s"Unsupported allocation of `$what`: its superclass `$c` declares instance state " +
              "the struct has no room for").fail
          )
        )
        _ <- record(Output(allocated = ListSet(what)))
        struct = p.Type.Struct(sdef.name, Nil)
        obj    = fresh(struct)
        _ <- emit(p.Stmt.Var(obj, None))
        _ <- lowerEach(sdef.members)(m =>
          zeroOf(m.tpe).fold(().pure[Lowering])(z =>
            emit(p.Stmt.Mut(p.Term.Select(obj, List(p.PathStep.Field(m.symbol)), m.tpe), p.Expr.Alias(z)))
          )
        )
        self <- bind(
          p.Expr.RefTo(p.Term.Select(obj, Nil, struct), None, struct, p.Type.Space.Private, p.Region.Rooted(obj))
        )
        _ <- construct(internal, ctor.getStringDescriptor, self, ctor.getLstParameters.asScala.toList)
      } yield self
    }

    private def zeroOf(t: p.Type): Option[p.Term] = t match {
      case p.Type.Ptr(comp, space) => Some(p.Term.NullPtrConst(comp, space, p.Region.Opaque))
      case other                   => Scalar.zero(other)
    }

    private def newArray(n: NewExprent): Lowering[p.Term] = {
      val what     = ClassLayouts.readable(n.getNewType)
      val elements = n.getLstArrayElements.asScala.toList
      for {
        _ <- lift(
          if (n.getNewType.arrayDim == 1) ().success
          else s"Unsupported multi-dimensional array allocation of `$what`".fail
        )
        comp <- lift(ClassLayouts.typeOf(n.getNewType.decreaseArrayDim()).leftMap { e =>
          CompilerException(s"Unsupported array allocation of `$what`: ${e.getMessage}", e)
        })
        len <-
          if (n.isDirectArrayInit) (p.Term.IntS32Const(elements.size): p.Term).pure[Lowering]
          else expr(n.getLstDims.get(0)).flatMap(coerce(_, p.Type.IntS32))
        slot = fresh(p.Type.Ptr(comp, Global))
        _ <- emit(p.Stmt.Var(slot, Some(p.Expr.Alloc(comp, len, Global, p.Region.Opaque))))
        sel: p.Term.Select = p.Term.Select(slot, Nil, slot.tpe)
        _ <- lowerEach(elements.zipWithIndex) { (e, i) =>
          for {
            v      <- expr(e)
            stored <- coerce(v, comp)
            _      <- emit(p.Stmt.Update(sel, p.Term.IntS32Const(i), stored))
          } yield ()
        }
      } yield sel
    }

    private def unsupported(e: Exprent): Result[Nothing] = e match {
      case i: InvocationExprent =>
        (s"Unsupported call `${i.getClassname.replace('/', '.')}.${i.getName}${i.getStringDescriptor}`; " +
          "a call through a receiver needs the receiver's class, which the bytecode tier cannot resolve statically").fail
      case f: FieldExprent =>
        s"Unsupported field access `${f.getClassname.replace('/', '.')}.${f.getName}`".fail
      case n: NewExprent =>
        val what = if (n.getNewType.arrayDim > 0) "array allocation" else "allocation"
        s"Unsupported $what of `${n.getNewType.value.replace('/', '.')}`".fail
      case c: ConstExprent if c.getConstType == VarType.VARTYPE_STRING =>
        "Unsupported `String` constant; PolyRegion has no device-side String".fail
      case other => s"Unsupported expression `${other.getClass.getSimpleName}`".fail
    }

    private def arrayParts(a: ArrayExprent): Lowering[(p.Term.Select, p.Term, p.Type)] =
      for {
        arr <- expr(a.getArray)
        idx <- expr(a.getIndex)
        comp <- lift(arr.tpe match {
          case p.Type.Ptr(c, _) => c.success
          case other            => s"Array access needs an array, got `${other.repr}`".fail
        })
        sel <- lift(arr match {
          case s: p.Term.Select => s.success
          case other            => s"Array `${other.repr}` is not addressable".fail
        })
        index <- coerce(idx, p.Type.IntS32)
      } yield (sel, index, comp)

    // `unordered` is what the l and g compare forms report for a NaN operand
    private def threeWay(a: p.Term, b: p.Term, unordered: Int): Lowering[p.Term] = {
      val r                  = fresh(p.Type.IntS32)
      val sel: p.Term.Select = p.Term.Select(r, Nil, p.Type.IntS32)
      for {
        _  <- emit(p.Stmt.Var(r, Some(p.Expr.Alias(p.Term.IntS32Const(unordered))), isMutable = true))
        eq <- bind(p.Expr.IntrOp(p.Intr.LogicEq(a, b)))
        lt <- bind(p.Expr.IntrOp(p.Intr.LogicLt(a, b)))
        gt <- bind(p.Expr.IntrOp(p.Intr.LogicGt(a, b)))
        _ <- emit(
          p.Stmt.Cond(
            eq,
            List(p.Stmt.Mut(sel, p.Expr.Alias(p.Term.IntS32Const(0)))),
            List(
              p.Stmt.Cond(
                lt,
                List(p.Stmt.Mut(sel, p.Expr.Alias(p.Term.IntS32Const(-1)))),
                List(p.Stmt.Cond(gt, List(p.Stmt.Mut(sel, p.Expr.Alias(p.Term.IntS32Const(1)))), Nil))
              )
            )
          )
        )
      } yield sel
    }

    private def binary(f: FunctionExprent): Lowering[p.Term] = {
      val ops = f.getLstOperands
      for {
        a <- expr(ops.get(0))
        b <- expr(ops.get(1))
        r <- apply(f.getFuncType, a, b)
      } yield r
    }

    // the JVM masks a shift distance to the operand width, C and LLVM leave the wider case undefined
    private def shift(t: p.Type, by: p.Term, logical: Boolean, a: p.Term)(
        op: (p.Term, p.Term, p.Type) => p.Intr
    ): Lowering[p.Term] = {
      val mask = if (t == p.Type.IntS64) 63 else 31
      // an unsigned shift on a signed type would drag the sign bit in, so it runs on the unsigned twin
      val opTpe = if (!logical) t else if (t == p.Type.IntS64) p.Type.IntU64 else p.Type.IntU32
      for {
        amount <- coerce(by, p.Type.IntS32)
        masked <- bind(p.Expr.IntrOp(p.Intr.BAnd(amount, p.Term.IntS32Const(mask), p.Type.IntS32)))
        left   <- coerce(a, opTpe)
        right  <- coerce(masked, opTpe)
        bound  <- bind(p.Expr.IntrOp(op(left, right, opTpe)))
        out    <- coerce(bound, t)
      } yield out
    }

    private def apply(ft: FunctionType, a: p.Term, b: p.Term): Lowering[p.Term] = {
      def paired(t: p.Type)(f: (p.Term, p.Term) => p.Expr): Lowering[p.Term] =
        for {
          x <- coerce(a, t)
          y <- coerce(b, t)
          r <- bind(f(x, y))
        } yield r
      def arith(op: (p.Term, p.Term, p.Type) => p.Intr): Lowering[p.Term] =
        lift(promote(a.tpe, b.tpe)).flatMap(t => paired(t)((x, y) => p.Expr.IntrOp(op(x, y, t))))
      def compare(op: (p.Term, p.Term) => p.Intr): Lowering[p.Term] =
        lift(promote(a.tpe, b.tpe)).flatMap(t => paired(t)((x, y) => p.Expr.IntrOp(op(x, y))))
      def bitwise(bool: (p.Term, p.Term) => p.Intr, int: (p.Term, p.Term, p.Type) => p.Intr): Lowering[p.Term] =
        if (a.tpe == p.Type.Bool1 && b.tpe == p.Type.Bool1) bind(p.Expr.IntrOp(bool(a, b)))
        else arith(int)
      def ordering(unordered: Int): Lowering[p.Term] =
        lift(promote(a.tpe, b.tpe)).flatMap { t =>
          for {
            x   <- coerce(a, t)
            y   <- coerce(b, t)
            out <- threeWay(x, y, unordered)
          } yield out
        }
      ft match {
        case FunctionType.ADD => arith(p.Intr.Add(_, _, _))
        case FunctionType.SUB => arith(p.Intr.Sub(_, _, _))
        case FunctionType.MUL => arith(p.Intr.Mul(_, _, _))
        case FunctionType.DIV => arith(p.Intr.Div(_, _, _))
        case FunctionType.REM => arith(p.Intr.Rem(_, _, _))
        case FunctionType.AND => bitwise(p.Intr.LogicAnd(_, _), p.Intr.BAnd(_, _, _))
        case FunctionType.OR  => bitwise(p.Intr.LogicOr(_, _), p.Intr.BOr(_, _, _))
        case FunctionType.XOR => bitwise(p.Intr.LogicNeq(_, _), p.Intr.BXor(_, _, _))

        case FunctionType.SHL  => shift(widen(a.tpe), b, logical = false, a)(p.Intr.BSL(_, _, _))
        case FunctionType.SHR  => shift(widen(a.tpe), b, logical = false, a)(p.Intr.BSR(_, _, _))
        case FunctionType.USHR => shift(widen(a.tpe), b, logical = true, a)(p.Intr.BZSR(_, _, _))

        case FunctionType.EQ => compare(p.Intr.LogicEq(_, _))
        case FunctionType.NE => compare(p.Intr.LogicNeq(_, _))
        case FunctionType.LT => compare(p.Intr.LogicLt(_, _))
        case FunctionType.LE => compare(p.Intr.LogicLte(_, _))
        case FunctionType.GT => compare(p.Intr.LogicGt(_, _))
        case FunctionType.GE => compare(p.Intr.LogicGte(_, _))

        case FunctionType.LCMP  => ordering(0)
        case FunctionType.FCMPL => ordering(-1)
        case FunctionType.DCMPL => ordering(-1)
        case FunctionType.FCMPG => ordering(1)
        case FunctionType.DCMPG => ordering(1)

        case other => lift(s"Unsupported binary operator `$other`".fail)
      }
    }

    private def unify(a: p.Type, b: p.Type): Result[p.Type] =
      if (a == b) a.success else promote(a, b)

    private def shortCircuit(f: FunctionExprent): Lowering[p.Term] = {
      val ops = f.getLstOperands
      for {
        a        <- expr(ops.get(0))
        (rhs, b) <- nested(expr(ops.get(1)))
        l        <- coerce(a, p.Type.Bool1)
        n                  = fresh(p.Type.Bool1)
        sel: p.Term.Select = p.Term.Select(n, Nil, p.Type.Bool1)
        _           <- emit(p.Stmt.Var(n, Some(p.Expr.Alias(l)), isMutable = true))
        (extra, bc) <- nested(coerce(b, p.Type.Bool1))
        cond <-
          if (f.getFuncType == FunctionType.BOOLEAN_AND) l.pure[Lowering] else bind(p.Expr.IntrOp(p.Intr.LogicNot(l)))
        _ <- emit(p.Stmt.Cond(cond, rhs ++ (extra :+ p.Stmt.Mut(sel, p.Expr.Alias(bc))), Nil))
      } yield sel
    }

    private def ternary(f: FunctionExprent): Lowering[p.Term] = {
      val ops = f.getLstOperands
      for {
        c       <- expr(ops.get(0))
        (tb, t) <- nested(expr(ops.get(1)))
        (fb, e) <- nested(expr(ops.get(2)))
        r <- (t.tpe, e.tpe) match {
          case (p.Type.Ptr(p.Type.Struct(x, _), _), p.Type.Ptr(p.Type.Struct(y, _), _)) if x != y =>
            lift(
              classes
                .commonAncestor(ops.get(1).getExprType.value, ops.get(2).getExprType.value)
                .flatMap(
                  _.fold[Result[p.Type]](s"No common class for `${x.repr}` and `${y.repr}`".fail)(classes.reference(_))
                )
            )
          case _ => lift(unify(t.tpe, e.tpe))
        }
        n                  = fresh(r)
        sel: p.Term.Select = p.Term.Select(n, Nil, r)
        _            <- emit(p.Stmt.Var(n, None, isMutable = true))
        (tExtra, tc) <- nested(coerce(t, r))
        (fExtra, fc) <- nested(coerce(e, r))
        cc           <- coerce(c, p.Type.Bool1)
        _ <- emit(
          p.Stmt.Cond(
            cc,
            tb ++ (tExtra :+ p.Stmt.Mut(sel, p.Expr.Alias(tc))),
            fb ++ (fExtra :+ p.Stmt.Mut(sel, p.Expr.Alias(fc)))
          )
        )
      } yield sel
    }

    // `i++` in value position keeps the old value, so every intermediate lands in a temporary
    private def step(f: FunctionExprent, wantValue: Boolean): Lowering[p.Term] = {
      val target    = f.getLstOperands.get(0)
      val increment = f.getFuncType == FunctionType.IPP || f.getFuncType == FunctionType.PPI
      val post      = f.getFuncType == FunctionType.IPP || f.getFuncType == FunctionType.IMM
      def update(read: p.Term, write: p.Term => Lowering[Unit]): Lowering[p.Term] = {
        val t = widen(read.tpe)
        lift(Scalar.one(t).failIfEmpty(s"Cannot synthesise a unit value for ${t.repr}")).flatMap { one =>
          for {
            before  <- if (wantValue && post) snapshot(read) else read.pure[Lowering]
            current <- coerce(before, t)
            next = p.Expr.IntrOp(if (increment) p.Intr.Add(current, one, t) else p.Intr.Sub(current, one, t))
            bound  <- bind(next)
            stored <- coerce(bound, read.tpe)
            _      <- write(stored)
            out <-
              if (!wantValue) p.Term.Unit0Const.pure[Lowering]
              else if (post) before.pure[Lowering]
              else snapshot(stored)
          } yield out
        }
      }
      target match {
        case v: VarExprent =>
          varOf(v).flatMap(sel => update(sel, value => emit(p.Stmt.Mut(sel, p.Expr.Alias(value)))))
        case a: ArrayExprent =>
          arrayParts(a).flatMap { (sel, idx, comp) =>
            bind(p.Expr.Index(sel, idx, comp)).flatMap(read =>
              update(
                read,
                value => coerce(value, comp).flatMap(stored => emit(p.Stmt.Update(sel, idx, stored)))
              )
            )
          }
        case f: FieldExprent =>
          fieldSelect(f).flatMap(sel => update(sel, value => emit(p.Stmt.Mut(sel, p.Expr.Alias(value)))))
        case other => lift(s"Unsupported increment target `${other.getClass.getSimpleName}`".fail)
      }
    }

    private def function(f: FunctionExprent): Lowering[p.Term] = f.getFuncType match {
      case FunctionType.BOOLEAN_AND | FunctionType.BOOLEAN_OR => shortCircuit(f)
      case FunctionType.TERNARY                               => ternary(f)
      case ft if ft.isPPMM                                    => step(f, wantValue = true)
      case FunctionType.BOOL_NOT =>
        for {
          a <- expr(f.getLstOperands.get(0))
          c <- coerce(a, p.Type.Bool1)
          r <- bind(p.Expr.IntrOp(p.Intr.LogicNot(c)))
        } yield r
      case FunctionType.BIT_NOT =>
        for {
          a <- expr(f.getLstOperands.get(0))
          t = widen(a.tpe)
          c <- coerce(a, t)
          r <- bind(p.Expr.IntrOp(p.Intr.BNot(c, t)))
        } yield r
      case FunctionType.NEG =>
        for {
          a <- expr(f.getLstOperands.get(0))
          t = widen(a.tpe)
          c <- coerce(a, t)
          r <- bind(p.Expr.IntrOp(p.Intr.Neg(c, t)))
        } yield r
      case FunctionType.CAST =>
        for {
          a <- expr(f.getLstOperands.get(0))
          t <- lift(ClassLayouts.typeOf(f.getLstOperands.get(1).getExprType))
          r <- coerce(a, t)
        } yield r
      case ft if Option(ft.castType).isDefined =>
        for {
          a <- expr(f.getLstOperands.get(0))
          t <- lift(ClassLayouts.typeOf(ft.castType))
          r <- coerce(a, t)
        } yield r
      case FunctionType.ARRAY_LENGTH =>
        lift("Unsupported `length` of an array; PolyRegion carries array lengths as separate arguments".fail)
      case FunctionType.INSTANCEOF => lift("Unsupported `instanceof`; PolyRegion has no device heap".fail)
      case FunctionType.STR_CONCAT =>
        lift("Unsupported string concatenation; PolyRegion has no device-side String".fail)
      case _ => binary(f)
    }

    private def expr(e: Exprent): Lowering[p.Term] = e match {
      case v: VarExprent        => varOf(v).map(t => t: p.Term)
      case c: ConstExprent      => lift(constOf(c))
      case f: FunctionExprent   => function(f)
      case a: ArrayExprent      => arrayParts(a).flatMap((sel, idx, comp) => bind(p.Expr.Index(sel, idx, comp)))
      case a: AssignmentExprent => assign(a)
      case i: InvocationExprent => invoke(i)
      case f: FieldExprent      => fieldSelect(f).flatMap(snapshot(_))
      case n: NewExprent        => if (n.getNewType.arrayDim > 0) newArray(n) else newObject(n)
      case other                => lift(unsupported(other))
    }

    private def assign(a: AssignmentExprent): Lowering[p.Term] = {
      def value(current: p.Term): Lowering[p.Term] =
        expr(a.getRight).flatMap { r =>
          Option(a.getCondType).fold(r.pure[Lowering])(ft => apply(ft, current, r))
        }
      // Java evaluates the target of a compound assignment before the right hand side
      def store(target: Lowering[p.Term.Select]): Lowering[p.Term] =
        for {
          sel    <- target
          cur    <- if (Option(a.getCondType).isEmpty) sel.pure[Lowering] else snapshot(sel)
          r      <- value(cur)
          stored <- coerce(r, sel.tpe)
          _      <- emit(p.Stmt.Mut(sel, p.Expr.Alias(stored)))
        } yield stored
      a.getLeft match {
        case v: VarExprent =>
          closureOf(a.getRight).filter(_ => Option(a.getCondType).isEmpty) match {
            case Some(closure) =>
              closure.map { c =>
                closures((v.getIndex, v.getVersion)) = c
                p.Term.Unit0Const
              }
            case None => store(varOf(v))
          }
        case l: ArrayExprent =>
          arrayParts(l).flatMap { (sel, idx, comp) =>
            for {
              read   <- bind(p.Expr.Index(sel, idx, comp))
              r      <- value(read)
              stored <- coerce(r, comp)
              _      <- emit(p.Stmt.Update(sel, idx, stored))
            } yield stored
          }
        case f: FieldExprent => store(fieldSelect(f))
        case other           => lift(unsupported(other))
      }
    }

    private def effect(e: Exprent): Lowering[Unit] = e match {
      case a: AssignmentExprent                       => assign(a).void
      case f: FunctionExprent if f.getFuncType.isPPMM => step(f, wantValue = false).void
      case _: VarExprent                              => ().pure[Lowering]
      case i: InvocationExprent                       => invoke(i).void
      case x: ExitExprent =>
        x.getExitType match {
          case ExitExprent.Type.RETURN =>
            Option(x.getValue) match {
              case None => emit(p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const)))
              case Some(v) =>
                for {
                  t <- expr(v)
                  c <- coerce(t, rtn)
                  _ <- emit(p.Stmt.Return(p.Expr.Alias(c)))
                } yield ()
            }
          case ExitExprent.Type.THROW => lift("Unsupported `throw`; PolyRegion kernels cannot throw".fail)
        }
      case other => lift(unsupported(other))
    }

    private def set(v: Int): p.Stmt = p.Stmt.Mut(jmp, p.Expr.Alias(p.Term.IntS32Const(v)))

    // a labelled block is spelled `while (once) { once = false; ... }`, the only thing Break can leave
    private def runOnce(body: List[p.Stmt]): Lowering[Unit] = {
      val once               = fresh(p.Type.Bool1)
      val sel: p.Term.Select = p.Term.Select(once, Nil, p.Type.Bool1)
      for {
        _ <- emit(p.Stmt.Var(once, Some(p.Expr.Alias(p.Term.Bool1Const(true))), isMutable = true))
        _ <- emit(p.Stmt.While(sel, p.Stmt.Mut(sel, p.Expr.Alias(p.Term.Bool1Const(false))) :: body))
      } yield ()
    }

    private def arrive(id: Int, outer: Boolean): Lowering[Unit] =
      for {
        inFlight <- bind(p.Expr.IntrOp(p.Intr.LogicNeq(jmp, p.Term.IntS32Const(0))))
        mine     <- bind(p.Expr.IntrOp(p.Intr.LogicEq(jmp, p.Term.IntS32Const(id))))
        _ <- emit(
          p.Stmt.Cond(inFlight, List(p.Stmt.Cond(mine, List(set(0)), if (outer) List(p.Stmt.Break) else Nil)), Nil)
        )
      } yield ()

    private def jump(e: StatEdge, ctx: List[Wrap]): Result[List[p.Stmt]] =
      Option(e.closure).failIfEmpty("Vineflower produced a break or continue with no enclosing statement").flatMap {
        c =>
          val n = c.id
          if (e.getType == StatEdge.TYPE_CONTINUE) {
            if (ctx.headOption.contains(Wrap.Loop(n))) List(if (register) p.Stmt.Break else p.Stmt.Cont).success
            else if (register) List(set(contId(n)), p.Stmt.Break).success
            else s"Internal error: `continue` to loop $n is not innermost".fail
          } else if (!register && ctx.headOption.exists(w => w == Wrap.Blk(n) || w == Wrap.Loop(n)))
            List(p.Stmt.Break).success
          else if (register) List(set(blkId(n)), p.Stmt.Break).success
          else s"Internal error: `break` to statement $n is not innermost".fail
      }

    private def after(s: Statement, ctx: List[Wrap]): Lowering[Unit] =
      exitEdge(s).filter(isJump(_)).fold(().pure[Lowering])(e => lift(jump(e, ctx)).flatMap(lowerEach(_)(emit(_))))

    private def sequence(xs: List[Statement], ctx: List[Wrap]): Lowering[Unit] =
      lowerEach(xs)(x => statement(x, ctx) *> after(x, ctx))

    private def loop(d: DoStatement, ctx: List[Wrap]): Lowering[Unit] = {
      val kind = d.getLooptype
      def test: Lowering[Unit] = Option(d.getConditionExprent) match {
        case None => ().pure[Lowering]
        case Some(c) =>
          for {
            t   <- expr(c)
            b   <- coerce(t, p.Type.Bool1)
            neg <- bind(p.Expr.IntrOp(p.Intr.LogicNot(b)))
            _   <- emit(p.Stmt.Cond(neg, List(p.Stmt.Break), Nil))
          } yield ()
      }
      for {
        _         <- Option(d.getInitExprent).fold(().pure[Lowering])(effect(_))
        (head, _) <- nested(if (kind == DoStatement.Type.DO_WHILE) ().pure[Lowering] else test)
        (body, _) <- nested(sequence(stats(d), Wrap.Loop(d.id) :: ctx))
        (tail, _) <- nested {
          for {
            _ <- if (kind == DoStatement.Type.DO_WHILE) test else ().pure[Lowering]
            _ <- Option(d.getIncExprent).fold(().pure[Lowering])(effect(_))
          } yield ()
        }
        middle <-
          if (!register) body.pure[Lowering]
          else nested(runOnce(body) *> arrive(contId(d.id), outer = true)).map(_._1)
        _ <- emit(p.Stmt.While(p.Term.Bool1Const(true), head ++ middle ++ tail))
        _ <- arriveAfter(d, ctx)
      } yield ()
    }

    private def branch(f: IfStatement, ctx: List[Wrap]): Lowering[Unit] = {
      def side(body: Statement, edge: StatEdge): Lowering[List[p.Stmt]] =
        (Option(body), Option(edge)) match {
          case (Some(b), _)                 => nested(statement(b, ctx) *> after(b, ctx)).map(_._1)
          case (None, Some(e)) if isJump(e) => lift(jump(e, ctx))
          case _                            => List.empty[p.Stmt].pure[Lowering]
        }
      for {
        _    <- statement(f.getFirst, ctx)
        cond <- lift(Option(f.getHeadexprent).failIfEmpty("Vineflower left an `if` without a condition"))
        c    <- expr(cond.getCondition)
        t    <- side(f.getIfstat, f.getIfEdge)
        e    <- side(f.getElsestat, f.getElseEdge)
        cc   <- coerce(c, p.Type.Bool1)
        _    <- emit(p.Stmt.Cond(cc, t, e))
      } yield ()
    }

    private def block(s: Statement): Lowering[Unit] =
      Option(s.getExprents).fold(().pure[Lowering])(es => lowerEach(es.asScala.toList)(effect(_)))

    private def body(s: Statement, ctx: List[Wrap]): Lowering[Unit] = s match {
      case r: RootStatement         => statement(r.getFirst, ctx) *> after(r.getFirst, ctx)
      case d: DoStatement           => loop(d, ctx)
      case f: IfStatement           => branch(f, ctx)
      case q: SequenceStatement     => sequence(stats(q), ctx)
      case b: BasicBlockStatement   => block(b)
      case _: SwitchStatement       => lift("Unsupported `switch`".fail)
      case _: CatchStatement        => lift("Unsupported `try`/`catch`; PolyRegion kernels cannot throw".fail)
      case _: CatchAllStatement     => lift("Unsupported `finally`; PolyRegion kernels cannot throw".fail)
      case _: SynchronizedStatement => lift("Unsupported `synchronized`; PolyRegion kernels have no monitors".fail)
      case _: GeneralStatement =>
        lift("Vineflower could not recover structured control flow for this region".fail)
      case other => lift(s"Unsupported statement `${other.getClass.getSimpleName}`".fail)
    }

    private def arriveAfter(s: Statement, ctx: List[Wrap]): Lowering[Unit] =
      if (register) arrive(blkId(s.id), ctx.nonEmpty) else ().pure[Lowering]

    def statement(s: Statement, ctx: List[Wrap]): Lowering[Unit] =
      if (!needsBlock(s)) body(s, ctx)
      else
        for {
          (inner, _) <- nested(body(s, Wrap.Blk(s.id) :: ctx))
          _          <- runOnce(inner)
          _          <- arriveAfter(s, ctx)
        } yield ()
  }

  private def varsOf(root: Statement): List[VarExprent] =
    for {
      s <- descend(root)
      e <- s.getVarDefinitions.asScala.toList ::: Option(s.getStatExprents).toList.flatMap(_.asScala)
      case v: VarExprent <- e :: e.getAllExprents(true).asScala.toList
    } yield v

  def lower(
      classBytes: Array[Byte],
      name: String,
      desc: String,
      classes: ClassLayouts.ClassBytes = _ => None
  ): Result[p.Function] =
    lowerWithCalls(classBytes, name, desc, classes).map(_.fn)

  case class Lowered(
      fn: p.Function,
      calls: List[MethodRef],
      intrinsics: List[p.Function],
      structs: List[p.StructDef],
      virtualCalls: List[MethodRef],
      allocated: List[String]
  )

  def lowerWithCalls(
      classBytes: Array[Byte],
      name: String,
      desc: String,
      classes: ClassLayouts.ClassBytes = _ => None,
      withReceiver: Boolean = false
  ): Result[Lowered] =
    Vineflower.structure(classBytes, name, desc)(lowerMethod(_, name, classBytes, classes, withReceiver))

  private def lowerMethod(
      m: Vineflower.Method,
      name: String,
      classBytes: Array[Byte],
      others: ClassLayouts.ClassBytes,
      withReceiver: Boolean
  ): Result[Lowered] = {
    val owner    = m.cl.qualifiedName.replace('/', '.')
    val isStatic = m.mt.hasModifier(CodeConstants.ACC_STATIC)
    val isInit   = name == "<init>"
    val hasThis  = isInit || (!isStatic && withReceiver)
    val classes  = Classes(owner, classBytes, others)
    // a `this`-free instance method is a static one with a slot reserved, the shape of every Scala `object` method
    val receiver = Option.unless(isStatic || hasThis)(
      s"`$owner.$name` is not static and uses its receiver; instance methods need a receiver struct"
    )
    for {
      slotVars <- varsOf(m.root).success
      _        <- receiver.filter(_ => slotVars.exists(_.getIndex == 0)).fold(().success)(_.fail)
      rtn      <- classes.returned(m.md.ret, s"$owner.$name${m.mt.getDescriptor}")
      self     <- if (hasThis) classes.reference(m.cl.qualifiedName).map(List(_)) else List.empty[p.Type].success
      declared <- m.md.params.toList.traverse(classes.typeOf(_))
      argTypes = self ::: declared
      register = needsRegister(m.root)
      lowerer  = Lowerer(rtn, register, classes, receiver)
      base     = if (isStatic || hasThis) 0 else 1
      slots = argTypes
        .foldLeft((List.empty[(Int, p.Type)], base)) { case ((acc, at), t) => ((at, t) :: acc, at + words(t)) }
        ._1
        .reverse
      args = slots.map((at, t) => p.Arg(p.Named(s"a$at", t)))
      // Vineflower narrows a parameter to what it inferred, so the copy lands in the variable the body reads
      entries <- slots.traverse { (at, declaredTpe) =>
        slotVars.filter(_.getIndex == at).minByOption(_.getVersion) match {
          case None    => (at, 0, declaredTpe).success
          case Some(v) => classes.typeOf(v.getVarType).map(t => (at, v.getVersion, t))
        }
      }
      bodyOut <- lowerer.statement(m.root, Nil).run.map(_._1)
      copyOut <- lowerer.copies(entries, args).run.map(_._1)
    } yield {
      val out    = bodyOut |+| copyOut
      val body   = bodyOut.stmts.toList
      val copies = copyOut.stmts.toList
      val prologue =
        Option
          .when(register)(
            p.Stmt.Var(
              p.Named("#jmp", p.Type.IntS32),
              Some(p.Expr.Alias(p.Term.IntS32Const(0))),
              isMutable = true
            )
          )
          .toList ++
          // PolyAST scopes a Var to its block and a slot written in a loop is read after it, so slots are hoisted
          out.declared.values.map(n => p.Stmt.Var(n, None, isMutable = true)).toList
      val fn = p.Function(
        decl = p.FunctionDecl(
          name = symbolOf(owner, name),
          tpeVars = Nil,
          receiver = args.headOption.filter(_ => hasThis),
          args = if (hasThis) args.drop(1) else args,
          moduleCaptures = Nil,
          termCaptures = Nil,
          rtn = rtn,
          affinity = p.Function.Affinity.Offload
        ),
        body = prologue ++ copies ++ body ++ Option.when(
          rtn == p.Type.Unit0 && !body.lastOption.exists { case _: p.Stmt.Return => true; case _ => false }
        )(
          p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
        ),
        visibility = p.Function.Visibility.Exported,
        fpMode = p.Function.FpMode.Relaxed,
        convention = p.CallConvention.RegularCall
      )
      Lowered(
        fn,
        out.calls.toList,
        out.intrinsics.toList,
        classes.structs,
        out.virtualCalls.toList,
        out.allocated.toList
      )
    }
  }

  private def words(t: p.Type): Int = t match {
    case p.Type.IntS64 | p.Type.Float64 => 2
    case _                              => 1
  }
}
