package polyregion.ast.pass

import scala.annotation.targetName
import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*

// well-formedness checks over a program
// examples:
//   p rooted, p[i]                      ->  ok
//   unresolved q, q[i] / q[i] = v / q.f ->  "unresolved-pointer-use: cannot determine ..."
//   alloc Local of a runtime size       ->  "Alloc Local ... requires a constant size"
//   PostMono fn still holds a Type.Var  ->  "PostMono: ... contains Type.Var"
//   Global p rooted at a Local a        ->  "p declared Global but rooted at a declared Local"
//   r = (T*) intExpr                    ->  "Cannot cast unrelated type ..."
//   use of an undeclared / retyped name ->  "uses the unseen/already-defined variable ..."
object Verify {

  case class Context(declared: Set[p.Named] = Set.empty, errors: List[String] = Nil) {
    @targetName("merge")
    def |+|(y: Context): Context = copy(declared ++ y.declared, errors ::: y.errors)
    @targetName("declare")
    def +(n: p.Named): Context = copy(declared + n)

    @targetName("reject")
    def ~(error: String): Context = copy(errors = error :: errors)
    @targetName("use")
    def !!(n: p.Named, tree: String): Context =
      if (declared.contains(n)) this
      else {
        (declared.find(_.symbol == n.symbol), n.tpe) match {
          case (Some(existing), _) =>
            copy(errors =
              s"$tree uses the variable ${n.repr}, " +
                s"but its type was already defined as ${existing.tpe.repr}, " +
                s"variables defined up to point: \n\t${declared.mkString("\n\t")}" :: errors
            )
          case (None, _) =>
            copy(errors =
              s"$tree uses the unseen variable ${n.repr}, " +
                s"variables defined up to point: \n\t${declared.mkString("\n\t")}" :: errors
            )
        }
      }
  }

  def validateAlloc(program: p.Program): List[String] = {
    def isConstSize(t: p.Term): Boolean = t match {
      case p.Term.IntS32Const(_) | p.Term.IntS64Const(_) | p.Term.IntU32Const(_) | p.Term.IntU64Const(_) => true
      case _                                                                                             => false
    }
    (program.entry.toList ::: program.functions)
      .flatMap { f =>
        f.collectWhere[p.Expr] {
          case p.Expr.Alloc(_, size, p.Type.Space.Local, _) if !isConstSize(size) =>
            s"Alloc Local in ${f.name.repr} requires a constant size; got ${size.repr}"
        }
      }
  }

  def validatePostMono(program: p.Program): List[String] =
    if (program.phase != p.Pass.Phase.PostMono) Nil
    else {
      val fns = program.entry.toList ::: program.functions
      val typeViolations = fns.flatMap { f =>
        f.collectWhere[p.Type] {
          case t @ p.Type.Var(_, _)     => s"PostMono: ${f.name.repr} contains Type.Var ${t.repr}"
          case t @ p.Type.Exec(_, _, _) => s"PostMono: ${f.name.repr} contains Type.Exec ${t.repr}"
        }
      }
      val tpeVarViolations = fns.collect {
        case f if f.tpeVars.nonEmpty => s"PostMono: ${f.name.repr} still has tpeVars ${f.tpeVars.mkString(",")}"
      }
      typeViolations ::: tpeVarViolations
    }

  def validatePoison(program: p.Program): List[String] =
    (program.entry.toList ::: program.functions).flatMap { f =>
      f.collectWhere[p.Term] { case x: p.Term.Poison =>
        s"${f.name.repr}: unlowered poison value of type ${x.tpe.repr}"
      }
    }

  def validateRegions(program: p.Program): List[String] =
    validateRegions(program, AddressRefinement.session(program))

  def validateRegions(program: p.Program, analysis: AddressRefinement.Session): List[String] =
    (program.entry.toList ::: program.functions).flatMap { f =>
      analysis.solve(f).diagnostics.map(diagnostic => s"${f.name.repr}: $diagnostic")
    }

  def validateRegionSpaces(program: p.Program): List[String] =
    validateRegionSpaces(program, AddressRefinement.session(program))

  def validateRegionSpaces(program: p.Program, refinement: AddressRefinement.Session): List[String] =
    locally {
      (program.entry.toList ::: program.functions).flatMap { f =>
        val analysis = refinement.solve(f)
        val declared = AddressRefinement.declaredNames(f)
        declared.values.view.flatMap { name =>
          for {
            declaredSpace <- AddressRefinement.spaceOf(name.tpe)
            refinedSpace  <- analysis.refinedSpace(name)
            if declaredSpace != refinedSpace
          } yield s"${f.name.repr}: ${name.symbol} declared $declaredSpace but inferred $refinedSpace"
        }.toList
      }
    }

  def validateSingle(
      f: p.Function,
      defs: List[p.StructDef],
      fs: List[p.Function],
      verifyFunction: Boolean,
      sdefLUT: Map[p.Sym, p.StructDef],
      allFnLUT: Map[p.Sym, List[p.Function]]
  ): List[String] = {

    def validatePath(c: Context, term: p.Term.Select): Context = {
      val termRepr = term.repr
      val initial  = c !! (term.root, termRepr)
      val folded = term.steps
        .foldLeft((initial, term.root.tpe: p.Type)) { case ((acc, currTpe), step) =>
          step match {
            case access @ (p.PathStep.Deref | p.PathStep.Index(_)) =>
              currTpe match {
                case p.Type.Ptr(comp, _) => (acc, comp)
                case other =>
                  val kind = if (access == p.PathStep.Deref) "Deref" else "Index"
                  (acc ~ s"$kind step on non-pointer type ${other.repr} in `$termRepr`", other)
              }
            case p.PathStep.IndexDyn(_) =>
              currTpe match {
                case p.Type.Arr(comp, _, _) => (acc, comp)
                case p.Type.Ptr(comp, _)    => (acc, comp)
                case other =>
                  (acc ~ s"IndexDyn step on non-indexable type ${other.repr} in `$termRepr`", other)
              }
            case CellPointer.Marker => (acc, currTpe)
            case p.PathStep.Field(name) =>
              currTpe match {
                case p.Type.Struct(sym, args) =>
                  sdefLUT.get(sym) match {
                    case None =>
                      (acc ~ s"Unknown struct type ${sym.repr} in `$termRepr`", currTpe)
                    case Some(sdef) =>
                      val apTable = sdef.tpeVars.map(_.name).zip(args).toMap
                      val members = sdef.members.map(m =>
                        m.modifyAll[p.Type](_.mapLeaf {
                          case variable @ p.Type.Var(n, _) => apTable.getOrElse(n, variable)
                          case x                           => x
                        })
                      )
                      members.find(_.symbol == name) match {
                        case Some(m) => (acc, m.tpe)
                        case None =>
                          (acc ~ s"Struct ${sdef.repr} does not contain field $name in `$termRepr`", currTpe)
                      }
                  }
                case other =>
                  (acc ~ s"Field step on non-struct type ${other.repr} in `$termRepr`", other)
              }
          }
        }
      val (checks, finalTpe) = folded
      if (finalTpe == term.tpe) checks
      else checks ~ s"Path folds to ${finalTpe.repr} but the select declares ${term.tpe.repr} in `$termRepr`"
    }

    def validateTerm(c: Context, t: p.Term): Context = t match {
      case s: p.Term.Select => validatePath(c, s)
      case _                => c
    }

    def validateSpec(c: Context, op: p.Spec): Context = {
      val c0 = op.terms.foldLeft(c)(validateTerm(_, _))
      def requireTpe(context: Context, term: p.Term, valid: Boolean, message: String): Context =
        if (valid) context else context ~ s"$message; got ${term.tpe.repr}"
      def u32(term: p.Term): Boolean = term.tpe == p.Type.IntU32
      def u64(term: p.Term): Boolean = term.tpe == p.Type.IntU64
      def globalPointer(term: p.Term): Boolean = term.tpe match {
        case p.Type.Ptr(_, p.Type.Space.Global) => true
        case _                                  => false
      }
      def context(c: Context, term: p.Term): Context =
        requireTpe(c, term, term.tpe == p.Spec.ContextType, "execution context has the wrong type")

      op match {
        case x: p.Spec.RemoteLaunch =>
          val dimensions = List(
            "gridX"  -> x.gridX,
            "gridY"  -> x.gridY,
            "gridZ"  -> x.gridZ,
            "blockX" -> x.blockX,
            "blockY" -> x.blockY,
            "blockZ" -> x.blockZ,
            "shmem"  -> x.shmem
          )
          val kernelChecked =
            requireTpe(
              context(c0, x.context),
              x.kernel,
              x.kernel.tpe.isFnRef,
              "kernel must be a function reference"
            )
          val dimensionsChecked = dimensions.foldLeft(kernelChecked) { case (context, (name, term)) =>
            requireTpe(context, term, u32(term), s"launch dimension $name must be U32")
          }
          dimensionsChecked
        case x: p.Spec.RemoteAlloc =>
          requireTpe(context(c0, x.context), x.bytes, u64(x.bytes), "allocation byte count must be U64")
        case x: p.Spec.RemoteTempAlloc =>
          requireTpe(context(c0, x.context), x.bytes, u64(x.bytes), "temporary allocation byte count must be U64")
        case x: p.Spec.RemoteFree =>
          requireTpe(context(c0, x.context), x.ptr, globalPointer(x.ptr), "free operand must be a global pointer")
        case x: p.Spec.RemoteMemcpy =>
          val dstChecked =
            requireTpe(context(c0, x.context), x.dst, globalPointer(x.dst), "copy destination must be a global pointer")
          val srcChecked = requireTpe(dstChecked, x.src, globalPointer(x.src), "copy source must be a global pointer")
          requireTpe(srcChecked, x.bytes, u64(x.bytes), "copy byte count must be U64")
        case x: p.Spec.RemoteSync =>
          context(c0, x.context)
        case x: p.Spec.RemoteExtent =>
          val ptrChecked =
            requireTpe(
              context(c0, x.context),
              x.ptr,
              x.ptr.tpe.isPtr,
              "extent operand must be a pointer"
            )
          requireTpe(ptrChecked, x.bytes, u64(x.bytes), "extent byte count must be U64")
        case _ => c0
      }
    }

    def validateExpr(c: Context, e: p.Expr): Context = e match {
      case p.Expr.Alias(t)   => validateTerm(c, t)
      case p.Expr.SpecOp(op) => validateSpec(c, op)
      case p.Expr.MathOp(_)  => c
      case p.Expr.IntrOp(_)  => c
      case p.Expr.Cast(from, as) =>
        val c0                   = validateTerm(c, from)
        def isNumeric(t: p.Type) = t.kind == p.Type.Kind.Integral || t.kind == p.Type.Kind.Fractional
        (from.tpe, as) match {
          case (a, b) if a == b                                        => c0
          case (p.Type.Struct(_, _), p.Type.Struct(_, _))              => c0
          case (p.Type.Ptr(_, _), p.Type.Ptr(_, _))                    => c0
          case (p.Type.Ptr(_, _), b) if b.kind == p.Type.Kind.Integral => c0
          case (a, b) if isNumeric(a) && isNumeric(b)                  => c0
          case (a, b) => c0 ~ s"Cannot cast unrelated type ${a.repr} to ${b.repr}: ${e.repr}"
        }
      case p.Expr.BitCast(from, as) =>
        val c0 = validateTerm(c, from)
        if (TypeOps.width(from.tpe).nonEmpty && TypeOps.width(from.tpe) == TypeOps.width(as)) c0
        else c0 ~ s"Cannot bit-cast differently-sized or non-scalar type ${from.tpe.repr} to ${as.repr}: ${e.repr}"
      case p.Expr.Invoke(receiver = receiver, args = args) =>
        val c0 = receiver.fold(c)(validateTerm(c, _))
        args.foldLeft(c0)(validateTerm(_, _))
      case p.Expr.ForeignCall(_, args, _) => args.foldLeft(c)(validateTerm(_, _))
      case p.Expr.OffsetOf(_, _)          => c
      case p.Expr.SizeOf(_)               => c
      case p.Expr.Index(lhs, idx, _)      => validateTerm(validateTerm(c, lhs), idx)
      case p.Expr.RefTo(lhs = lhs, idx = idx) =>
        val c0 = validateTerm(c, lhs); idx.fold(c0)(validateTerm(c0, _))
      case p.Expr.Alloc(size = size) => validateTerm(c, size)
    }

    def validateStmt(c: Context, s: p.Stmt): Context = s match {
      case p.Stmt.Var(name, expr, _) =>
        val c0 = expr.fold(identity[Context])(e => validateExpr(_: Context, e))(c + name)
        def varCompatible(t: p.Type, u: p.Type): Boolean = (t, u) match {
          case (a, b) if a == b                                 => true
          case (p.Type.Var(_, _), _) | (_, p.Type.Var(_, _))    => true
          case (p.Type.Ptr(c1, s1), p.Type.Ptr(c2, s2))         => s1 == s2 && varCompatible(c1, c2)
          case (p.Type.Arr(c1, l1, s1), p.Type.Arr(c2, l2, s2)) => l1 == l2 && s1 == s2 && varCompatible(c1, c2)
          case (p.Type.Struct(n1, a1), p.Type.Struct(n2, a2)) =>
            n1 == n2 && a1.size == a2.size && a1.zip(a2).forall((l, r) => varCompatible(l, r))
          case _ => false
        }
        expr match {
          case Some(rhs) if rhs.tpe != name.tpe =>
            if (varCompatible(name.tpe, rhs.tpe)) c0
            else c0 ~ s"Var declaration of incompatible type ${rhs.tpe.repr} != ${name.tpe.repr}: ${s.repr}"
          case _ => c0
        }
      case p.Stmt.Mut(name, expr) =>
        val c0 = validateExpr(validatePath(c, name), expr)
        if (name.tpe == expr.tpe) c0
        else c0 ~ s"Assignment of incompatible type ${expr.tpe.repr} != ${name.tpe.repr}: ${s.repr}"
      case p.Stmt.Update(lhs, idx, value) =>
        validateTerm(validateTerm(validatePath(c, lhs), idx), value)
      case p.Stmt.While(cond, body) =>
        val c0 = validateTerm(c, cond)
        body.foldLeft(c0)(validateStmt(_, _))
      case p.Stmt.Break | p.Stmt.Cont => c
      case p.Stmt.Cond(cond, trueBr, falseBr) =>
        val c0 = validateTerm(c, cond)
        falseBr.foldLeft(trueBr.foldLeft(c0)(validateStmt(_, _)))(validateStmt(_, _))
      case p.Stmt.Return(value) => validateExpr(c, value)
      case p.Stmt.ForRange(induction, lbIncl, ubExcl, step, body) =>
        val c0 = c + induction
        val c1 = validateTerm(c0, lbIncl)
        val c2 = validateTerm(c1, ubExcl)
        val c3 = validateTerm(c2, step)
        body.foldLeft(c3)(validateStmt(_, _))
      case p.Stmt.Annotated(inner, _, _) => validateStmt(c, inner)
      case p.Stmt.Raise(value, exceptionKind, cleanup) =>
        val c0 = validateTerm(c, value)
        val typeErrors = Option
          .when(exceptionKind.tpe != value.tpe)(
            s"raise exception type ${exceptionKind.tpe.repr} does not match value type ${value.tpe.repr}"
          )
          .toList
        val errors = cleanup.foldLeft(c0.copy(errors = Nil))(validateStmt(_, _)).errors
        c0.copy(errors = typeErrors ::: errors ::: c0.errors)
      case p.Stmt.Rethrow => c
      case p.Stmt.Try(body, handlers, fin) =>
        def isolated(initial: Context, stmts: List[p.Stmt]): List[String] =
          stmts.foldLeft(initial.copy(errors = Nil))(validateStmt(_, _)).errors
        val errors = handlers.flatMap(p.Handler.validationErrors(_)) :::
          isolated(c, body) :::
          handlers.flatMap(h => isolated(h.binder.fold(c)(c + _), h.body)) :::
          isolated(c, fin)
        c.copy(errors = errors ::: c.errors)
    }

    val referenceAndTypeErrors = f.body match {
      case Nil => List("Function does not contain any statement")
      case xs =>
        val initialNames = Context(GroupVocabulary.params(f).toSet)
        xs.foldLeft(initialNames)(validateStmt(_, _)).errors
    }

    val varCollisionErrors = f
      .collectWhere[p.Stmt] { case s: p.Stmt.Var => s }
      .groupMap(_.name.symbol)(m => m.name.tpe -> m.expr)
      .collect {
        case (name, xs) if xs.size > 1 =>
          s"Variable $name was defined ${xs.size} times, RHSs=${xs.map((tpe, rhs) => s"${rhs.fold("_")(_.repr)} :$tpe").mkString(";")}"
      }
      .toList

    val badReturnErrors = f.collectWhere[p.Stmt] { case p.Stmt.Return(e) => e.tpe } match {
      case Nil if f.body.isEmpty => Nil
      case Nil                   => List("Function contains no return statements")
      case ts if ts.exists(x => x != f.rtn && !(x == p.Type.Nothing || f.rtn == p.Type.Nothing)) =>
        List(
          s"Not all return stmts return the function return type, expected ${f.rtn.repr}, got ${ts.map(_.repr).mkString(",")}"
        )
      case _ => Nil
    }

    val badFnInvokeErrors =
      if (!verifyFunction) Nil
      else
        f.collectWhere[p.Expr] { case ivk: p.Expr.Invoke =>
          ivk.calleeSym.flatMap(allFnLUT.get(_)) match {
            case None | Some(Nil) => s"Callsite `${ivk.repr}` invokes an undefined function" :: Nil
            case Some(candidates) =>
              val argCount    = ivk.args.size
              val tpeArgCount = ivk.tpeArgs.size
              val matching = candidates.find { f =>
                val sig      = f.signature
                val expected = sig.args.size + sig.moduleCaptures.size + sig.termCaptures.size
                ivk.rtn == sig.rtn &&
                ivk.receiver.map(_.tpe) == sig.receiver &&
                argCount <= expected &&
                tpeArgCount == sig.tpeVars.size
              }
              matching match {
                case Some(_) => Nil
                case None =>
                  val sigs = candidates.map(c => s"  - ${c.signature.repr}").mkString("\n")
                  s"Callsite `${ivk.repr}` does not match any overload of `${ivk.callee.repr}`:\n$sigs" :: Nil
              }
          }
        }.flatten

    val badLaunchErrors =
      if (!verifyFunction) Nil
      else
        f.collectWhere[p.Expr] { case p.Expr.SpecOp(launch: p.Spec.RemoteLaunch) =>
          launch.kernel.tpe match {
            case p.Type.FnRef(name) =>
              allFnLUT.get(name) match {
                case None | Some(Nil) => s"launch references an undefined kernel `${name.repr}`" :: Nil
                case Some(candidates) =>
                  val tpeArgCount = launch.tpeArgs.size
                  val argCount    = launch.args.size
                  val matching = candidates.exists { candidate =>
                    val bindings   = candidate.tpeVars.map(_.name).zip(launch.tpeArgs).toMap
                    val parameters = candidate.decl.runtimeParams(Binders.substType(_, bindings)).map(_.named.tpe)
                    TypeOps.launchShaped(candidate, tpeArgCount, parameters, argCount) &&
                    parameters.zip(launch.args).forall { case (expected, actual) =>
                      (expected, actual.tpe) match {
                        case (p.Type.Ptr(expectedStruct: p.Type.Struct, _), actualStruct: p.Type.Struct) =>
                          expectedStruct == actualStruct
                        case _ => expected == actual.tpe
                      }
                    }
                  }
                  if (matching) Nil
                  else s"launch does not match any kernel overload of `${name.repr}`" :: Nil
              }
            case _ => Nil
          }
        }.flatten

    varCollisionErrors ++ referenceAndTypeErrors ++ badReturnErrors ++ badFnInvokeErrors ++ badLaunchErrors
  }

  def apply(program: p.Program, log: Log, verifyFunction: Boolean): List[(p.Function, List[String])] = {
    val allFunctions = program.entry.toList ::: program.functions
    val sdefLUT      = program.defs.view.map(d => d.name -> d).toMap
    val allFnLUT     = allFunctions.groupBy(_.name)
    val perFn =
      allFunctions.map(f => f -> validateSingle(f, program.defs, allFunctions, verifyFunction, sdefLUT, allFnLUT))
    val global = validateAlloc(program) ::: validatePostMono(program)
    if (global.isEmpty) perFn
    else
      perFn match {
        case (entry, errs) :: rest => (entry, errs ::: global) :: rest
        case Nil                   => program.entry.map(_ -> global).toList
      }
  }
}
