package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *}
import polyregion.ast.Traversal.*

// XXX keep this header when editing the pass: update it, do not remove it
// makes global pointer fields embedded in an offload capture explicit kernel arguments, rewriting both the
// kernel body and every direct or remote launch site to keep the constrained buffer ABI in sync. scalar
// capture fields stay in the aggregate; an escaped by-value subobject is copied locally and its pointer
// fields patched from the explicit arguments before use. a pointer whose pointee holds pointers stays in the
// aggregate, which the runtime marshals as a whole graph (mirror or arena) at the launch
// examples:
//   kernel(cap){ cap.data[i] }          ->  kernel(cap, #ptr){ #ptr[i] }
//   launch(kernel, cap)                 ->  launch(kernel, cap, cap.data)
//   kernel(cap){ copy = cap.view }      ->  copy = cap.view; copy.data = #ptr  (then use copy)
//   kernel(cap){ (*cap.xs).data[i] }    ->  unchanged
// edge cases:
//   scalar-only capture                ->  unchanged
//   a trampoline's single by-value aggregate argument -> treated as its capture
//   module/term captures               ->  retain their flattened call/launch order ahead of ordinary args
//   overloaded remote kernel           ->  selected by substituted effective parameter types
//   pointer-bearing array / union / slot mutation / unsupported escape  ->  rejected
object KernelCaptureFlatten extends ProgramPass {

  override def phase: p.Pass.Phase = p.Pass.Phase.PostMono

  private case class Leaf(path: List[p.PathStep], tpe: p.Type.Ptr)
  private case class PointerArg(leaf: Leaf, arg: p.Arg)
  private case class EscapingStruct(path: List[p.PathStep], tpe: p.Type.Struct, local: p.Named)
  private case class FlattenedCapture(capture: p.Named, pointerArgs: List[PointerArg], escaping: List[EscapingStruct])

  private def fail(kernel: p.Function, message: String): Nothing =
    throw RuntimeException(s"KernelCaptureFlatten: kernel ${kernel.name.repr}: $message")

  private def pathRepr(path: List[p.PathStep]): String =
    if (path.isEmpty) "<capture>"
    else
      path
        .map {
          case p.PathStep.Field(n)    => n
          case p.PathStep.Deref       => "*"
          case p.PathStep.Index(i)    => s"[$i]"
          case p.PathStep.IndexDyn(_) => "[?]"
        }
        .mkString(".")

  override def apply(program: p.Program, log: Log): p.Program = {
    val defs = program.defs.groupBy(_.name)

    def structDef(kernel: p.Function, tpe: p.Type.Struct): p.StructDef = defs.getOrElse(tpe.name, Nil) match {
      case definition :: Nil => definition
      case Nil               => fail(kernel, s"missing definition for capture member type ${tpe.repr}")
      case _                 => fail(kernel, s"ambiguous definitions for capture member type ${tpe.repr}")
    }

    def captureMembers(struct: p.Type.Struct): Option[List[p.Type]] =
      defs.get(struct.name).flatMap(_.headOption).map { definition =>
        val env = definition.tpeVars.map(_.name).zip(struct.args).toMap
        definition.members.map(member => Binders.instantiate(member.tpe, env))
      }

    def hasPointers(tpe: p.Type, seen: Set[p.Sym] = Set.empty): Boolean =
      TypeShape.hasPointer(tpe, captureMembers(_), seen)

    @SuppressWarnings(Array("bonsai:linear-in-loop"))
    def leavesOf(kernel: p.Function, root: p.Type.Struct): List[Leaf] = {
      def walk(tpe: p.Type, path: List[p.PathStep], seen: Set[p.Sym]): List[Leaf] = tpe match {
        case ptr @ p.Type.Ptr(comp, p.Type.Space.Global) =>
          if (hasPointers(comp, Set.empty)) Nil else List(Leaf(path, ptr))
        case ptr: p.Type.Ptr =>
          fail(kernel, s"non-global capture pointer at field ${pathRepr(path)} (${ptr.repr}) is unsupported")
        case array @ p.Type.Arr(comp, _, _) =>
          if (hasPointers(comp, Set.empty))
            fail(kernel, s"pointer-bearing capture array at field ${pathRepr(path)} (${array.repr}) is unsupported")
          Nil
        case struct: p.Type.Struct =>
          if (seen(struct.name))
            fail(kernel, s"recursive by-value capture type ${struct.repr} at field ${pathRepr(path)}")
          val definition = structDef(kernel, struct)
          if (definition.tpeVars.size != struct.args.size)
            fail(kernel, s"type argument mismatch for capture member type ${struct.repr}")
          val env = definition.tpeVars.map(_.name).zip(struct.args).toMap
          if (
            definition.isUnion && definition.members
              .exists(member => hasPointers(Binders.instantiate(member.tpe, env), Set(struct.name)))
          )
            fail(kernel, s"pointer-bearing capture union ${struct.repr} at field ${pathRepr(path)} is unsupported")
          definition.members.flatMap(member =>
            walk(Binders.instantiate(member.tpe, env), path :+ p.PathStep.Field(member.symbol), seen + struct.name)
          )
        case variable: p.Type.Var =>
          fail(kernel, s"unresolved type variable ${variable.repr} at capture field ${pathRepr(path)}")
        case _ => Nil
      }
      walk(root, Nil, Set.empty)
    }

    val allFunctions = program.entry.toList ::: program.functions
    val calls        = allFunctions.flatMap(_.collectWhere[p.Expr] { case call: p.Expr.Invoke => call })
    val launches = allFunctions.flatMap(
      _.collectWhere[p.Expr] { case p.Expr.SpecOp(launch: p.Spec.RemoteLaunch) => launch }
    )
    val byName = allFunctions.groupBy(_.name)

    def launchParameters(kernel: p.Function, tpeArgs: List[p.Type]): List[p.Arg] = {
      val env = kernel.tpeVars.map(_.name).zip(tpeArgs).toMap
      kernel.decl.runtimeParams(Binders.instantiate(_, env))
    }

    def launchTypeMatches(expected: p.Type, actual: p.Type): Boolean = (expected, actual) match {
      case (p.Type.Ptr(expectedStruct: p.Type.Struct, _), actualStruct: p.Type.Struct) =>
        expectedStruct == actualStruct
      case (expectedStruct: p.Type.Struct, p.Type.Ptr(actualStruct: p.Type.Struct, _)) =>
        expectedStruct == actualStruct
      case _ => expected == actual
    }

    def launchTypeCompatible(expected: p.Type, actual: p.Type): Boolean =
      launchTypeMatches(expected, actual) ||
        (expected.kind == p.Type.Kind.Integral && actual.kind == p.Type.Kind.Integral)

    def launchTarget(launch: p.Spec.RemoteLaunch): Option[p.Function] = launch.kernel.tpe match {
      case p.Type.FnRef(name) =>
        val candidates  = byName.getOrElse(name, Nil)
        val tpeArgCount = launch.tpeArgs.size
        val argCount    = launch.args.size
        def matching(typesMatch: (p.Type, p.Type) => Boolean) = candidates.filter { candidate =>
          val parameters = launchParameters(candidate, launch.tpeArgs)
          TypeOps.launchShaped(candidate, tpeArgCount, parameters, argCount) &&
          parameters.zip(launch.args).forall { case (parameter, argument) =>
            typesMatch(parameter.named.tpe, argument.tpe)
          }
        }
        val exact   = matching(launchTypeMatches(_, _))
        val matches = if (exact.nonEmpty) exact else matching(launchTypeCompatible(_, _))
        matches match {
          case kernel :: Nil => Some(kernel)
          case Nil if candidates.exists(_.affinity == p.Function.Affinity.Offload) =>
            val actual = launch.args.map(_.tpe.repr).mkString("(", ", ", ")")
            val expected = candidates
              .filter(_.affinity == p.Function.Affinity.Offload)
              .map { candidate =>
                val parameters =
                  launchParameters(candidate, launch.tpeArgs).map(_.named.tpe.repr).mkString("(", ", ", ")")
                s"${candidate.name.repr}${candidate.tpeVars.map(_.name).mkString("[", ", ", "]")}$parameters"
              }
              .mkString(", ")
            throw RuntimeException(
              s"KernelCaptureFlatten: remote launch of ${name.repr}$actual does not match offload target(s): $expected"
            )
          case Nil => None
          case _ =>
            throw RuntimeException(s"KernelCaptureFlatten: launch of ${name.repr} matches multiple function bodies")
        }
      case _ => None
    }

    def kernelCaptureRoot(kernel: p.Function): Option[(p.Named, p.Type.Struct)] =
      captureRoot(kernel).orElse {
        val aggregates = kernel.args.collect { case p.Arg(named @ p.Named(_, struct: p.Type.Struct, _), _, _) =>
          named -> struct
        }
        Option.when(kernel.convention == p.CallConvention.OffloadEntry && aggregates.size == 1)(aggregates.head)
      }

    def flattenedCaptureOf(kernel: p.Function): Option[FlattenedCapture] = kernelCaptureRoot(kernel) match {
      case None => None
      case Some((capture, captureStruct)) =>
        val leaves = leavesOf(kernel, captureStruct)
        if (leaves.isEmpty) None
        else {
          val captureSelects = kernel.body.flatMap(_.collectWhere[p.Term] {
            case select @ p.Term.Select(root, _, _) if root == capture => select
          })
          val escapes = captureSelects.filter(select =>
            leaves.exists(leaf => select.steps.lengthCompare(leaf.path) < 0 && leaf.path.startsWith(select.steps))
          )
          escapes
            .find(_.steps.isEmpty)
            .foreach { _ =>
              if (!capture.tpe.isStruct)
                fail(
                  kernel,
                  "the entire capture pointer escapes before a pointer leaf; capture identity is unsupported"
                )
            }
          val minimalEscapes = escapes
            .sortBy(_.steps.length)
            .foldLeft(List.empty[p.Term.Select]) { (roots, select) =>
              if (roots.exists(root => select.steps.startsWith(root.steps))) roots else select :: roots
            }
            .reverse
          minimalEscapes.foreach { select =>
            if (!select.tpe.isStruct)
              fail(
                kernel,
                s"pointer-bearing capture subobject ${pathRepr(select.steps)} has non-struct type ${select.tpe.repr}"
              )
          }
          val leafByPath = leaves.groupBy(_.path)
          def rejectSlot(use: String)(steps: List[p.PathStep]): Unit =
            leafByPath
              .get(steps)
              .flatMap(_.headOption)
              .foreach(leaf => fail(kernel, s"$use of capture pointer slot ${pathRepr(leaf.path)} is unsupported"))
          kernel.body
            .flatMap(_.collectWhere[p.Expr] {
              case p.Expr.RefTo(p.Term.Select(root, steps, _), None, _, _, _) if root == capture => steps
            })
            .foreach(rejectSlot("address-taking")(_))
          kernel.body
            .flatMap(_.collectWhere[p.Stmt] {
              case p.Stmt.Mut(p.Term.Select(root, steps, _), _) if root == capture => steps
            })
            .foreach(rejectSlot("mutation")(_))
          val used = leaves.filter(leaf =>
            captureSelects.exists(select => select.steps.startsWith(leaf.path)) ||
              minimalEscapes.exists(select => leaf.path.startsWith(select.steps))
          )
          val pointerArgs = used.zipWithIndex.map { case (leaf, index) =>
            PointerArg(leaf, p.Arg(p.Named(s"#capture_ptr_$index", leaf.tpe)))
          }
          val escaping = minimalEscapes.zipWithIndex.map { case (select, index) =>
            val tpe = select.tpe match {
              case struct: p.Type.Struct => struct
              case other                 => throw IllegalStateException(s"capture escape ${other.repr} is not a struct")
            }
            EscapingStruct(select.steps, tpe, p.Named(s"#capture_copy_$index", tpe))
          }
          Option.when(pointerArgs.nonEmpty)(FlattenedCapture(capture, pointerArgs, escaping))
        }
    }

    val directlyCalled = calls.flatMap(_.calleeSym).toSet.flatMap { name =>
      byName.getOrElse(name, Nil) match {
        case kernel :: Nil
            if kernel.affinity == p.Function.Affinity.Offload &&
              kernel.convention == p.CallConvention.OffloadEntry =>
          List(kernel)
        case Nil      => Nil
        case _ :: Nil => Nil
        case _ =>
          throw RuntimeException(s"KernelCaptureFlatten: called kernel ${name.repr} has multiple function bodies")
      }
    }
    val launchTargets = launches.flatMap(launchTarget(_))
    val flattened: Map[p.FunctionDecl, FlattenedCapture] =
      (directlyCalled ++ launchTargets).flatMap(kernel => flattenedCaptureOf(kernel).map(kernel.decl -> _)).toMap
    val flattenedCallees: Map[p.Sym, (p.Function, FlattenedCapture)] =
      directlyCalled.flatMap(kernel => flattened.get(kernel.decl).map(flat => kernel.name -> (kernel, flat))).toMap

    def rewriteKernel(kernel: p.Function, flat: FlattenedCapture): p.Function = {
      def rewriteTerm(term: p.Term): p.Term = term match {
        case p.Term.Select(root, steps, resultTpe) if root == flat.capture =>
          flat.escaping.find(escaped => steps.startsWith(escaped.path)) match {
            case Some(escaped) => p.Term.Select(escaped.local, steps.drop(escaped.path.length), resultTpe)
            case None =>
              flat.pointerArgs.find(pointerArg => steps.startsWith(pointerArg.leaf.path)) match {
                case Some(pointerArg) =>
                  p.Term.Select(pointerArg.arg.named, steps.drop(pointerArg.leaf.path.length), resultTpe)
                case None => term
              }
          }
        case _ => term
      }
      val rewritten = kernel.body
        .modifyAll[p.Term](rewriteTerm(_))
        .modifyAll[p.Stmt](AddressRefinement.retargetWrites(rewriteTerm(_))(_))
      val stale = rewritten.flatMap(_.collectWhere[p.Term] {
        case select @ p.Term.Select(root, steps, _)
            if root == flat.capture &&
              (flat.pointerArgs.exists(pointerArg => steps.startsWith(pointerArg.leaf.path)) ||
                flat.escaping.exists(escaped => steps.startsWith(escaped.path))) =>
          select
      })
      if (stale.nonEmpty) fail(kernel, s"internal rewrite left pointer-bearing capture access ${stale.head.repr}")
      val prelude = flat.escaping.flatMap { escaped =>
        val copy = p.Stmt.Var(
          escaped.local,
          Some(p.Expr.Alias(p.Term.Select(flat.capture, escaped.path, escaped.tpe))),
          isMutable = true
        )
        val depth = escaped.path.length
        val patches = flat.pointerArgs.collect {
          case pointerArg if pointerArg.leaf.path.startsWith(escaped.path) =>
            p.Stmt.Mut(
              p.Term.Select(escaped.local, pointerArg.leaf.path.drop(depth), pointerArg.leaf.tpe),
              p.Expr.Alias(p.Term.Select(pointerArg.arg.named, Nil, pointerArg.leaf.tpe))
            )
        }
        copy :: patches
      }
      kernel.copy(
        decl = kernel.decl.remapArgs(kernel.args ::: flat.pointerArgs.map(_.arg)),
        body = prelude ::: rewritten
      )
    }

    def extractedArgs(
        kernel: p.Function,
        flat: FlattenedCapture,
        parameters: List[p.Arg],
        arguments: List[p.Term],
        transport: String
    ): List[p.Term] = {
      val expected = parameters.size
      if (arguments.size != expected)
        fail(kernel, s"$transport has ${arguments.size} arguments but kernel has $expected effective parameters")
      val captureIndex = parameters.indexWhere(_.named == flat.capture)
      if (captureIndex < 0)
        fail(kernel, s"capture ${flat.capture.symbol} is absent from the effective kernel parameters")
      val captureArg = arguments(captureIndex) match {
        case select: p.Term.Select => select
        case other                 => fail(kernel, s"$transport capture argument ${other.repr} is not a Select")
      }
      flat.pointerArgs.map(pointerArg =>
        p.Term.Select(captureArg.root, captureArg.steps ::: pointerArg.leaf.path, pointerArg.leaf.tpe): p.Term
      )
    }

    def rewriteCalls(owner: p.Function): p.Function = owner.modifyAll[p.Expr] {
      case call: p.Expr.Invoke if call.calleeSym.exists(flattenedCallees.contains(_)) =>
        val (kernel, flat) = flattenedCallees(call.calleeSym.get)
        val params         = call.receiver.toList ::: call.args
        val parameters     = kernel.decl.invokeParams
        call.copy(args = call.args ::: extractedArgs(kernel, flat, parameters, params, "call"))
      case p.Expr.SpecOp(launch: p.Spec.RemoteLaunch) =>
        launchTarget(launch).flatMap(kernel => flattened.get(kernel.decl).map(kernel -> _)) match {
          case Some((kernel, flat)) =>
            val parameters = launchParameters(kernel, launch.tpeArgs)
            p.Expr.SpecOp(
              launch.copy(args = launch.args ::: extractedArgs(kernel, flat, parameters, launch.args, "launch"))
            )
          case None => p.Expr.SpecOp(launch)
        }
      case expr => expr
    }

    val entry =
      program.entry.map(function =>
        rewriteCalls(flattened.get(function.decl).fold(function)(rewriteKernel(function, _)))
      )
    val functions = program.functions.map(function =>
      rewriteCalls(flattened.get(function.decl).fold(function)(rewriteKernel(function, _)))
    )
    if (flattened.nonEmpty)
      log.info(
        s"flattened ${flattened.values.view.map(_.pointerArgs.size).sum} capture pointer field(s) across ${flattened.size} kernel(s)"
      )
    program.copy(entry = entry, functions = functions)
  }
}
