package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p}

case class FullOpt(level: Int = 3, stackDepth: Int = 1024) extends ProgramPass derives PassArgCodec {
  def apply(program: p.Program, log: Log): p.Program =
    run(program, PassContext(log, PassRunner()))

  override def run(program: p.Program, ctx: PassContext): p.Program =
    FullOpt.children(level, stackDepth).foldLeft(program)((acc, pass) => ctx.run(pass, acc))
}

object FullOpt {
  private val baseline: Vector[ProgramPass] =
    Vector(PartialEval(), DeadArgElimination, DeadStructElimination)

  // XXX Intrinsify runs once to recognise direct `intrinsics.X` calls, then again after
  // FnInline so calls revealed by inlining a mirror replacement (e.g. `Math.abs`
  // body is `intrinsics.abs(x)`) also get folded into Intr/Math nodes.
  def children(level: Int, stackDepth: Int): Vector[ProgramPass] =
    if (level <= 0) Vector.empty
    else if (level == 1) baseline
    else
      Vector(
        printPass(Intrinsify),
        printPass(Specialisation),
        printPass(RecursionLower(stackDepth)),
        printPass(FnInline),
        printPass(Intrinsify)
      ) ++ baseline
}

object PassRegistry {
  val definitions: Vector[PassDef] = Vector(
    PassDef.configured(FullOpt()),
    PassDef.configured(PartialEval()),
    PassDef.singleton(DeadArgElimination),
    PassDef.singleton(DeadFunctionElimination),
    PassDef.singleton(DeadStructElimination),
    PassDef.singleton(FnInline),
    PassDef.configured(RecursionLower()),
    PassDef.singleton(Intrinsify),
    PassDef.singleton(MonoStruct),
    PassDef.singleton(Specialisation),
    PassDef.configured(EscapeAnalysis()),
    PassDef.singleton(ZeroAlloc),
    PassDef.singleton(ArithmeticGuard),
    PassDef.singleton(KernelCaptureFlatten),
    PassDef.configured(OffloadEntryInline()),
    PassDef.configured(SubgroupLower()),
    PassDef.configured(VerifyAnchors()),
    PassDef.singleton(ArenaLower),
    PassDef.singleton(TermCaptureRoot),
    PassDef.singleton(ArenaView),
    PassDef.singleton(RegionRespace),
    PassDef.configured(SourcePointerLegalise()),
    PassDef.configured(SourceStorageLegalise()),
    PassDef.singleton(SourceSelectionLegalise),
    PassDef.configured(SourceNameNormalise()),
    PassDef.configured(WriteSetAnalysis()),
    PassDef.configured(Mirror()),
    PassDef.singleton(StructuredExit),
    PassDef.singleton(GroupFission)
  )

  private val byName = definitions.map(d => d.name -> d).toMap

  def build(spec: p.Pass.Spec): Either[String, ProgramPass | BoundaryPass[?]] =
    byName.get(spec.name) match {
      case Some(defn) => PassArgs.from(spec).flatMap(defn.build).left.map(e => s"${spec.name}: $e")
      case None       => Left(s"unknown pass: ${spec.name}")
    }

  def build(pipeline: p.Pass.Pipeline): Either[String, Vector[ProgramPass | BoundaryPass[?]]] =
    pipeline.steps.foldLeft[Either[String, Vector[ProgramPass | BoundaryPass[?]]]](Right(Vector.empty)) { (acc, spec) =>
      acc.flatMap(xs => build(spec).map(xs :+ _))
    }
}
