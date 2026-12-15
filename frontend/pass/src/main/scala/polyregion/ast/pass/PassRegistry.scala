package polyregion.ast.pass

import polyregion.ast.PolyAST as p

@SuppressWarnings(Array("scalafix:PackageNaming.redundant-prefix"))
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

  def build(spec: p.Pass.Spec): Either[String, ProgramPass | PassWithResult[?]] =
    byName.get(spec.name) match {
      case Some(defn) => PassArgs.from(spec).flatMap(defn.build).left.map(e => s"${spec.name}: $e")
      case None       => Left(s"unknown pass: ${spec.name}")
    }

  def build(pipeline: p.Pass.Pipeline): Either[String, Vector[ProgramPass | PassWithResult[?]]] =
    pipeline.steps.foldLeft[Either[String, Vector[ProgramPass | PassWithResult[?]]]](Right(Vector.empty)) { (acc, spec) =>
      acc.flatMap(xs => build(spec).map(xs :+ _))
    }
}
