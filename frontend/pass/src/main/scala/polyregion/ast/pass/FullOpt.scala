package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p}

// XXX keep this header when editing the pass: update it, do not remove it
// the optimisation pipeline as one pass: `level` picks the children, `stackDepth` goes to RecursionLower
// examples:
//   level <= 0  ->  nothing
//   level 1     ->  PartialEval; DeadArgElimination; DeadStructElimination
//   level >= 2  ->  Intrinsify; Specialisation; RecursionLower; FnInline; Intrinsify; then the level 1 passes
// edge cases:
//   second Intrinsify  ->  folds the intrinsic calls that inlining a mirror replacement reveals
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

case class FullOpt(level: Int = 3, stackDepth: Int = 1024) extends ProgramPass derives PassArgCodec {
  def apply(program: p.Program, log: Log): p.Program =
    run(program, PassContext(log, PassRunner()))

  override def run(program: p.Program, ctx: PassContext): p.Program =
    FullOpt.children(level, stackDepth).foldLeft(program)((acc, pass) => ctx.run(pass, acc))
}
