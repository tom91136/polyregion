package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *}

// XXX keep this header when editing the pass: update it, do not remove it
// emulates fixed-width subgroup operations with workgroup-local scratch and barriers for targets without
// native subgroup support. subgroup size/lane become constants and local-id arithmetic; shuffles, votes and
// ballots exchange scalar or aggregate leaves through scratch sized to the configured workgroup ceiling
// examples:
//   subgroupSize()             ->  width
//   laneIdx()                  ->  linearLocalIdx & (width - 1)
//   shuffleDown(x, delta)      ->  scratch[localIdx] = x; barrier; scratch[subgroupBase + lane + delta]
//   voteAny(p) / voteAll(p)    ->  one predicate slot per workgroup lane, folded over the lanes of each subgroup
//   ballot(p)                  ->  one predicate slot per workgroup lane, packed into an i32 mask
// edge cases:
//   source outside subgroup/workgroup  ->  shuffle retains the calling lane's value
//   aggregate shuffle                  ->  one scratch buffer per scalar leaf
//   control flow                       ->  native collectives require subgroup-uniform participation; emulation requires
//                                         whole-workgroup-uniform participation because it synchronises local scratch
//   width / maxGroupSize               ->  require a power-of-two width <= 32 and a divisible ceiling <= 1024;
//                                         width 1 is a barrier-free scalar subgroup, valid under divergent control flow
//   group lowering disabled            ->  leave GpuGroup* operations for a native backend
//   subgroupBarrier(mask)              ->  a workgroup barrier for the all-lanes mask, none at width 1; else an error
//   nativeGroups                       ->  `kind.op.type` entries (kind: reduce|inclusive|exclusive, e.g. reduce.Add.I32)
//                                         joined by `|` that stay for the backend even when lowerGroups is set
case class SubgroupLower(
    width: Int = 32,
    maxGroupSize: Int = 1024,
    lowerSubgroups: Boolean = true,
    lowerGroups: Boolean = false,
    nativeGroups: String = ""
) extends ProgramPass derives PassArgCodec {
  override def phase: p.Pass.Phase = p.Pass.Phase.PostMono

  override def apply(program: p.Program, log: Log): p.Program = {
    require(
      width > 0 && width <= 32 && Integer.bitCount(width) == 1,
      s"width must be a power of two in [1, 32]: $width"
    )
    require(
      maxGroupSize >= width && maxGroupSize <= 1024 && maxGroupSize % width == 0,
      s"maxGroupSize must be a multiple of width in [$width, 1024]: $maxGroupSize"
    )
    SubgroupLowering(program, width, maxGroupSize, lowerSubgroups, lowerGroups, nativeGroups).run()
  }
}
