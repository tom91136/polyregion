package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p}

// XXX keep this header when editing the pass: update it, do not remove it
// inlines each offload entry of a linked package on its own: takes the functions it reaches, lowers their
// recursion to `maxDepth` frames, then runs FnInline on that entry alone
// examples:
//   entry a{ f() }; entry b{ g() }; f; g  ->  entry a{ <f> }; entry b{ <g> }; f; g   // f and g are pruned later
//   entry a{ fact(n) }; fact recursive    ->  entry a{ <explicit stack loop> }       // + its frame StructDefs
// edge cases:
//   function that is no offload entry  ->  left untouched, host code keeps its calls
//   call from one entry to another     ->  inlined as well, the callee is an ordinary candidate here
//   other exported roots               ->  made internal for the walk, so an entry keeps only its own callees
case class OffloadEntryInline(maxDepth: Int = 1024) extends ProgramPass derives PassArgCodec {

  override def phase: p.Pass.Phase = p.Pass.Phase.PostMono

  override def apply(program: p.Program, log: Log): p.Program = {
    val all    = program.entry.toList ::: program.functions
    val frames = List.newBuilder[p.StructDef]

    def inlineEntry(entry: p.Function): p.Function = {
      val entryLog = log.subLog(entry.name.repr)
      // Each offload entry is independent.  Do not make FnInline build an overload table for, and repeatedly
      // traverse, every other exported package root.  Internalising the candidates lets the ordinary reachability
      // pass retain precisely this entry's transitive callees (including every overload of a reached name).
      val candidates = all.filterNot(_.decl == entry.decl).map(_.copy(visibility = p.Function.Visibility.Internal))
      val reachable = DeadFunctionElimination(
        program.copy(entry = Some(entry), functions = candidates),
        entryLog.subLog("reachable")
      )
      val lowered = RecursionLower(maxDepth)(reachable, entryLog.subLog("recursion"))
      frames ++= lowered.defs.drop(reachable.defs.size)
      FnInline(lowered, entryLog).entry
        .getOrElse(entry)
    }

    def transform(function: p.Function): p.Function =
      if (function.convention == p.CallConvention.OffloadEntry && function.affinity == p.Function.Affinity.Offload)
        inlineEntry(function)
      else function

    val out = program.copy(entry = program.entry.map(transform(_)), functions = program.functions.map(transform(_)))
    frames.result() match {
      case Nil   => out
      case added => out.copy(defs = (out.defs ::: added).distinct)
    }
  }
}
