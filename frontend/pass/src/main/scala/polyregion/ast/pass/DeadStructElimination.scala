package polyregion.ast.pass

import polyregion.ast.Traversal.*
import polyregion.ast.{PolyAST as p, *}

// XXX keep this header when editing the pass: update it, do not remove it
// drops StructDefs unreachable from the functions, following parents + member struct types
// examples:
//   used A{ b: B }, B, C; fn f(a: A)  ->  A, B   (C dropped, A reaches B via member)
//   used D extends E; fn f(d: D)       ->  D, E   (E kept via parent)
// edge cases:
//   struct behind a pointer, array or type argument  ->  kept, any mention of its type counts
//   function never called                            ->  still a root; DeadFunctionElimination removes those
object DeadStructElimination extends ProgramPass {

  override def apply(program: p.Program, log: Log): p.Program = {
    def functionStructReferences(value: p.Function): Set[p.Sym] =
      value.collectWhere[p.Type] { case struct: p.Type.Struct => struct.name }.toSet

    def definitionStructReferences(value: p.StructDef): Set[p.Sym] =
      value.collectWhere[p.Type] { case struct: p.Type.Struct => struct.name }.toSet

    val roots: Set[p.Sym] =
      (program.entry.toList ::: program.functions)
        .flatMap(functionStructReferences(_))
        .toSet

    val byName = program.defs.map(d => d.name -> d).toMap

    val live = Closure.reachable(roots)(s => byName.get(s).toList.flatMap(definitionStructReferences(_)))
    if (log.enabled) {
      log.info("kept", live.toSeq.map(_.repr).sorted*)
      log.info("dropped", program.defs.map(_.name).filterNot(live.contains(_)).map(_.repr).sorted*)
    }
    program.copy(defs = program.defs.filter(d => live.contains(d.name)))
  }

}
