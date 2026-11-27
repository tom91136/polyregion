package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *, given}
import polyregion.ast.Traversal.*

// Wraps JVM module/term captures in the same Ptr(Struct) capture root the C++ frontends emit.
// ArenaView and AddressRefinement both start from captureRoot(receiver | args), so without this
// pass a Scala offload entry keeps by-value pointer fields and logical SPIR-V cannot type them.
object TermCaptureRoot extends ProgramPass {

  private val structSym = p.Sym(p.Conventions.TermCaptureStruct)
  private val structTpe = p.Type.Struct(structSym, Nil)
  private val root      = p.Named(p.Conventions.CaptureArg, p.Type.Ptr(structTpe, p.Type.Space.Global))

  override def apply(program: p.Program, log: Log): p.Program = program.entry match {
    case None => program
    case Some(entry) =>
      if (captureRoot(entry).isDefined) program
      else {
        val captures = entry.decl.moduleCaptures.toList ++ entry.decl.termCaptures.toList
        val bySymbol = captures.map(arg => arg.named.symbol -> arg.named).toMap
        val body = entry.body.map(_.modifyAll[p.Term] {
          case p.Term.Select(named, steps, tpe) if bySymbol.contains(named.symbol) =>
            p.Term.Select(root, p.PathStep.Field(named.symbol) :: steps, tpe)
          case other => other
        })
        val decl = entry.decl.copy(
          args = p.Arg(root) :: entry.decl.args,
          moduleCaptures = Nil,
          termCaptures = Nil
        )
        val defn = p.StructDef(structSym, Nil, captures.map(_.named), Nil)
        program.copy(defs = defn :: program.defs, entry = Some(entry.copy(decl = decl, body = body)))
      }
  }
}
