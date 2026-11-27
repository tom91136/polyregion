package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *, given}
import polyregion.ast.Traversal.*

// Wraps JVM captures in the Ptr(Struct) root ArenaView needs to type their pointer fields.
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
        program.functions.foreach { fn =>
          fn.collectAll[p.Term].foreach {
            case p.Term.Select(named, _, _) if bySymbol.contains(named.symbol) =>
              log.info(s"capture $named.symbol referenced in non-entry $fn.name will not be rooted")
            case _ => ()
          }
        }
        val body = entry.body.map(_.modifyAll[p.Term] {
          case p.Term.Select(named, steps, tpe) if bySymbol.contains(named.symbol) =>
            p.Term.Select(root, p.PathStep.Field(named.symbol) :: steps, tpe)
          case other => other
        })
        val decl = entry.decl.copy(args = p.Arg(root) :: entry.decl.args, moduleCaptures = Nil, termCaptures = Nil)
        val defn = p.StructDef(structSym, Nil, captures.map(_.named), Nil)
        program.copy(defs = defn :: program.defs, entry = Some(entry.copy(decl = decl, body = body)))
      }
  }
}
