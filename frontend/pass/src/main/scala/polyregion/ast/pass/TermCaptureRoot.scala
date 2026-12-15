package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *}
import polyregion.ast.Traversal.*

// XXX keep this header when editing the pass: update it, do not remove it
// moves the separate captures of an entry, as the JVM front ends emit them, into one `#capture` struct pointer.
// ArenaView needs that Ptr(Struct) root to type the pointer fields it reads
// examples:
//   entry f(a; cap n: Int){ n + a }  ->  #term_capture{ Int n }; entry f(#capture, a){ #capture.n + a }
//   entry f(; cap m: S){ m.y }       ->  #term_capture{ S* m }; entry f(#capture){ #capture.m.*.y }
// edge cases:
//   struct capture                         ->  held as a Global pointer, every read gains a Deref step
//   raw pointer capture                    ->  stays that pointer
//   entry that already has a capture root  ->  unchanged
//   capture read in a non-entry function   ->  logged and left unrooted, so inlining has to run first
object TermCaptureRoot extends ProgramPass {

  private val structSym = p.Sym(p.Conventions.TermCaptureStruct)
  private val structTpe = p.Type.Struct(structSym, Nil)
  private val root      = p.Named(p.Conventions.CaptureArg, p.Type.Ptr(structTpe, p.Type.Space.Global))

  def rooted(named: p.Named): p.Named = named.tpe match {
    case s: p.Type.Struct => named.copy(tpe = p.Type.Ptr(s, p.Type.Space.Global))
    case _                => named
  }

  override def apply(program: p.Program, log: Log): p.Program = program.entry match {
    case None => program
    case Some(entry) =>
      if (captureRoot(entry).isDefined) program
      else {
        val captures = entry.decl.moduleCaptures ++ entry.decl.termCaptures
        val bySymbol = captures.map(arg => arg.named.symbol -> arg.named.tpe).toMap
        program.functions.foreach { fn =>
          fn.collectAll[p.Term].foreach {
            case p.Term.Select(named, _, _) if bySymbol.contains(named.symbol) =>
              log.info(s"capture $named.symbol referenced in non-entry $fn.name will not be rooted")
            case _ => ()
          }
        }
        val body = entry.body.map(_.modifyAll[p.Term] {
          case p.Term.Select(named, steps, tpe) if bySymbol.contains(named.symbol) =>
            val path = bySymbol(named.symbol) match {
              case p.Type.Struct(_, _) => p.PathStep.Deref :: steps
              case _                   => steps
            }
            p.Term.Select(root, p.PathStep.Field(named.symbol) :: path, tpe)
          case other => other
        })
        val decl = entry.decl.copy(args = p.Arg(root) :: entry.decl.args, moduleCaptures = Nil, termCaptures = Nil)
        val defn = p.StructDef(structSym, Nil, captures.map(arg => rooted(arg.named)), Nil)
        program.copy(defs = defn :: program.defs, entry = Some(entry.copy(decl = decl, body = body)))
      }
  }
}
