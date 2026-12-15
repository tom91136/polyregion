package polyregion.launch

import cats.syntax.all.*
import polyregion.ast.ScalarTypes.JvmPrim
import polyregion.ast.Traversal.*
import polyregion.ast.pass.*
import polyregion.ast.{PolyAST as p, *}
import polyregion.bytecode.{BytecodeResolver, CodecEmitter}
import polyregion.javalang.LaunchDescriptor.Source
import polyregion.jvm.Prim
import polyregion.jvm.marshal.TypeLayout

object LoweredCallable {

  object Environment {

    def of[A](
        definition: p.StructDef,
        others: List[p.StructDef],
        options: CompileOptions,
        values: List[(p.Named, A)]
    ): Result[Environment[A]] =
      StructLayouts.of(definition, others, options).map { layout =>
        val offsets = layout.members.map(m => m.name -> m.offsetInBytes.toInt).toMap
        Environment(definition, layout.sizeInBytes.toInt, values.map((named, value) => offsets(named.symbol) -> value))
      }
  }

  case class Environment[+A](definition: p.StructDef, size: Int, fields: List[(Int, A)])

  // the caller can fall back to the host for one of these, any other error is a fault in the program
  class Inexpressible(message: String) extends Exception(message)

  def inexpressible(message: String): Result[Nothing] = Left(Inexpressible(message))

  enum Mode {
    case Callable
    case Region
    case Function
  }

  case class EmittedCodecs(layouts: List[TypeLayout], codecs: List[CodecEmitter.Emitted])

  case class EnvField(named: p.Named, source: Source)

  case class Param(arg: p.Arg, index: Int)

  case class Inputs(captured: List[EnvField], params: List[Param])

  val ResultCapture: String = "#result"

  def hostPrim(prim: JvmPrim): Prim = Prim.of(prim.code)

  def resultOf(tpe: p.Type): Result[Option[JvmPrim]] = tpe match {
    case p.Type.Unit0     => None.success
    case p.Type.Ptr(_, _) => inexpressible(s"result of type `${tpe.repr}` escapes the region")
    case _ =>
      ScalarTypes
        .jvmPrimOf(tpe)
        .map(Some(_))
        .toRight(Inexpressible(s"result of type `${tpe.repr}` cannot be returned from the region"))
  }

  def sourceOf(tpe: p.Type, index: Int): Option[Source] = tpe match {
    case p.Type.Ptr(component, _) => ScalarTypes.jvmPrimOf(component).map(_ => Source.reference(index))
    case other                    => ScalarTypes.jvmPrimOf(other).map(prim => Source.scalar(hostPrim(prim), index))
  }

  @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
  def candidatesOf(resolved: BytecodeResolver.Resolved): (Map[p.Sym, Int], Map[p.Sym, List[Devirtualise.Candidate]]) = {
    val tags = Devirtualise.tagsOf(resolved.dispatch.values.flatten.map(_.cls))
    (tags, Devirtualise.candidatesOf(resolved.dispatch, tags))
  }

  // the JNI layer copies arguments in but never out, so the result goes through a one-element output buffer
  def routeReturnThroughCapture(entry: p.Function): p.Function =
    if (entry.rtn == p.Type.Unit0) entry
    else {
      val slot                  = p.Named(ResultCapture, p.Type.Ptr(entry.rtn, p.Type.Space.Global))
      val target: p.Term.Select = p.Term.Select(slot, Nil, slot.tpe)
      def rewrite(stmts: List[p.Stmt], from: Int): (List[p.Stmt], Int) =
        stmts.foldLeft((List.empty[p.Stmt], from)) { case ((done, n), stmt) =>
          val (rewritten, next) = rewriteStmt(stmt, n)
          (done ::: rewritten, next)
        }
      def rewriteStmt(stmt: p.Stmt, n: Int): (List[p.Stmt], Int) = stmt match {
        case p.Stmt.Return(e) =>
          val tmp = p.Named(s"#rtn$n", entry.rtn)
          (
            List(
              p.Stmt.Var(tmp, Some(e)),
              p.Stmt.Update(target, p.Term.IntS32Const(0), p.Term.Select(tmp, Nil, entry.rtn)),
              p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
            ),
            n + 1
          )
        case p.Stmt.Cond(c, t, f) =>
          val (t1, n1) = rewrite(t, n)
          val (f1, n2) = rewrite(f, n1)
          (List(p.Stmt.Cond(c, t1, f1)), n2)
        case p.Stmt.While(c, b) =>
          val (b1, n1) = rewrite(b, n)
          (List(p.Stmt.While(c, b1)), n1)
        case p.Stmt.ForRange(i, lb, ub, s, b) =>
          val (b1, n1) = rewrite(b, n)
          (List(p.Stmt.ForRange(i, lb, ub, s, b1)), n1)
        case p.Stmt.Annotated(inner, pos, c) =>
          val (inner1, n1) = rewriteStmt(inner, n)
          (inner1.map(p.Stmt.Annotated(_, pos, c)), n1)
        case other => (List(other), n)
      }
      entry.copy(
        decl = entry.decl.copy(termCaptures = entry.termCaptures :+ p.Arg(slot), rtn = p.Type.Unit0),
        body = rewrite(entry.body, 0)._1 :+ p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    }

  // MonoStruct renames structs, and layouts are reported under the new names
  private def runPasses(prog: p.Program, log: Log): (Map[p.Sym, p.Sym], p.Program) = {
    val optimised = scala.Function.chain(
      List[ProgramPass](Intrinsify, Specialisation, PartialEval(), DeadArgElimination).map(pass => pass(_, log))
    )(prog)
    MonoStruct(optimised, log)
  }

  private def refusal[A](f: => A): Result[A] =
    try Right(f)
    catch { case e @ (_: IllegalStateException | _: IllegalArgumentException) => Left(e) }

  def optimise(
      tags: Map[String, Int],
      dispatch: Map[p.Sym, List[Devirtualise.Candidate]],
      owners: Map[p.Sym, List[p.Sym]],
      raw: p.Program,
      entry: p.Function,
      symbol: String,
      log: Log
  ): Result[(Map[p.Sym, p.Sym], p.Program)] = {
    val tagged    = tags.map((fqn, tag) => p.Sym(fqn) -> tag)
    val decorated = raw.copy(defs = Devirtualise.decorate(raw.defs, owners, tagged), entry = Some(entry))
    for {
      named <- refusal(Devirtualise(dispatch)(decorated, log))
      (monoToPoly, prog) = runPasses(named, log)
      failures           = Verify(prog, log, verifyFunction = false).filter(_._2.nonEmpty)
      _ <-
        if (failures.isEmpty) ().success
        else
          s"Verification failed for `$symbol`:\n${failures
              .map((fn, es) => s"${fn.signatureKey}\n${es.map("  -> " + _).mkString("\n")}")
              .mkString("\n")}".fail
    } yield (monoToPoly, prog)
  }

  def uniquelyNamed(program: p.Program): p.Program = {
    val unique = withUniqueNames(program.entry.toList ::: program.functions)
    program.copy(
      entry = unique.headOption.filter(_ => program.entry.isDefined),
      functions = unique.drop(program.entry.toList.size)
    )
  }

  private def withUniqueNames(functions: List[p.Function]): List[p.Function] = {
    val overloaded = functions.groupBy(_.name).filter(_._2.map(_.decl).distinct.sizeIs > 1)
    if (overloaded.isEmpty) functions
    else {
      val renamed = overloaded.map { (name, group) =>
        name -> group.distinctBy(_.decl).zipWithIndex.map((fn, i) => fn.decl -> (name :+ s"$$$i"))
      }
      def choose(name: p.Sym, args: List[p.Type], rtn: p.Type): p.Sym = {
        val candidates = overloaded(name).distinctBy(_.decl)
        val arity      = args.size
        val found = candidates
          .find(fn => fn.args.map(_.named.tpe) == args && fn.rtn == rtn)
          .orElse(candidates.find(fn => fn.args.sizeIs == arity && fn.rtn == rtn))
          .getOrElse(candidates.head)
        renamed(name).find(_._1 == found.decl).get._2
      }
      functions.map { fn =>
        val rewritten = fn.modifyAll[p.Expr] {
          case invoke @ p.Expr.Invoke(p.Type.FnRef(name), _, _, args, rtn) if overloaded.contains(name) =>
            invoke.copy(callee = p.Type.FnRef(choose(name, args.map(_.tpe), rtn)))
          case other => other
        }
        if (overloaded.contains(fn.name))
          rewritten.modifyDecl(_.copy(name = renamed(fn.name).find(_._1 == fn.decl).get._2))
        else rewritten
      }
    }
  }

  private def stored(named: p.Named): p.Named = named.tpe match {
    case p.Type.Ptr(referent @ p.Type.Struct(_, _), p.Type.Space.Private) =>
      named.copy(tpe = p.Type.Ptr(referent, p.Type.Space.Global))
    case _ => named
  }

  def of(
      options: CompileOptions,
      symbol: String,
      mode: Mode,
      entry: p.Function,
      program: p.Program,
      result: Option[JvmPrim],
      emitted: EmittedCodecs,
      inputs: Inputs,
      results: List[p.Arg]
  ): Result[LoweredCallable[Source]] =
    for {
      receiver = entry.decl.receiver.map(r => EnvField(r.named, Source.reference(0))).toList
      fields   = receiver ++ inputs.captured ++ results.map(arg => EnvField(arg.named, Source.result()))
      definition = Option.when(fields.nonEmpty)(
        p.StructDef(p.Sym(s"${symbol}_env"), Nil, fields.map(f => stored(f.named)), Nil)
      )
      self = definition.map(d =>
        p.Named(p.Conventions.EnvCapture, p.Type.Ptr(p.Type.Struct(d.name, Nil), p.Type.Space.Global))
      )
      loads = self.toList.flatMap { s =>
        fields.map { case EnvField(named, _) =>
          val steps = List(p.PathStep.Deref, p.PathStep.Field(named.symbol))
          val field = p.Term.Select(s, steps, stored(named).tpe)
          p.Stmt.Var(
            named,
            Some(named.tpe match {
              case p.Type.Ptr(referent @ p.Type.Struct(_, _), p.Type.Space.Private) =>
                p.Expr.RefTo(
                  p.Term.Select(s, steps :+ p.PathStep.Deref, referent),
                  None,
                  referent,
                  p.Type.Space.Private,
                  p.Region.Rooted(s)
                )
              case _ => p.Expr.Alias(field)
            })
          )
        }
      }
      callable = entry.copy(
        decl = entry.decl.copy(
          name = p.Sym(symbol),
          receiver = self.map(p.Arg(_)),
          args = mode match {
            case Mode.Region => List(p.Arg(p.Named("#i", p.Type.IntS64)))
            case _           => inputs.params.sortBy(_.index).map(_.arg)
          },
          termCaptures = Nil,
          affinity = p.Function.Affinity.Host
        ),
        body = loads ::: entry.body,
        visibility = p.Function.Visibility.Internal,
        convention = p.CallConvention.RegularCall
      )
      environment <- definition.traverse { d =>
        val analysed = WriteSetAnalysis()(
          p.Program(Some(callable), program.functions, (d :: program.defs).distinctBy(_.name)),
          PluginEntry.defaultLog
        )
        Environment.of(
          analysed.defs.find(_.name == d.name).getOrElse(d),
          program.defs,
          options,
          fields.map(f => f.named -> f.source)
        )
      }
    } yield LoweredCallable(
      callable,
      program.functions,
      environment,
      program.defs,
      result,
      emitted.layouts,
      emitted.codecs
    )
}

case class LoweredCallable[+A](
    function: p.Function,
    dependencies: List[p.Function],
    environment: Option[LoweredCallable.Environment[A]],
    defs: List[p.StructDef],
    result: Option[JvmPrim],
    layouts: List[TypeLayout],
    codecs: List[CodecEmitter.Emitted]
) {
  def tpe: p.Type = environment.fold(p.Type.FnRef(function.name): p.Type)(e => p.Type.Struct(e.definition.name, Nil))
}
