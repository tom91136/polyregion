package polyregion.javalang

import cats.syntax.all.*
import com.sun.source.tree.*
import com.sun.source.util.Trees
import com.sun.tools.javac.code.Symbol as JSymbol
import com.sun.tools.javac.comp.Attr
import com.sun.tools.javac.processing.JavacProcessingEnvironment
import com.sun.tools.javac.tree.JCTree
import com.sun.tools.javac.util.{Context, JCDiagnostic, Position}
import polyregion.ast.pass.Devirtualise
import polyregion.ast.pass.Devirtualise.DispatchTarget
import polyregion.ast.{PolyAST as p, *}
import polyregion.bytecode.{BytecodeResolver, ClassLayouts, MethodRef}
import polyregion.intrinsic.IntrinsicTable

import javax.annotation.processing.ProcessingEnvironment
import javax.lang.model.`type`.{ArrayType, TypeKind, TypeMirror}
import javax.lang.model.element.TypeElement
import javax.tools.{JavaFileManager, JavaFileObject, StandardLocation}
import scala.annotation.tailrec
import scala.collection.immutable.{ListSet, VectorMap}
import scala.jdk.CollectionConverters.*

object TreeRemapper {

  import polyregion.ast.Env.debug
  import TreeClosures.*
  import TreeDispatch.*
  import TreeScope.*
  import TreeStatements.*
  import TreeSymbols.*
  import TreeTerms.*

  @SuppressWarnings(Array("bonsai:identical-cases"))
  enum Capture {
    case Arg(index: Int)
    case Length(index: Int)
    case RowLengths(index: Int)
    case StaticField(owner: String, name: String)
    case Receiver
  }

  case class Captured(name: String, capture: Capture)

  case class Region(
      program: p.Program,
      captures: List[Captured],
      tags: Map[String, Int],
      dispatch: Map[p.Sym, List[Devirtualise.Candidate]],
      owners: Map[p.Sym, List[p.Sym]],
      outerRefs: Set[(String, String)]
  )

  case class Sources(
      env: ProcessingEnvironment,
      trees: Trees,
      classTable: Map[String, TypeElement],
      methodTable: Map[String, MethodTree],
      localTrees: Map[JSymbol.MethodSymbol, MethodTree],
      // the .java file being processed, recorded on generated class files so zinc can attribute them
      sourceFile: String = ""
  )

  private enum Role {
    case Entry
    case ReferencingEntry
    case Callee
  }

  private def compileMethod(
      m: MethodTree,
      inputs: Inputs,
      role: Role,
      known: Findings
  ): Result[(p.Function, List[JSymbol.VarSymbol], List[Captured], Findings)] = m match {
    case md: JCTree.JCMethodDecl =>
      JavaTyper
        .typer(md.sym.getReturnType)
        .flatMap(compileBody(md, inputs, role != Role.Callee, role != Role.Entry, known, _).run)
        .map { case ((_, found), (fn, statics, captures)) => (fn, statics, captures, found) }
  }

  private def compileBody(
      md: JCTree.JCMethodDecl,
      inputs: Inputs,
      isEntry: Boolean,
      byReference: Boolean,
      known: Findings,
      rtn: p.Type
  ): Lower[(p.Function, List[JSymbol.VarSymbol], List[Captured])] = {
    val receiver =
      if (md.sym.isStatic) None
      else
        Some(p.Arg(p.Named("this", passed(isEntry, byReference, p.Type.Struct(p.Sym(ownerName(md.sym)), Nil)))))
    val params = md.getParameters.asScala.toVector
    val shift  = if (receiver.isDefined) 1 else 0
    val base = Scope(
      inputs = inputs,
      names = Names(),
      self = md.sym,
      rtnType = rtn,
      receiver = receiver.map(_.named),
      known = known
    )
    for {
      typed <- params.toList.traverse { v =>
        inputs.capturedClosures.get(declOf(v)).filter(_ => isEntry) match {
          case Some(c) => (Left(c): Either[Closure, p.Type]).success
          case None =>
            JavaTyper.typer(jcType(v)).map(tpe => Right(passed(isEntry, byReference, tpe)))
        }
      }.lower
      (boundScope, bound) = typed.zip(params).zipWithIndex.mapAccumulate(base) {
        case (s, ((Left(c), v), _)) => (s.copy(closures = s.closures.updated(declOf(v), c)), None)
        case (s, ((Right(tpe), v), i)) =>
          val named = p.Named(s.uniqueName(v.getName.toString), tpe)
          (
            s.copy(locals = s.locals.updated(declOf(v), named), paramOf = s.paramOf.updated(declOf(v), i)),
            Some(named -> Capture.Arg(i + shift))
          )
      }
      staticTypes <- boundScope.staticParamsOf(md.sym).traverse(v => JavaTyper.typer(v.asType).map(v -> _)).lower
      (staticScope, staticArgs) = staticTypes.mapAccumulate(boundScope) { case (s, (v, tpe)) =>
        val named = p.Named(s"#static${s.staticFields.size}", p.Type.Ptr(tpe, p.Type.Space.Global))
        (s.copy(staticFields = s.staticFields.updated(v, named)), p.Arg(named))
      }
      measured =
        if (isEntry) params.zipWithIndex.collect { case (v, i) if jcType(v).getKind == TypeKind.ARRAY => (v, i) }.toList
        else staticScope.lengthParamsOf(md.sym).map(i => (params(i), i))
      (lengthScope, lengths) = measured.mapAccumulate(staticScope) { case (s, (v, i)) =>
        val named = p.Named(s"#len$i", p.Type.IntS32)
        (
          s.copy(arrayLengths = s.arrayLengths.updated(declOf(v), p.Term.Select(named, Nil, p.Type.IntS32))),
          named -> Capture.Length(i + shift)
        )
      }
      rowParams =
        if (isEntry) params.zipWithIndex.collect { case (v, i) if isArrayOfArrays(jcType(v)) => (v, i) }.toList
        else Nil
      (rowScope, rows) = rowParams.mapAccumulate(lengthScope) { case (s, (v, i)) =>
        val named = p.Named(s"#rowlen$i", p.Type.Ptr(p.Type.IntS32, p.Type.Space.Global))
        (
          s.copy(rowLengths = s.rowLengths.updated(declOf(v), RowLength.PerRow(p.Term.Select(named, Nil, named.tpe)))),
          named -> Capture.RowLengths(i + shift)
        )
      }
      captured = bound.flatten ::: lengths ::: rows
      args     = captured.map((named, _) => p.Arg(named))
      lowered <- nested(Option(md.getBody).fold(Lower.pure(rowScope))(b => mapStmt(rowScope, b)))
      (bodyStmts, finalScope) = lowered
      body = bodyStmts.lastOption match {
        case Some(p.Stmt.Return(_))   => bodyStmts
        case _ if rtn == p.Type.Unit0 => bodyStmts :+ p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
        case _                        => bodyStmts
      }
    } yield (
      p.Function(
        decl = p.FunctionDecl(
          name = p.Sym(fullName(md.sym)),
          tpeVars = Nil,
          receiver = receiver,
          // entries are laid out as [tid] [receiver] moduleCaptures ++ termCaptures ++ args, and a lambda impl's params are its captures
          args = if (isEntry) Nil else args ++ staticArgs,
          moduleCaptures = Nil,
          // static slots follow the parameters and their lengths, in the order compileRegion lists captures
          termCaptures =
            if (isEntry) args ++ finalScope.staticFields.values.map(p.Arg(_))
            else Nil,
          rtn = rtn,
          affinity = p.Function.Affinity.Offload
        ),
        body = body,
        visibility = p.Function.Visibility.Exported,
        fpMode = p.Function.FpMode.Relaxed,
        convention = if (isEntry) p.CallConvention.OffloadEntry else p.CallConvention.RegularCall
      ),
      finalScope.staticFields.keys.toList,
      receiver.map(r => Captured(r.named.symbol, Capture.Receiver)).toList ++
        captured.map((named, capture) => Captured(named.symbol, capture)) ++
        finalScope.staticFields.map((v, named) =>
          Captured(named.symbol, Capture.StaticField(binaryOwnerName(v), v.name.toString))
        )
    )
  }

  // javac attributes class by class, so a callee queued after the caller still has an unattributed tree
  private def attribute(context: Option[Context], sym: JSymbol.MethodSymbol): Unit =
    context.foreach { ctx =>
      val owner = sym.owner.outermostClass()
      Attr.instance(ctx).attribClass(JCDiagnostic.SimpleDiagnosticPosition(Position.NOPOS), owner)
    }

  private def compileTransitive(
      trees: Trees,
      inputs: Inputs,
      known: Findings,
      entrySym: JSymbol.MethodSymbol
  ): Result[(List[p.Function], Findings)] = {
    // GENERATE-phase trees are already lowered so getTree is null, callees resolve from methodTable
    def calleeTree(sym: JSymbol.MethodSymbol): Option[MethodTree] = {
      attribute(inputs.context, sym)
      inputs.treeOf(sym).orElse(Option(trees.getTree(sym)).collect { case mt: MethodTree => mt })
    }
    @tailrec def go(
        seen: Set[JSymbol.MethodSymbol],
        compiled: List[p.Function],
        found: Findings
    ): Result[(List[p.Function], Findings)] =
      found.fnSyms.find(!seen(_)) match {
        case None => (compiled.reverse, found).success
        case Some(sym) =>
          calleeTree(sym).filter(bodied(_)) match {
            case Some(mt) =>
              compileMethod(mt, inputs, Role.Callee, found) match {
                case Right((fn, _, _, next)) => go(seen + sym, fn :: compiled, found |+| next)
                case Left(e)                 => Left(e)
              }
            case None =>
              debug(s"[PolyAST] skip dependency (no reachable body): ${fullName(sym)}")
              go(seen + sym, compiled, found)
          }
      }
    go(Set(entrySym), Nil, known)
  }

  // TODO collect struct refs nested in bodies too
  private def structSyms(fns: List[p.Function]): List[p.Sym] = {
    def sig(fn: p.Function) =
      (fn.receiver.toList ++ fn.args ++ fn.moduleCaptures ++ fn.termCaptures).map(_.named.tpe) :+ fn.rtn
    fns.flatMap(fn => sig(fn).flatMap(JavaTyper.structSyms(_))).distinct
  }

  private def saturate[A, B: Ordering](
      seed: Iterable[(JSymbol.MethodSymbol, Iterable[A])]
  )(grow: Map[JSymbol.MethodSymbol, ListSet[A]] => Map[JSymbol.MethodSymbol, ListSet[A]])(
      key: A => B
  ): Map[JSymbol.MethodSymbol, List[A]] = {
    @tailrec def fix(acc: Map[JSymbol.MethodSymbol, ListSet[A]]): Map[JSymbol.MethodSymbol, ListSet[A]] = {
      val next = grow(acc)
      if (next == acc) acc else fix(next)
    }
    val start = seed.foldLeft(Map.empty[JSymbol.MethodSymbol, ListSet[A]]) { case (acc, (f, as)) =>
      acc.updated(f, acc.getOrElse(f, ListSet.empty[A]) ++ as)
    }
    fix(start).map((f, as) => f -> as.toList.sortBy(key))
  }

  // only the entry can grow a capture, so a function touching a static takes the buffer as a parameter its caller forwards
  private def staticParams(found: Findings): Map[JSymbol.MethodSymbol, List[JSymbol.VarSymbol]] =
    saturate(
      (found.directStatics.keys ++ found.callees.keys).map(f => f -> found.directStatics.getOrElse(f, ListSet.empty))
    ) { reaches =>
      reaches.map { (f, fs) =>
        f -> found.callees
          .getOrElse(f, ListSet.empty)
          .foldLeft(fs)((acc, g) => acc ++ reaches.getOrElse(g, ListSet.empty))
      }
    }(fullName(_))

  private def lengthParams(found: Findings): Map[JSymbol.MethodSymbol, List[Int]] =
    saturate(found.measuredParams) { needs =>
      found.lengthFlows.foldLeft(needs) { case (outer, (caller, flows)) =>
        flows.foldLeft(outer) { case (acc, (callee, calleeIdx, callerIdx)) =>
          if (acc.get(callee).exists(_.contains(calleeIdx)))
            acc.updated(caller, acc.getOrElse(caller, ListSet.empty[Int]) + callerIdx)
          else acc
        }
      }
    }(identity)

  private def classBytesOf(env: ProcessingEnvironment): BytecodeResolver.ClassBytes = {
    val manager = env match {
      case j: JavacProcessingEnvironment => Option(j.getContext.get(classOf[JavaFileManager]))
      case _                             => None
    }
    owner =>
      manager
        .flatMap(m => Option(m.getJavaFileForInput(StandardLocation.CLASS_PATH, owner, JavaFileObject.Kind.CLASS)))
        .map { f =>
          val in = f.openInputStream()
          try in.readAllBytes()
          finally in.close()
        }
        .orElse(BytecodeResolver.runtimeClasses(owner))
  }

  private def applyBytecode(found: Findings, resolved: BytecodeResolver.Resolved): Findings = {
    val withDispatch = resolved.dispatch.foldLeft(found) { case (acc, (callee, targets)) =>
      acc.copy(dispatch = acc.dispatch.updated(callee, ListSet(targets)))
    }
    resolved.owners.foldLeft(withDispatch) { case (acc, (owner, impls)) =>
      acc.copy(owners = acc.owners.updated(owner, acc.owners.getOrElse(owner, ListSet.empty) ++ impls))
    }
  }

  private def soleTargets(
      dispatch: VectorMap[p.Sym, ListSet[List[DispatchTarget]]]
  ): Result[Map[p.Sym, List[DispatchTarget]]] =
    dispatch.toList.foldLeft(Map.empty[p.Sym, List[DispatchTarget]].success) { case (acc, (callee, targets)) =>
      targets.toList match {
        case one :: Nil => acc.map(_ + (callee -> one))
        case _          => s"Call sites of `${callee.fqcn}` disagree on the arguments its implementations take".fail
      }
    }

  // lowering a candidate can reach more bytecode, and bytecode can reach more candidates, so both run until neither grows
  @tailrec
  private def settle(
      trees: Trees,
      inputs: Inputs,
      entrySym: JSymbol.MethodSymbol,
      known: Findings
  ): Result[(List[p.Function], BytecodeResolver.Resolved, Findings)] =
    compileTransitive(trees, inputs, known, entrySym) match {
      case Left(e) => Left(e)
      case Right((fns, found)) =>
        val before = found.fnSyms.size
        @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
        var viaBytecode = Findings.empty
        val sourced: MethodRef => Result[List[DispatchTarget]] = ref =>
          sourceTargets(inputs, found)(ref).run.map { case ((_, f), ts) =>
            viaBytecode = viaBytecode |+| f
            ts
          }
        BytecodeResolver.resolve(found.bytecodeRoots.toList, inputs.classBytes, sourced) match {
          case Left(e) => Left(e)
          case Right(resolved) =>
            val merged = applyBytecode(found |+| viaBytecode, resolved)
            if (merged.fnSyms.size > before) settle(trees, inputs, entrySym, merged)
            else (fns, resolved, merged).success
        }
    }

  def compileRegion(sources: Sources, entry: MethodTree, byReference: Boolean = false): Result[Region] = {
    val role = if (byReference) Role.ReferencingEntry else Role.Entry
    import sources.*
    val entrySym = methodDeclSym(entry)
    val context = env match {
      case javac: JavacProcessingEnvironment => Some(javac.getContext)
      case _                                 => None
    }
    val exploring = Inputs(
      localTrees,
      methodTable,
      classTable,
      env.getElementUtils,
      env.getTypeUtils,
      capturedClosures(localTrees, entry),
      classBytesOf(env),
      context,
      hidden = None
    )
    for {
      // exploratory lowering, discarded: learns the call graph and statics needed to size signatures
      first <- compileMethod(entry, exploring, role, Findings.empty)
      (_, _, _, found1) = first
      explored <- settle(trees, exploring, entrySym, found1)
      (_, _, all1) = explored
      _ <- soleTargets(all1.dispatch)
      inputs = exploring.copy(hidden = Some(HiddenParams(staticParams(all1), lengthParams(all1))))
      second <- compileMethod(entry, inputs, role, all1.copy(dispatch = VectorMap.empty))
      (entryFn, _, captures, found2) = second
      settled <- settle(trees, inputs, entrySym, all1.copy(dispatch = VectorMap.empty) |+| found2)
      (sourceFns, bytecode, all) = settled
      depFns                     = IntrinsicTable.dedupe(sourceFns ++ bytecode.functions ++ all.nativeFns.toList)
      signatureStructs <- structSyms(entryFn :: depFns).flatTraverse { sym =>
        classTable.get(sym.fqn.mkString(".")) match {
          case Some(elem) => JavaTyper.lowerStruct(elem, all.outerRefs.toSet).map(List(_))
          case None       => List.empty[p.StructDef].success
        }
      }
      allocatedStructs <- (all.witnessed.toList ++ all.dispatchClasses.toList).distinct.traverse { elem =>
        JavaTyper.lowerStruct(elem, all.outerRefs.toSet)
      }
      structs  <- ClassLayouts.merge((signatureStructs ++ allocatedStructs).distinct, bytecode.structs)
      dispatch <- soleTargets(all.dispatch)
      tags       = Devirtualise.tagsOf(dispatch.values.flatten.map(_.cls))
      candidates = Devirtualise.candidatesOf(dispatch, tags)
    } yield Region(
      p.Program(Some(entryFn), depFns, structs.distinct),
      captures,
      tags.map((cls, tag) => cls.fqn.mkString(".") -> tag),
      candidates,
      all.owners.view.mapValues(_.toList).toMap,
      all.outerRefs.toSet
    )
  }

  def isArrayOfArrays(m: TypeMirror): Boolean = m match {
    case a: ArrayType => a.getKind == TypeKind.ARRAY && a.getComponentType.getKind == TypeKind.ARRAY
    case _            => false
  }
}
