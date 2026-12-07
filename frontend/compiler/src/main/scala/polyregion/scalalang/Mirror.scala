package polyregion.scalalang

import cats.syntax.all.*
import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.MsgPack.Codec.given
import polyregion.ast.Traversal.*

import scala.annotation.tailrec
import scala.quoted.*

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
class MirrorWitness[A, B]

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
case class MirrorTables(
    functions: Map[p.Signature, (p.Function, Set[p.StructDef])],
    structDefs: Map[p.Sym, p.StructDef]
)

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
trait MirrorHost {

  def deriveSignature(using q: Quoted)(f: q.DefDef): Result[p.Signature]

  def compileFn(using
      q: Quoted
  )(
      sink: Log,
      f: q.DefDef,
      scope: Map[q.Symbol, p.Expr],
      intrinsify: Boolean
  ): Result[(p.Function, q.Dependencies)]

  def compileAndReplaceStructDependencies(using
      q: Quoted
  )(
      sink: Log,
      fn: p.Function,
      deps: q.Dependencies
  )(clsLut: Map[p.Sym, p.StructDef]): Result[(p.Function, q.FnWitnesses, Set[p.StructDef], Set[q.Symbol])]
}

object Mirror {
  import Env.debug

  inline def apply[A, B]: MirrorWitness[A, B] = MirrorWitness()

  private final val TopRefs =
    Set("scala.Any", classOf[java.lang.Object].getName) // classOf[Any].getName gives "java.lang.Object"

  private inline def simplifyTpe(using q: Quoted)(t: q.TypeRepr) = t.dealias.simplified.widenTermRefByName

  def derivePackedTypeMirrors[T <: Tuple](host: MirrorHost)(using Q: Quotes)(using Type[T]): Expr[List[p.Mirror]] = {
    implicit val q = Quoted(Q)

    @tailrec def collectWitnesses[T <: Tuple: Type](
        xs: List[(q.TypeRepr, q.TypeRepr)] = Nil
    ): List[(q.TypeRepr, q.TypeRepr)] =
      Type.of[T] match {
        case '[EmptyTuple]   => xs
        case '[(s, m) *: ts] => collectWitnesses[ts]((q.TypeRepr.of[s], q.TypeRepr.of[m]) :: xs)
      }

    val witnesses = collectWitnesses[T]().map((a, b) => (simplifyTpe(a), simplifyTpe(b)))

    given RenderedLog = RenderedLog("Derive packed mirrors")
    (for {
      typeLUT <- witnesses.traverse { (s, m) =>
        for {
          (_ -> st, _) <- Retyper.typer0(s)
          (_ -> mt, _) <- Retyper.typer0(m)
          st <- st match {
            case p.Type.Struct(sym, _) =>
              debug(s"???> Go $sym ==  ${m.show}")
              sym.success
            case bad => s"source class ${s.show} (mirror is ${m.show}) is not a class type, got repr: ${bad.repr}".fail
          }
          mt <- mt match {
            case p.Type.Struct(sym, _) => sym.success
            case bad => s"mirror class ${m.show} (source is ${s.show}) is not a class type, got repr: ${bad.repr}".fail
          }
        } yield mt -> st
      }
      mirrorToSourceTable = typeLUT.toMap
      data <- witnesses.zip(typeLUT).traverse { case ((s, m), (mSym, sSym)) =>
        derivePackedMirrorsImpl(host)(s, m)(mirrorToSourceTable + (mSym -> sSym))
      }
    } yield data) match {
      case Left(e)                   => throw e
      case Right(xs: List[p.Mirror]) =>
        // XXX JVM bytecode limit is 64k per method, make sure we're under that by using 1k per constant,
        // we also generate lazy vals (could be defs if this becomes a problem) which transforms to a separate synthetic method.
        val packs = MsgPack.encode(xs).grouped(1024).toList
        debug(s"packs = ${packs.size}")
        type PickleType = Array[Byte]
        val (vals, refs) = packs.zipWithIndex.map { (pack, i) =>
          val symbol =
            q.Symbol.newVal(q.Symbol.spliceOwner, s"pack$i", q.TypeRepr.of[PickleType], q.Flags.Lazy, q.Symbol.noSymbol)
          (
            q.ValDef(symbol, Some(Expr(pack).asTerm)),
            q.Ref(symbol).asExprOf[PickleType]
          )
        }.unzip
        val decodeExpr = '{
          import polyregion.ast.MsgPack.Codec.given
          val data = Array.concat[Byte](${ Varargs(refs) }*)
          MsgPack.decode[List[p.Mirror]](data).fold(throw _, x => x)
        }
        q.Block(vals, decodeExpr.asTerm).asExprOf[List[p.Mirror]]
    }
  }

  private def extractMethodTypes(using q: Quoted) //
  (clsTpe: q.TypeRepr): Result[(q.Symbol, List[(q.Symbol, q.DefDef)])] =
    clsTpe.classSymbol.failIfEmpty(s"No class symbol for $clsTpe").flatMap { sym =>
      val methodMembers = sym.methodMembers
      debug(s"$sym $methodMembers")
      methodMembers
        .filter { m =>
          val flags = m.flags
          flags.is(q.Flags.Method) && !(
            flags.is(q.Flags.Private) || flags.is(q.Flags.Protected) || flags.is(q.Flags.Synthetic)
          ) && !TopRefs.contains(m.owner.fullName)
        }
        .traverseFilter { s =>
          s.tree match {
            case d: q.DefDef => Some(s -> d).success
            case _           => None.success
          }
        }
        .map(sym -> _)
    }

  private def replaceTypes(mirrorToSourceTable: Map[p.Sym, p.Sym])(t: p.Type) = t match {
    case p.Type.Struct(sym, args) =>
      p.Type.Struct(mirrorToSourceTable.getOrElse(sym, sym), args) match {
        case p.Type.Struct(Symbols.ArrayMirror, x :: Nil) =>
          p.Type.Ptr(x, p.Type.Space.Global)
        case x => x
      }
    case x => x
  }

  private def mirrorMethod(host: MirrorHost)(using q: Quoted, sink: RenderedLog) //
  (sourceMethodSym: q.Symbol, mirrorMethodSym: q.Symbol)                         //
  (mirrorToSourceTable: Map[p.Sym, p.Sym]): Result[(p.Function, q.Dependencies)] = for {

    log <- sink.subLog(s"Mirror for $sourceMethodSym -> $mirrorMethodSym").success
    _ = debug(s"Do $sourceMethodSym -> $mirrorMethodSym")

    sourceSignature <- sourceMethodSym.tree match {
      case d: q.DefDef => host.deriveSignature(d)
      case unsupported => s"Unsupported source tree: ${unsupported.show} ".fail
    }
    _ = debug(s"SIG=${sourceSignature.repr}")

    mirrorMethods <- mirrorMethodSym.tree match {
      case d: q.DefDef =>
        debug(d.show)
        for {

          (fn, fnDeps) <- host.compileFn(log, d, Map.empty, intrinsify = true)

          rewrittenMirror =
            fn.copy(
              decl = fn.decl.copy(name = sourceSignature.name)
//              receiver = sourceSignature.receiver.map(p.Named("this", _)),
//              tpeVars = fn.tpeVars
//                        ++ fn.receiver.map(_.tpe).fold(Nil){
//                case p.Type.Struct(_, vars, _) => vars
//                case _ => Nil
//              }

            ).modifyAll[p.Type](_.mapNode(replaceTypes(mirrorToSourceTable)(_)))

//          _ = pprint.pprintln(rewrittenMirror)

//          rewrittenMirror2 = rewrittenMirror.copy(
//              body = rewrittenMirror.body.flatMap(_.mapTerm({
//
//                case s @ p.Expr.Select(Nil, p.Named("this", tpe))    if fn.receiver.exists(_.tpe == tpe) =>
//
//                  sourceSignature.receiver match {
//                    case Some(x) => p.Expr.Select(Nil, p.Named("this", x))
//                    case None    => ??? // replacement doesn't have a receiver!?
//                  }
//
//                case s @ p.Expr.Select(p.Named("this", tpe) :: xs, y)  => // if fn.receiver.exists(_.tpe == tpe) =>
//
////                  if fn.receiver.exists(_.tpe == tpe)
//
//
//                  // println(fn.receiver)
//                  // println(tpe)
//                  // if(sourceSignature.name.toString.contains("length"))
//                  //   ???
//
//                  sourceSignature.receiver match {
//                    case Some(x) => p.Expr.Select(p.Named("this", x) :: xs, y)
//                    case None    => ??? // replacement doesn't have a receiver!?
//                  }
//                case x =>                   x
//              }))
//            )

        } yield rewrittenMirror -> fnDeps

      case unsupported => s"Unsupported mirror tree: ${unsupported.show} ".fail
    }
  } yield mirrorMethods

  private def derivePackedMirrorsImpl(host: MirrorHost)(using q: Quoted, sink: RenderedLog) //
  (source: q.TypeRepr, mirror: q.TypeRepr)                                                  //
  (mirrorToSourceTable: Map[p.Sym, p.Sym]): Result[p.Mirror] = {

    val m = for {
      (sourceSym, sourceMethods) <- extractMethodTypes(source)
      (mirrorSym, mirrorMethods) <- extractMethodTypes(mirror)
      sourceFullName = sourceSym.fullName
      _ = debug(
        s">>## $sourceFullName(m=${sourceMethods.size})  -> ${mirrorSym.fullName}(m=${mirrorMethods.size}) "
      )
      mirrorStruct <- Retyper.structDef0(mirrorSym)
      sourceMethodTable = sourceMethods.groupBy(_._1.name)
      _                 = debug(s"Source Symbols:\n${sourceMethodTable.mkString("\n\t")}")
      mirroredMethods <- mirrorMethods.flatTraverse { case (reflectedSym, reflectedDef) =>
        val reflectedName = reflectedSym.name
        sourceMethodTable.get(reflectedName) match {
          case None => // Extra method on mirror, check that it's private.
            if (reflectedSym.flags.is(q.Flags.Private)) Nil.success
            else
              s"Method $reflectedSym from $mirrorSym does not exists in source ($sourceSym) and is not marked private".fail
          case Some(sources) => // We got matches with potential overloads, resolve them.
            for {
              sourceName <- sources
                .map(_._1.fullName)
                .distinct
                .failIfNotSingleton(
                  s"Expected all method name matching $reflectedName from $sourceSym to be the same"
                )
              reflectedSig <- host.deriveSignature(reflectedDef)
              // Map the mirrored method to use the source types first, otherwise we're comparing different classes entirely.
              reflectedSigWithSourceTpes = reflectedSig
                .copy(name = p.Sym(sourceName))
                .modifyAll[p.Type](_.mapNode(replaceTypes(mirrorToSourceTable)(_)))

              sourceSigs <- sources.traverse((sourceSym, sourceDef) =>
                host.deriveSignature(sourceDef).map(sourceSym -> _)
              )

              r <- {
                def matching(relaxed: Boolean) = sourceSigs.filter { case (_, sourceSig) =>
                  // FIXME Removing the receiver for now because it may be impossible to mirror a private type.
                  //  Doing this may make the overload resolution less accurate.
                  //  We also discard the generic types here, to handle cases like Seq[A] =:= SeqOp[A, CC[_], C]

                  // the relaxed pass ignores a result typed by a class type parameter or constructor, which erases to a variable or `Any`
                  val unresolvedRtn = sourceSig.rtn match {
                    case p.Type.Var(_, _)                                 => true
                    case p.Type.Struct(p.Sym("scala" :: "Any" :: Nil), _) => true
                    case _                                                => false
                  }
                  val expected =
                    if (relaxed && unresolvedRtn) sourceSig.copy(rtn = reflectedSigWithSourceTpes.rtn) else sourceSig
                  expected.copy(receiver = None, tpeVars = Nil) ==
                    reflectedSigWithSourceTpes.copy(receiver = None, tpeVars = Nil)
                }
                matching(relaxed = false) match {
                  case Nil => matching(relaxed = true)
                  case xs  => xs
                }
              } match {
                case sourceMirror :: Nil => // single match
                  mirrorMethod(host)(sourceMirror._1, reflectedSym)(mirrorToSourceTable).map((f, deps) =>
                    (f :: Nil, deps) :: Nil
                  )
                case Nil =>
                  val considered = sourceSigs.map("\t(no-match)=>" + _._2.repr).mkString("\n")

                  debug(sourceSigs.head._2.copy(receiver = None))
                  debug(reflectedSigWithSourceTpes.copy(receiver = None).copy(receiver = None))

                  (s"Overload resolution for $reflectedSym with resulted in no match, the following signatures were considered (mirror is the requirement):" +
                    s"\n\t(mirror)    ${reflectedSig.repr}" +
                    s"\n\t(reflected) ${reflectedSigWithSourceTpes.repr}" +
                    s"\n$considered" +
                    "\n == Available struct mappings == " +
                    s"\n${mirrorToSourceTable.map((m, s) => s"${m.repr} => ${s.repr}").mkString("\n")}").fail
                case xs =>
                  s"Overload resolution for $reflectedSym resulted in multiple matches (the program should not compile): $xs".fail
              }
            } yield r

        }
      }
      // We reject any mirror that require dependent functions as those would have to go through mirror substitution first,
      // thus making this process recursive, which is quite error prone in a macro context.
      // The workaround is to mark dependent functions as inline in the mirror.
      (functions, deps) = mirroredMethods.combineAll
      // _ <-
      //   if (deps.functions.nonEmpty)
      //     (s"${sourceSym.fullName} -> ${mirrorSym.fullName} contains call to dependent functions: ${deps.functions.map(_._1.symbol)}, " +
      //       s"this is not allowed and dependent methods should be marked inline to avoid this").fail
      //   else ().success
      // deps.classes
      // deps.modules
      _ = debug("Dependent Classes = " + deps.classes.keys.toList)
      _ = debug("Dependent Modules = " + deps.modules.keys.map(_.fullName).toList)

      // FIXME we're creating a dummy function so that the replacement works,
      //  shouldn't have to do this really.
      (_, _, dependentStructs, _) <-
        host.compileAndReplaceStructDependencies(
          sink,
          p.Function(
            p.FunctionDecl(
              p.Sym("_dummy_"),
              Nil,
              None,
              Nil,
              Nil,
              Nil,
              p.Type.Nothing,
              p.Function.Affinity.Offload
            ),
            Nil,
            p.Function.Visibility.Exported,
            p.Function.FpMode.Relaxed,
            convention = p.CallConvention.RegularCall
          ),
          deps
        )(Map.empty)

      _ = debug(sink.render(1).mkString("\n"))

      parents = source.baseClasses.map(c => p.Sym(c.fullName))

    } yield p.Mirror(
      source = p.Sym(sourceFullName),
      sourceParents = parents,
      structDef = mirrorStruct,
      functions = functions,
      dependencies = dependentStructs.toList
    )

    debug(">>>" + m)
    m
  }

}
