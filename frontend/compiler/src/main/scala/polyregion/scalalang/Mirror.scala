package polyregion.scalalang

import cats.syntax.all.*
import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.MsgPack.Codec.given
import polyregion.ast.Traversal.*

import scala.annotation.tailrec
import scala.quoted.*

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
class MirrorWitness[A, B]

object Mirror {
  import Env.debug

  inline def apply[A, B]: MirrorWitness[A, B] = MirrorWitness()

  private final val TopRefs =
    Set("scala.Any", classOf[java.lang.Object].getName) // classOf[Any].getName gives "java.lang.Object"

  private inline def simplifyTpe(using q: Quoted)(t: q.TypeRepr) = t.dealias.simplified.widenTermRefByName

  def derivePackedTypeMirrors[T <: Tuple](using Q: Quotes)(using Type[T]): Expr[List[p.Mirror]] = {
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
      // a mirror class shared by several sources stands for the first one outside its own mirrors
      mirrorToSourceTable = typeLUT.distinctBy(_._1).toMap
      // members a mirror inherits from another mirror class act on this mirror's source
      derived <- witnesses.zip(typeLUT).traverse { case ((s, m), (mSym, sSym)) =>
        val inherited = m.baseClasses.map(Retyper.structName0(_)).filter(mirrorToSourceTable.contains)
        derivePackedMirrorsImpl(s, m)(mirrorToSourceTable ++ inherited.map(_ -> sSym) + (mSym -> sSym))
      }
      sourceNames = derived.flatMap(_._2).toMap
    } yield derived.map { (mirror, ownSourceNames) =>
      // a mirrored body calls other mirrored methods by the names call sites look them up with
      mirror.modifyAll[p.Type] {
        case p.Type.FnRef(name) => p.Type.FnRef(ownSourceNames.orElse(sourceNames).applyOrElse(name, identity[p.Sym]))
        case other              => other
      }
    }) match {
      case Left(e)                   => throw e
      case Right(xs: List[p.Mirror]) =>
        // XXX a JVM method holds at most 64k of bytecode, so the constants are 1k chunks with a lazy val each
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

  private def mirrorMethod(using q: Quoted, sink: RenderedLog) //
  (sourceMethodSym: q.Symbol, mirrorMethodSym: q.Symbol)       //
  (mirrorToSourceTable: Map[p.Sym, p.Sym]): Result[(p.Function, q.Dependencies)] = for {

    log <- sink.subLog(s"Mirror for $sourceMethodSym -> $mirrorMethodSym").success
    _ = debug(s"Do $sourceMethodSym -> $mirrorMethodSym")

    sourceSignature <- sourceMethodSym.tree match {
      case d: q.DefDef => Compiler.deriveSignature(d)
      case unsupported => s"Unsupported source tree: ${unsupported.show} ".fail
    }
    _ = debug(s"SIG=${sourceSignature.repr}")

    mirrorMethods <- mirrorMethodSym.tree match {
      case d: q.DefDef =>
        debug(d.show)
        for {

          (fn, fnDeps) <- Compiler.compileFn(log, d, Map.empty)

          rewrittenMirror =
            fn.copy(
              decl = fn.decl.copy(name = sourceSignature.name)
            ).modifyAll[p.Type](_.mapNode(replaceTypes(mirrorToSourceTable)(_)))

        } yield rewrittenMirror -> fnDeps

      case unsupported => s"Unsupported mirror tree: ${unsupported.show} ".fail
    }
  } yield mirrorMethods

  // a member inherited from a generic parent is typed by that parent's parameters, so read it as a member of `cls`,
  // and replace each class by its nearest mirrored ancestor as call sites do
  private def parameterTypes(using q: Quoted) //
  (cls: q.Symbol, method: q.DefDef)(mirrored: Set[p.Sym]): Result[List[p.Type]] = {
    val owner   = method.symbol.owner
    val formals = owner.primaryConstructor.paramSymss.flatten.filter(_.isTypeParam).map(p => owner.typeMember(p.name))
    val actuals = q.This(cls).tpe.baseType(owner).typeArgs
    (method.termParamss.flatMap(_.params.map(_.tpt.tpe)) :+ method.returnTpt.tpe).traverse { tpe =>
      Retyper.typer0(tpe.substituteTypes(formals, actuals)).map { case (_ -> t, classes) =>
        val nearest = classes.toList.flatMap { (sym, tpes) =>
          Compiler.hierarchyOf(sym).find(mirrored).toList.flatMap(name => tpes.map(_.name -> name))
        }.toMap
        t.mapNode {
          case p.Type.Struct(name, args) => p.Type.Struct(nearest.getOrElse(name, name), args)
          case other                     => other
        }
      }
    }
  }

  private def derivePackedMirrorsImpl(using q: Quoted, sink: RenderedLog) //
  (source: q.TypeRepr, mirror: q.TypeRepr)                                //
  (mirrorToSourceTable: Map[p.Sym, p.Sym]): Result[(p.Mirror, Map[p.Sym, p.Sym])] = {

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
      mirroredSources   = mirrorToSourceTable.values.toSet
      mirroredMethods <- mirrorMethods.flatTraverse { case (reflectedSym, reflectedDef) =>
        sourceMethodTable.get(reflectedSym.name) match {
          case None =>
            if (reflectedSym.flags.is(q.Flags.Private)) Nil.success
            else
              s"Method $reflectedSym from $mirrorSym does not exists in source ($sourceSym) and is not marked private".fail
          case Some(sources) =>
            for {
              required <- parameterTypes(mirrorSym, reflectedDef)(mirroredSources)
                .map(_.map(_.mapNode(replaceTypes(mirrorToSourceTable)(_))))
              candidates <- sources.traverse((sym, d) => parameterTypes(sourceSym, d)(mirroredSources).map(sym -> _))
              r <- candidates.filter(_._2 == required) match {
                case (sym, _) :: Nil =>
                  mirrorMethod(sym, reflectedSym)(mirrorToSourceTable).map((f, deps) =>
                    (f :: Nil, deps, List(p.Sym(reflectedSym.fullName) -> f.name)) :: Nil
                  )
                case Nil =>
                  def render(tpes: List[p.Type]) = tpes.map(_.repr).mkString("(", ", ", ")")
                  (s"Overload resolution for $reflectedSym resulted in no match, the following parameters and results were considered (mirror is the requirement):" +
                    s"\n\t(mirror)     ${render(required)}" +
                    candidates.map((sym, tpes) => s"\n\t(no-match)=> ${sym.fullName}${render(tpes)}").mkString +
                    "\n == Available struct mappings == " +
                    s"\n${mirrorToSourceTable.map((m, s) => s"${m.repr} => ${s.repr}").mkString("\n")}").fail
                case xs =>
                  s"Overload resolution for $reflectedSym resulted in multiple matches (the program should not compile): $xs".fail
              }
            } yield r
        }
      }
      privateMethods <- mirrorSym.declaredMethods
        .filter { m =>
          val flags = m.flags
          flags.is(q.Flags.Private) && !flags.is(q.Flags.Synthetic)
        }
        .traverse(m =>
          mirrorMethod(m, m)(mirrorToSourceTable).map((f, deps) => (f :: Nil, deps, List.empty[(p.Sym, p.Sym)]))
        )
      (functions, deps, sourceNames) = (mirroredMethods ::: privateMethods).combineAll
      _                              = debug("Dependent Classes = " + deps.classes.keys.toList)
      _                              = debug("Dependent Modules = " + deps.modules.keys.map(_.fullName).toList)

      // FIXME this function exists only to run the struct replacement
      (_, _, dependentStructs, _, _) <-
        Compiler.compileAndReplaceStructDependencies(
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

      mirror = p.Mirror(
        source = p.Sym(sourceFullName),
        sourceParents = parents,
        structDef = mirrorStruct,
        functions = functions,
        dependencies = dependentStructs.toList
      )
    } yield mirror -> sourceNames.toMap

    debug(">>>" + m)
    m
  }

}
