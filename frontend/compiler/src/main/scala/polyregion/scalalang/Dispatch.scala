package polyregion.scalalang

import polyregion.ast.pass.Devirtualise
import polyregion.ast.PolyAST as p

import scala.util.Try

object Dispatch {

  case class VirtualCall(method: p.Sym, receivers: Set[p.Sym], targets: List[Devirtualise.DispatchTarget])

  def sealedDescendants(using q: Quoted)(sym: q.Symbol): List[q.Symbol] =
    Try(sym.children).getOrElse(Nil).flatMap(c => c :: sealedDescendants(c))

  def compilationUnit(using q: Quoted): List[q.Symbol] = {
    val source   = Try(q.Position.ofMacroExpansion.sourceFile.path).toOption
    val top      = Retyper.ownersList(q.Symbol.spliceOwner).find(o => o.isClassDef && o.maybeOwner.isPackageDef)
    val inSource = (s: q.Symbol) => s.pos.map(_.sourceFile.path).zip(source).exists(_ == _)
    val siblings = top.toList ++ top.toList.flatMap { t =>
      Try(t.maybeOwner.declarations)
        .getOrElse(Nil)
        .flatMap(s => List(s, s.moduleClass).filter(s => !s.isNoSymbol && s.isClassDef && inSource(s)))
    }
    siblings.distinct
      .flatMap { s =>
        Try(q.collectTree(s.tree) {
          case cd: q.ClassDef => cd.symbol :: Nil
          case _              => Nil
        }).getOrElse(Nil)
      }
      .distinct
      .filterNot(q.isInlinedAway)
  }

  // library code reaches its own abstract members through mirrors, so only user classes dispatch
  def isLibrary(using q: Quoted)(cls: q.Symbol): Boolean =
    cls.fullName.startsWith("scala.") || cls.fullName.startsWith("java.")

  def isGeneric(using q: Quoted)(cls: q.Symbol): Boolean =
    (cls #:: Retyper.ownersList(cls)).filter(_.isClassDef).exists(Retyper.clsTypeCtorNames(_).nonEmpty)

  // a sealed child is a class, an object, or a parameterless enum case, which stands for itself
  def candidateOf(using q: Quoted)(c: q.Symbol): Option[q.Symbol] =
    if (c.isClassDef || Retyper.isEnumCase(c)) Some(c)
    else Option.when(c.isTerm && c.flags.is(q.Flags.Module))(c.moduleClass).filterNot(_.isNoSymbol)

  def baseClassesOf(using q: Quoted)(c: q.Symbol): List[q.Symbol] =
    Try(if (Retyper.isEnumCase(c)) c.termRef.widen.baseClasses else c.typeRef.baseClasses).getOrElse(Nil)

  def namesOf(using q: Quoted)(c: q.Symbol): List[p.Sym] =
    (Retyper.structName0(c) :: baseClassesOf(c).map(Retyper.structName0(_))).distinct

  // the anonymous class behind the parameterless cases of an enum is replaced by the cases themselves
  private def isEnumValueClass(using q: Quoted)(c: q.Symbol): Boolean =
    baseClassesOf(c).exists(_.fullName == "scala.runtime.EnumValue")

  private def isConcrete(using q: Quoted)(c: q.Symbol): Boolean =
    Retyper.isEnumCase(c) ||
      (c.isClassDef && !c.flags.is(q.Flags.Abstract) && !c.flags.is(q.Flags.Trait) && !isEnumValueClass(c))

  private def subtype(using q: Quoted)(c: q.Symbol, owner: q.Symbol): Boolean = baseClassesOf(c).contains(owner)

  private def implementation(using q: Quoted)(method: q.Symbol, cls: q.Symbol): Option[q.Symbol] =
    baseClassesOf(cls).view.flatMap { base =>
      Some(method.overridingSymbol(base))
        .filter(s => !s.isNoSymbol && s.isDefDef && s.maybeOwner == base && !s.flags.is(q.Flags.Deferred))
        .orElse(
          Option.when(base == method.maybeOwner && method.isDefDef && !method.flags.is(q.Flags.Deferred))(method)
        )
    }.headOption

  private def universe(using q: Quoted)(root: q.Symbol, known: List[q.Symbol]): List[q.Symbol] =
    (sealedDescendants(root) ::: known).flatMap(candidateOf(_)).distinct.filter(c => isConcrete(c) && subtype(c, root))

  def concreteBelow(using q: Quoted)(root: q.Symbol, known: List[q.Symbol]): List[q.Symbol] =
    universe(root, known).sortBy(_.fullName)

  def classesOf(using q: Quoted)(method: q.Symbol, known: List[q.Symbol]): List[(q.Symbol, q.Symbol)] =
    universe(method.maybeOwner, known).view
      .flatMap(c => implementation(method, c).map(c -> _))
      .toList
      .sortBy(_._1.fullName)

  def isVirtual(using q: Quoted)(method: q.Symbol, candidates: List[(q.Symbol, q.Symbol)]): Boolean = {
    val ownerFlags = method.maybeOwner.flags
    candidates.nonEmpty && method.isDefDef && !method.flags.is(q.Flags.Private) && !method.flags.is(q.Flags.Final) &&
    (ownerFlags.is(q.Flags.Trait) || ownerFlags.is(q.Flags.Abstract)) &&
    (method.flags.is(q.Flags.Deferred) || candidates.exists(_._2 != method))
  }

  def tagsOf(calls: List[VirtualCall]): Map[p.Sym, Int] =
    Devirtualise.tagsOf(calls.flatMap(_.targets.map(_.cls)))

  def table(calls: List[VirtualCall], tags: Map[p.Sym, Int]): Map[p.Sym, List[Devirtualise.Candidate]] =
    Devirtualise.candidatesOf(calls.map(c => c.method -> c.targets).toMap, tags)

  def isRoot(sdef: p.StructDef, tags: Map[p.Sym, Int]): Boolean =
    !tags.contains(sdef.name) && sdef.members.exists(_.symbol == p.Conventions.DispatchTag)

  def candidateReprs(using q: Quoted)(root: q.TypeRepr, tags: Map[p.Sym, Int]): List[(p.Sym, q.TypeRepr)] = {
    val owner = root.widenTermRefByName.typeSymbol
    universe(owner, compilationUnit)
      .filter(_.isClassDef)
      .map { c =>
        val tpe = c.typeRef
        (Retyper.structName0(c), tpe, Try(tpe.baseClasses.size).getOrElse(0))
      }
      .filter((name, _, _) => tags.contains(name))
      .sortBy((name, _, depth) => (-depth, tags(name)))
      .map((name, tpe, _) => name -> tpe)
  }

  def tagMetadata(tags: Map[p.Sym, Int]): List[p.MetaEntry] =
    tags.toList.sortBy(_._2).map((cls, tag) => p.MetaEntry(p.Conventions.DispatchTagMeta + cls.fqcn, tag.toString))

  def tagsFrom(program: p.Program): Map[p.Sym, Int] =
    program.metadata.collect {
      case p.MetaEntry(key, value) if key.startsWith(p.Conventions.DispatchTagMeta) =>
        p.Sym(key.stripPrefix(p.Conventions.DispatchTagMeta)) -> value.toInt
    }.toMap

  def decorate(defs: List[p.StructDef], calls: List[VirtualCall], tags: Map[p.Sym, Int]): List[p.StructDef] =
    Devirtualise.decorate(
      defs,
      calls
        .flatMap { call =>
          val classes = call.targets.map(_.cls)
          call.receivers.map(_ -> classes)
        }
        .groupMap(_._1)(_._2)
        .view
        .mapValues(_.flatten.distinct)
        .toMap,
      tags
    )
}
