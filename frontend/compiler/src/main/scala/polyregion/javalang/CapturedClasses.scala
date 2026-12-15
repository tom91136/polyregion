package polyregion.javalang

import cats.syntax.all.*
import polyregion.ast.pass.Devirtualise
import polyregion.ast.{CodeGen, MsgPack, PolyAST as p, *}
import polyregion.bytecode.CodecEmitter
import polyregion.jvm.compiler as ct
import polyregion.jvm.marshal.TypeLayout
import polyregion.launch.LoweredCallable.EmittedCodecs
import polyregion.launch.{StructLayouts, TypeLayouts}

import javax.annotation.processing.ProcessingEnvironment
import javax.lang.model.element.{ElementKind, ExecutableElement, Modifier, TypeElement}
import scala.annotation.tailrec
import scala.jdk.CollectionConverters.*

object CapturedClasses {

  private val HostTarget = ct.Target.LLVM_HOST
  private val HostArch   = "native"

  // a class named only by a field never reaches a signature and would resolve to an opaque shell
  def withFieldStructs(
      program: p.Program,
      classTable: Map[String, TypeElement],
      outerRefs: Set[(String, String)]
  ): Result[p.Program] = {
    @tailrec
    def go(defs: List[p.StructDef]): Result[List[p.StructDef]] = {
      val seen    = defs.map(_.name).toSet
      val missing = defs.flatMap(_.members.map(_.tpe)).flatMap(JavaTyper.structSyms(_)).distinct.filterNot(seen)
      // a class missing from the table is out of this compilation's reach
      missing
        .flatMap(sym => classTable.get(sym.fqn.mkString(".")))
        .traverse(JavaTyper.lowerStruct(_, outerRefs)) match {
        case Right(Nil)   => defs.success
        case Right(added) => go(defs ++ added)
        case Left(error)  => Left(error)
      }
    }
    go(program.defs).map(defs => program.copy(defs = defs.distinct))
  }

  private case class Host(elem: TypeElement, binary: String, fqn: String)

  private def hostFieldsOf(env: ProcessingEnvironment, host: Host): Map[String, CodecEmitter.HostField] =
    JavaTyper
      .hostFieldElements(host.elem)
      .map { f =>
        val name = f.getSimpleName.toString
        name -> CodecEmitter.HostField(
          host.binary,
          name,
          JavaTyper.descriptorOf(env.getTypeUtils, env.getElementUtils, f.asType),
          !f.getModifiers.contains(Modifier.PRIVATE),
          f.getModifiers.contains(Modifier.FINAL)
        )
      }
      .toMap

  private def constructorDescriptors(env: ProcessingEnvironment, host: Host): List[List[String]] =
    host.elem.getEnclosedElements.asScala.toList.collect {
      case ctor: ExecutableElement if ctor.getKind == ElementKind.CONSTRUCTOR =>
        ctor.getParameters.asScala.toList.map(p =>
          JavaTyper.descriptorOf(env.getTypeUtils, env.getElementUtils, p.asType)
        )
    }

  // offsets come from the compiler so the host packs exactly what the kernel reads, keyed by binary name
  private def layoutsOf(
      prog: p.Program,
      hosts: Map[String, Host],
      tags: Map[String, Int],
      env: ProcessingEnvironment
  ): Result[List[TypeLayout]] =
    if (prog.defs.isEmpty) Nil.success
    else
      Either.catchNonFatal {
        import polyregion.ast.MsgPack.Codec.given
        val ast    = MsgPack.encode(CodeGen.structDefsVersioned(prog.defs))
        val laid   = StructLayouts.withCompiler(_.layoutOf(ast, ct.Options.of(HostTarget, HostArch)))
        val nameOf = (sym: p.Sym) => hosts.get(sym.repr).fold(sym.repr)(_.binary)
        val defs   = prog.defs.map(d => d.name.repr -> d).toMap
        laid.toList.flatMap { l =>
          defs.get(l.name).map { sdef =>
            val host   = hosts.get(l.name)
            val fields = host.fold(Map.empty[String, CodecEmitter.HostField])(hostFieldsOf(env, _))
            TypeLayouts.of(
              // synthesised storage has no Java field, the dispatch tag is found through the layout
              sdef = sdef.copy(members = Devirtualise.hostMembers(sdef)),
              layout = l,
              className = host.fold("")(_.binary),
              tag = host.fold(-1)(h => tags.getOrElse(h.fqn, -1)),
              nameOf = nameOf,
              descriptors = name => fields.get(name).fold("")(_.descriptor),
              readOnly = name => fields.get(name).exists(_.readOnly),
              readbackWritable = name =>
                sdef.members.exists {
                  case p.Named(n, p.Type.Ptr(_, _), _) => n == name
                  case _                               => false
                },
              needsCells = host.exists(h => JavaTyper.needsCells(h.elem))
            )
          }
        }
      }

  def codecsOf(
      sources: TreeRemapper.Sources,
      prog: p.Program,
      monoToPoly: Map[p.Sym, p.Sym],
      tags: Map[String, Int],
      owner: String
  ): Result[EmittedCodecs] = {
    import sources.{classTable, env}
    val hosts = prog.defs.flatMap { d =>
      val original = monoToPoly.getOrElse(d.name, d.name)
      val fqn      = original.fqn.mkString(".")
      classTable.get(fqn).map(e => d.name.repr -> Host(e, env.getElementUtils.getBinaryName(e).toString, fqn))
    }.toMap
    layoutsOf(prog, hosts, tags, env).map { layouts =>
      val codecs = layouts.zipWithIndex.flatMap { (layout, i) =>
        hosts.values.find(_.binary == layout.className).flatMap { host =>
          val pkg  = env.getElementUtils.getPackageOf(host.elem).getQualifiedName.toString
          val name = s"$owner$$Codec$$$i"
          CodecEmitter.emit(
            if (pkg.isEmpty) name else s"$pkg.$name",
            layout,
            hostFieldsOf(env, host),
            constructorDescriptors(env, host),
            sourceFile = sources.sourceFile
          )
        }
      }
      EmittedCodecs(layouts, codecs)
    }
  }
}
