package polyregion.bytecode

import net.bytebuddy.description.method.MethodDescription
import net.bytebuddy.description.modifier.{TypeManifestation, Visibility}
import net.bytebuddy.implementation.Implementation
import net.bytebuddy.implementation.bytecode.ByteCodeAppender
import net.bytebuddy.jar.asm.{MethodVisitor, Opcodes}
import net.bytebuddy.matcher.ElementMatchers
import net.bytebuddy.{ByteBuddy, ClassFileVersion}
import net.bytebuddy.dynamic.scaffold.subclass.ConstructorStrategy
import polyregion.ast.ScalarTypes
import polyregion.jvm.marshal.{Codecs, GeneratedCodec, Marshal, TypeLayout}
import polyregion.jvm.marshal.TypeLayout.Kind

import java.nio.ByteBuffer

object CodecEmitter {

  case class HostField(
      owner: String,
      name: String,
      descriptor: String,
      reachable: Boolean,
      readOnly: Boolean,
      accessor: String = "",
      mutator: String = ""
  )

  @SuppressWarnings(Array("scalafix:MutableExposure.exposed-mutable"))
  case class Emitted(fqcn: String, bytes: Array[Byte])

  private class Body(stack: Int)(emit: MethodVisitor => Unit) extends ByteCodeAppender {
    override def apply(
        mv: MethodVisitor,
        ctx: Implementation.Context,
        method: MethodDescription
    ): ByteCodeAppender.Size = {
      emit(mv)
      ByteCodeAppender.Size(stack, FirstFreeLocal + 1)
    }
  }

  // the host object goes in the slot after `this` and the arguments of write and read, which share a signature
  private val FirstFreeLocal = 1 + classOf[GeneratedCodec].getMethods.find(_.getName == "write").get.getParameterCount

  private def internal(name: String): String = name.replace('.', '/')

  private def desc(cls: Class[?]): String = cls.descriptorString

  private val Codec      = internal(classOf[GeneratedCodec].getName)
  private val Buf        = internal(classOf[ByteBuffer].getName)
  private val BufDesc    = desc(classOf[ByteBuffer])
  private val MarshalD   = desc(classOf[Marshal])
  private val ObjectD    = desc(classOf[Object])
  private val LayoutD    = desc(classOf[TypeLayout])
  private val CodecsD    = desc(classOf[Codecs])
  private val CodecsI    = internal(classOf[Codecs].getName)
  private val MarshalI   = internal(classOf[Marshal].getName)
  private val PutArray   = s"($MarshalD$ObjectD${BufDesc}II)V"
  private val PutStruct  = s"($MarshalD$ObjectD$ObjectD${BufDesc}II)V"
  private val ReadStruct = s"($MarshalD$ObjectD${BufDesc}II)V"
  private val StringD    = "Ljava/lang/String;"
  private val ConstructD = s"($MarshalD$StringD${BufDesc}I)$ObjectD"

  private case class Access(put: String, get: String, getDesc: String)

  private val ByteAccess = Access("put", "get", "B")

  // a boolean travels as a byte
  private val Accesses: Map[Char, Access] = ScalarTypes.JvmPrims.map { prim =>
    prim.code -> (prim.name match {
      case "boolean" | "byte" => ByteAccess
      case name               => Access(s"put${name.capitalize}", s"get${name.capitalize}", prim.code.toString)
    })
  }.toMap

  private def fieldIssue(f: TypeLayout.Field, h: Option[HostField]): Option[String] =
    if (!h.exists(x => x.accessor.nonEmpty || x.reachable))
      Some("no public field or accessor")
    else {
      val typed = h.exists { host =>
        f.kind match {
          case Kind.PRIM =>
            host.descriptor.length == 1 && Accesses.contains(host.descriptor.head) &&
            f.descriptor == host.descriptor
          case Kind.ARRAY =>
            host.descriptor.startsWith("[") && (f.descriptor.isEmpty || f.descriptor == host.descriptor)
          case Kind.STRUCT =>
            host.descriptor.startsWith("L") && (f.descriptor.isEmpty || f.descriptor == host.descriptor)
        }
      }
      if (!typed) Some("no public field or accessor of a matching type")
      else if (!f.readOnly && !h.exists(x => x.mutator.nonEmpty || x.reachable))
        Some("no public setter or writable field for a field the kernel changes")
      else None
    }

  def ungeneratable(
      layout: TypeLayout,
      host: Map[String, HostField],
      hostPublic: Boolean = true
  ): List[String] =
    if (!hostPublic) List("host class is not public")
    else layout.fields.toList.flatMap(f => fieldIssue(f, host.get(f.name)).map(f.name + ": " + _))

  private def generatable(layout: TypeLayout, host: Map[String, HostField], hostPublic: Boolean): Boolean =
    ungeneratable(layout, host, hostPublic).isEmpty

  private def loadValue(mv: MethodVisitor, h: HostField): Unit = {
    mv.visitVarInsn(Opcodes.ALOAD, FirstFreeLocal)
    if (h.accessor.nonEmpty)
      mv.visitMethodInsn(Opcodes.INVOKEVIRTUAL, internal(h.owner), h.accessor, s"()${h.descriptor}", false)
    else mv.visitFieldInsn(Opcodes.GETFIELD, internal(h.owner), h.name, h.descriptor)
  }

  private def storeValue(mv: MethodVisitor, h: HostField)(load: MethodVisitor => Unit): Unit = {
    mv.visitVarInsn(Opcodes.ALOAD, FirstFreeLocal)
    load(mv)
    if (h.mutator.nonEmpty)
      mv.visitMethodInsn(Opcodes.INVOKEVIRTUAL, internal(h.owner), h.mutator, s"(${h.descriptor})V", false)
    else mv.visitFieldInsn(Opcodes.PUTFIELD, internal(h.owner), h.name, h.descriptor)
  }

  // Only public members of public host classes can be reached from a codec defined by another loader.
  def emit(
      fqcn: String,
      layout: TypeLayout,
      host: Map[String, HostField],
      constructors: List[List[String]] = Nil,
      hostPublic: Boolean = true,
      sourceFile: String = ""
  ): Option[Emitted] =
    Option.when(layout.className.nonEmpty && generatable(layout, host, hostPublic)) {
      val hostInternal = internal(layout.className)
      val self         = internal(fqcn)
      def offset(mv: MethodVisitor, at: Int, i: Int): Unit = {
        mv.visitVarInsn(Opcodes.ILOAD, at)
        mv.visitVarInsn(Opcodes.ALOAD, 0)
        mv.visitFieldInsn(Opcodes.GETFIELD, self, "offsets", "[I")
        mv.visitLdcInsn(i)
        mv.visitInsn(Opcodes.IALOAD)
        mv.visitInsn(Opcodes.IADD)
      }
      def readPrim(mv: MethodVisitor, descriptor: String, bufLocal: Int, base: Int, i: Int): Unit = {
        mv.visitVarInsn(Opcodes.ALOAD, bufLocal)
        offset(mv, base, i)
        if (descriptor == "Z") mv.visitMethodInsn(Opcodes.INVOKESTATIC, Codec, "getBool", s"(${BufDesc}I)Z", false)
        else {
          val a = Accesses(descriptor.head)
          mv.visitMethodInsn(Opcodes.INVOKEVIRTUAL, Buf, a.get, s"(I)${a.getDesc}", false)
        }
      }
      def callSelf(
          mv: MethodVisitor,
          name: String,
          desc: String,
          i: Int,
          root: Boolean,
          value: Option[HostField]
      ): Unit = {
        mv.visitVarInsn(Opcodes.ALOAD, 0)
        mv.visitVarInsn(Opcodes.ALOAD, 1)
        if (root) mv.visitVarInsn(Opcodes.ALOAD, FirstFreeLocal)
        value.foreach(h => loadValue(mv, h))
        mv.visitVarInsn(Opcodes.ALOAD, 3)
        mv.visitVarInsn(Opcodes.ILOAD, 4)
        mv.visitLdcInsn(i)
        mv.visitMethodInsn(Opcodes.INVOKEVIRTUAL, self, name, desc, false)
      }
      val constructor = Body(3) { mv =>
        mv.visitVarInsn(Opcodes.ALOAD, 0)
        mv.visitVarInsn(Opcodes.ALOAD, 1)
        mv.visitLdcInsn(layout.name)
        mv.visitMethodInsn(
          Opcodes.INVOKEVIRTUAL,
          CodecsI,
          "layout",
          s"(Ljava/lang/String;)$LayoutD",
          false
        )
        mv.visitVarInsn(Opcodes.ALOAD, 1)
        mv.visitMethodInsn(Opcodes.INVOKESPECIAL, Codec, "<init>", s"($LayoutD$CodecsD)V", false)
        mv.visitInsn(Opcodes.RETURN)
      }
      val write = Body(8) { mv =>
        mv.visitVarInsn(Opcodes.ALOAD, 2)
        mv.visitTypeInsn(Opcodes.CHECKCAST, hostInternal)
        mv.visitVarInsn(Opcodes.ASTORE, FirstFreeLocal)
        layout.fields.zipWithIndex.foreach { (f, i) =>
          val h = host(f.name)
          f.kind match {
            case Kind.PRIM =>
              mv.visitVarInsn(Opcodes.ALOAD, 3)
              offset(mv, 4, i)
              loadValue(mv, h)
              val a = Accesses(h.descriptor.head)
              mv.visitMethodInsn(Opcodes.INVOKEVIRTUAL, Buf, a.put, s"(I${a.getDesc})$BufDesc", false)
              mv.visitInsn(Opcodes.POP)
            case Kind.ARRAY  => callSelf(mv, "putArray", PutArray, i, root = false, value = Some(h))
            case Kind.STRUCT => callSelf(mv, "putStruct", PutStruct, i, root = true, value = Some(h))
          }
        }
        mv.visitVarInsn(Opcodes.ALOAD, 0)
        mv.visitVarInsn(Opcodes.ALOAD, FirstFreeLocal)
        mv.visitVarInsn(Opcodes.ALOAD, 3)
        mv.visitVarInsn(Opcodes.ILOAD, 4)
        mv.visitMethodInsn(Opcodes.INVOKEVIRTUAL, self, "putTag", s"($ObjectD${BufDesc}I)V", false)
        mv.visitInsn(Opcodes.RETURN)
      }
      val read = Body(8) { mv =>
        mv.visitVarInsn(Opcodes.ALOAD, 2)
        mv.visitTypeInsn(Opcodes.CHECKCAST, hostInternal)
        mv.visitVarInsn(Opcodes.ASTORE, FirstFreeLocal)
        layout.fields.zipWithIndex.foreach { (f, i) =>
          val h = host(f.name)
          f.kind match {
            case Kind.PRIM if !f.readOnly =>
              storeValue(mv, h)(readPrim(_, h.descriptor, 3, 4, i))
            case Kind.STRUCT => callSelf(mv, "readStruct", ReadStruct, i, root = true, value = None)
            case _           =>
          }
        }
        mv.visitInsn(Opcodes.RETURN)
      }
      val ctor = constructors.find { params =>
        params.size == layout.fields.length && params.zip(layout.fields).forall { (param, f) =>
          param == f.descriptor ||
          (f.kind == Kind.STRUCT && param.startsWith("L")) ||
          (f.kind == Kind.ARRAY && param.startsWith("["))
        }
      }
      val construct = ctor.map { params =>
        Body(20) { mv =>
          mv.visitTypeInsn(Opcodes.NEW, hostInternal)
          mv.visitInsn(Opcodes.DUP)
          params.zip(layout.fields).zipWithIndex.foreach { case ((param, f), i) =>
            f.kind match {
              case Kind.PRIM => readPrim(mv, f.descriptor, 2, 3, i)
              case Kind.STRUCT =>
                mv.visitVarInsn(Opcodes.ALOAD, 1)
                mv.visitMethodInsn(
                  Opcodes.INVOKEVIRTUAL,
                  MarshalI,
                  "codecs",
                  s"()$CodecsD",
                  false
                )
                mv.visitVarInsn(Opcodes.ALOAD, 1)
                mv.visitLdcInsn(f.element)
                mv.visitVarInsn(Opcodes.ALOAD, 2)
                offset(mv, 3, i)
                mv.visitMethodInsn(
                  Opcodes.INVOKEVIRTUAL,
                  CodecsI,
                  "construct",
                  ConstructD,
                  false
                )
                mv.visitTypeInsn(Opcodes.CHECKCAST, param.stripPrefix("L").stripSuffix(";"))
              case Kind.ARRAY => mv.visitInsn(Opcodes.ACONST_NULL)
            }
          }
          mv.visitMethodInsn(Opcodes.INVOKESPECIAL, hostInternal, "<init>", s"(${params.mkString})V", false)
          mv.visitInsn(Opcodes.ARETURN)
        }
      }
      val named = ByteBuddy(ClassFileVersion.JAVA_V8)
        .subclass(classOf[GeneratedCodec], ConstructorStrategy.Default.NO_CONSTRUCTORS)
        .name(fqcn)
        .modifiers(Visibility.PUBLIC, TypeManifestation.FINAL)
      val base =
        (if (sourceFile.isEmpty) named else named.visit(SourceFileAttribute(sourceFile)))
          .defineConstructor(Visibility.PUBLIC)
          .withParameters(classOf[Codecs])
          .intercept(Implementation.Simple(constructor))
          .method(ElementMatchers.named("write"))
          .intercept(Implementation.Simple(write))
          .method(ElementMatchers.named("read"))
          .intercept(Implementation.Simple(read))
      val withConstruct =
        construct.fold(base)(c => base.method(ElementMatchers.named("construct")).intercept(Implementation.Simple(c)))
      val bytes = withConstruct.make().getBytes
      Emitted(fqcn, bytes)
    }
}
