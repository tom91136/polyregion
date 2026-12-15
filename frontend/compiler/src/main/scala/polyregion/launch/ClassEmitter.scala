package polyregion.launch

import cats.syntax.all.*
import net.bytebuddy.description.method.MethodDescription
import net.bytebuddy.description.modifier.{FieldManifestation, Ownership, TypeManifestation, Visibility}
import net.bytebuddy.implementation.bytecode.ByteCodeAppender
import net.bytebuddy.implementation.{FieldAccessor, FixedValue, Implementation}
import net.bytebuddy.jar.asm.{MethodVisitor, Opcodes}
import net.bytebuddy.matcher.ElementMatchers
import net.bytebuddy.{ByteBuddy, ClassFileVersion}
import polyregion.ast.*
import polyregion.bytecode.{CodecEmitter, SourceFileAttribute}
import polyregion.javalang.{CompiledLaunch, LaunchDescriptor}

object ClassEmitter {

  @SuppressWarnings(Array("scalafix:MutableExposure.exposed-mutable"))
  case class Emitted(fqcn: String, bytes: Array[Byte], codecs: List[CodecEmitter.Emitted])

  // an array is no constant, so chunks go in as strings and join at class load
  private class BinaryInitialiser(fqcn: String, chunks: List[String]) extends ByteCodeAppender {
    override def apply(
        mv: MethodVisitor,
        ctx: Implementation.Context,
        method: MethodDescription
    ): ByteCodeAppender.Size = {
      mv.visitLdcInsn(chunks.size)
      mv.visitTypeInsn(Opcodes.ANEWARRAY, "java/lang/String")
      chunks.zipWithIndex.foreach { (chunk, i) =>
        mv.visitInsn(Opcodes.DUP)
        mv.visitLdcInsn(i)
        mv.visitLdcInsn(chunk)
        mv.visitInsn(Opcodes.AASTORE)
      }
      val isInterface = false
      mv.visitMethodInsn(
        Opcodes.INVOKESTATIC,
        "polyregion/jvm/Binary",
        "decode",
        "([Ljava/lang/String;)[B",
        isInterface
      )
      mv.visitFieldInsn(Opcodes.PUTSTATIC, fqcn.replace('.', '/'), "$BINARY$", "[B")
      ByteCodeAppender.Size(4, method.getStackSize)
    }
  }

  private def emit(
      fqcn: String,
      image: Array[Byte],
      descriptor: LaunchDescriptor,
      parent: Class[? <: CompiledLaunch],
      sourceFile: String
  ): Result[Array[Byte]] =
    Either.catchNonFatal {
      val chunks = polyregion.jvm.Binary.encode(image).toList
      // unpinned, ByteBuddy stamps the build JVM's class-file version
      val builder = ByteBuddy(ClassFileVersion.JAVA_V8)
        .subclass(parent)
        .name(fqcn)
        .modifiers(Visibility.PUBLIC, TypeManifestation.FINAL)
        .defineField("$BINARY$", classOf[Array[Byte]], Visibility.PUBLIC, Ownership.STATIC, FieldManifestation.FINAL)
        .initializer(BinaryInitialiser(fqcn, chunks))
        .method(ElementMatchers.named("binary"))
        .intercept(FieldAccessor.ofField("$BINARY$"))
        .method(ElementMatchers.named("descriptor"))
        .intercept(FixedValue.value(descriptor.encode))
      val visited = if (sourceFile.isEmpty) builder else builder.visit(SourceFileAttribute(sourceFile))
      visited.make().getBytes
    }

  def compile(a: Assembly, parent: Class[? <: CompiledLaunch]): Result[Emitted] =
    for {
      assembled <- Assembly.assemble(a)
      bytes     <- emit(a.fqcn, assembled.binary, assembled.descriptor, parent, a.sourceFile)
    } yield Emitted(a.fqcn, bytes, assembled.codecs)

  def unsupported(
      fqcn: String,
      reason: String,
      parent: Class[? <: CompiledLaunch],
      sourceFile: String
  ): Result[Emitted] =
    emit(fqcn, Array.emptyByteArray, LaunchDescriptor.unsupported(reason), parent, sourceFile)
      .map(Emitted(fqcn, _, Nil))
}
