package polyregion.javalang

import net.bytebuddy.jar.asm.{ClassReader, ClassVisitor, ClassWriter, Label, MethodVisitor, Opcodes}

import scala.util.Using

object MeteredClassLoader extends ClassLoader(ClassLoader.getPlatformClassLoader) {

  private val host    = getClass.getClassLoader
  private val Counter = "polyregion.javalang.Steps"

  override protected def findClass(name: String): Class[?] =
    if (name == Counter) host.loadClass(name)
    else {
      val file = BytecodeResolver.classFile(name)
      val bytes = Option(host.getResourceAsStream(file))
        .map(Using.resource(_)(_.readAllBytes()))
        .getOrElse(throw ClassNotFoundException(name))
      val metered = meter(bytes)
      defineClass(name, metered, 0, metered.length)
    }

  private def meter(bytes: Array[Byte]): Array[Byte] = {
    val writer = ClassWriter(0)
    ClassReader(bytes).accept(MeterVisitor(writer), 0)
    writer.toByteArray
  }

  private class MeterVisitor(writer: ClassWriter) extends ClassVisitor(Opcodes.ASM9, writer) {
    override def visitMethod(a: Int, n: String, d: String, s: String, e: Array[String]): MethodVisitor =
      TickingMethodVisitor(super.visitMethod(a, n, d, s, e))
  }

  private class TickingMethodVisitor(delegate: MethodVisitor) extends MethodVisitor(Opcodes.ASM9, delegate) {
    private def tick(): Unit =
      super.visitMethodInsn(Opcodes.INVOKESTATIC, Counter.replace('.', '/'), "tick", "()V", false)

    override def visitCode(): Unit = {
      super.visitCode()
      tick()
    }

    override def visitJumpInsn(opcode: Int, target: Label): Unit = {
      tick()
      super.visitJumpInsn(opcode, target)
    }

    override def visitTableSwitchInsn(min: Int, max: Int, default: Label, targets: Label*): Unit = {
      tick()
      super.visitTableSwitchInsn(min, max, default, targets*)
    }

    override def visitLookupSwitchInsn(default: Label, keys: Array[Int], targets: Array[Label]): Unit = {
      tick()
      super.visitLookupSwitchInsn(default, keys, targets)
    }
  }
}
