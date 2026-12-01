package polyregion.javalang

import net.bytebuddy.jar.asm.{ClassReader, ClassVisitor, ClassWriter, Label, MethodVisitor, Opcodes}
import polyregion.ast.Interpreter

import scala.util.Using

object Steps {
  val Budget = 1L << 20

  private var left = Long.MaxValue

  def tick(): Unit = {
    left -= 1
    if (left < 0) throw Interpreter.StepsExhausted()
  }

  def within[A](budget: Long)(f: => A): A = {
    left = budget
    try {
      val a = f
      if (left < 0) throw Interpreter.StepsExhausted()
      a
    } finally left = Long.MaxValue
  }
}

object MeteredClassLoader extends ClassLoader(ClassLoader.getPlatformClassLoader) {

  private val host    = getClass.getClassLoader
  private val counter = "polyregion.javalang.Steps"

  override protected def findClass(name: String): Class[?] =
    if (name == counter) host.loadClass(name)
    else {
      val file = s"${name.replace('.', '/')}.class"
      val bytes = Option(host.getResourceAsStream(file))
        .map(Using.resource(_)(_.readAllBytes()))
        .getOrElse(throw ClassNotFoundException(name))
      val metered = meter(bytes)
      defineClass(name, metered, 0, metered.length)
    }

  private def meter(bytes: Array[Byte]): Array[Byte] = {
    val writer = ClassWriter(0)
    val visitor = new ClassVisitor(Opcodes.ASM9, writer) {
      override def visitMethod(a: Int, n: String, d: String, s: String, e: Array[String]): MethodVisitor =
        new MethodVisitor(Opcodes.ASM9, super.visitMethod(a, n, d, s, e)) {
          private def tick(): Unit =
            super.visitMethodInsn(Opcodes.INVOKESTATIC, counter.replace('.', '/'), "tick", "()V", false)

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
    ClassReader(bytes).accept(visitor, 0)
    writer.toByteArray
  }
}
