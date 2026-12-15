package polyregion.bytecode

import net.bytebuddy.asm.AsmVisitorWrapper
import net.bytebuddy.description.`type`.TypeDescription
import net.bytebuddy.description.field.{FieldDescription, FieldList}
import net.bytebuddy.description.method.MethodList
import net.bytebuddy.implementation.Implementation
import net.bytebuddy.jar.asm.{ClassVisitor, Opcodes}
import net.bytebuddy.pool.TypePool

// records the .java file a generated class came from, so zinc can attribute it to a source
class SourceFileAttribute(name: String) extends AsmVisitorWrapper {
  override def mergeWriter(flags: Int): Int = flags
  override def mergeReader(flags: Int): Int = flags
  override def wrap(
      instrumentedType: TypeDescription,
      classVisitor: ClassVisitor,
      implementationContext: Implementation.Context,
      typePool: TypePool,
      fields: FieldList[FieldDescription.InDefinedShape],
      methods: MethodList[?],
      writerFlags: Int,
      readerFlags: Int
  ): ClassVisitor = SourceVisitor(classVisitor)

  private class SourceVisitor(next: ClassVisitor) extends ClassVisitor(Opcodes.ASM9, next) {
    @SuppressWarnings(Array("scalafix:DisableSyntax.null"))
    override def visit(
        version: Int,
        access: Int,
        className: String,
        signature: String,
        superName: String,
        interfaces: Array[String]
    ): Unit = {
      super.visit(version, access, className, signature, superName, interfaces)
      // bytebuddy never calls visitSource itself, so inject the attribute right after the header
      super.visitSource(name, null)
    }
  }
}
