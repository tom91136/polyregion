package polyregion.stream

import polyregion.ast.*
import polyregion.bytecode.{BytecodeResolver, MethodRef, Vineflower}
import polyregion.javalang.Ops
import polyregion.launch.CompileOptions
import polyregion.launch.LoweredCallable.Mode

object KernelOps {

  private val Owner = classOf[Ops].getName

  private val bytesOf: BytecodeResolver.ClassBytes = BytecodeResolver.classes(classOf[Ops].getClassLoader)

  private def methodOf(name: String): Result[MethodRef] =
    for {
      bytes       <- bytesOf(Owner).failIfEmpty(s"No class file for `$Owner`")
      descriptors <- Vineflower.staticDescriptors(bytes, name)
      descriptor  <- descriptors.failIfNotSingleton(s"`$Owner.$name` has ${descriptors.size} static overloads")
    } yield MethodRef(Owner, name, descriptor)

  def function(options: CompileOptions, name: String): Result[StaticMethods.Callable] =
    methodOf(name).flatMap(StaticMethods.lower(_, bytesOf, options, s"op_$name", Mode.Function, 0))

  def argument(options: CompileOptions, name: String, entryName: String): Result[StaticMethods.Callable] =
    methodOf(name).flatMap(StaticMethods.lower(_, bytesOf, options, s"${entryName}_forward$name", Mode.Callable, 0))
}
