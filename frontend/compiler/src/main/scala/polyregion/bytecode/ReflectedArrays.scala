package polyregion.bytecode

import polyregion.ast.{PolyAST as p, ScalarTypes}

object ReflectedArrays {

  val Elements: Map[String, p.Type] = List(p.Type.IntS32, p.Type.IntS64, p.Type.Float32, p.Type.Float64)
    .flatMap(ScalarTypes.jvmPrimOf(_))
    .map(prim => s"polyregion.jvm.runtime.${prim.name.capitalize}HostArray" -> prim.tpe)
    .toMap

  val Getters: Set[String] = Set("get", "getInt", "getLong", "getFloat", "getDouble")

  val ElementTypes: Set[p.Type] = Elements.values.toSet

  def elementOf(className: String): Option[p.Type] = Elements.get(className)
}
