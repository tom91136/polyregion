package polyregion.ast

import polyregion.ast.PolyAST as p

// `jvm`, `boxed` and `jni` are only set where the host spelling is canonical, so lookups through them stay unambiguous
object ScalarTypes {

  case class Row(
      tpe: p.Type,
      runtime: p.Enums.Type,
      bytes: Int,
      jvm: Option[Char],
      primitive: String,
      boxed: Option[String],
      jni: String
  )

  val Rows: List[Row] = List(
    Row(p.Type.Bool1, p.Enums.Type.Bool1, 1, Some('Z'), "boolean", Some("java.lang.Boolean"), "jboolean"),
    Row(p.Type.IntS8, p.Enums.Type.IntS8, 1, Some('B'), "byte", Some("java.lang.Byte"), "jbyte"),
    Row(p.Type.IntS16, p.Enums.Type.IntS16, 2, Some('S'), "short", Some("java.lang.Short"), "jshort"),
    Row(p.Type.IntS32, p.Enums.Type.IntS32, 4, Some('I'), "int", Some("java.lang.Integer"), "jint"),
    Row(p.Type.IntS64, p.Enums.Type.IntS64, 8, Some('J'), "long", Some("java.lang.Long"), "jlong"),
    Row(p.Type.IntU8, p.Enums.Type.IntU8, 1, None, "byte", None, "jbyte"),
    Row(p.Type.IntU16, p.Enums.Type.IntU16, 2, Some('C'), "char", Some("java.lang.Character"), "jchar"),
    Row(p.Type.IntU32, p.Enums.Type.IntU32, 4, None, "int", None, "jint"),
    Row(p.Type.IntU64, p.Enums.Type.IntU64, 8, None, "long", None, "jlong"),
    Row(p.Type.Float16, p.Enums.Type.Float16, 2, None, "short", None, "jshort"),
    Row(p.Type.Float32, p.Enums.Type.Float32, 4, Some('F'), "float", Some("java.lang.Float"), "jfloat"),
    Row(p.Type.Float64, p.Enums.Type.Float64, 8, Some('D'), "double", Some("java.lang.Double"), "jdouble")
  )

  case class JvmPrim(code: Char, name: String, boxed: String, tpe: p.Type, size: Int)

  val JvmPrims: List[JvmPrim] = Rows.collect { case Row(tpe, _, bytes, Some(code), name, Some(boxed), _) =>
    JvmPrim(code, name, boxed, tpe, bytes)
  }

  private val PrimByType: Map[p.Type, JvmPrim]  = JvmPrims.map(prim => prim.tpe -> prim).toMap
  private val PrimByCode: Map[Char, JvmPrim]    = JvmPrims.map(prim => prim.code -> prim).toMap
  private val PrimByName: Map[String, JvmPrim]  = JvmPrims.map(prim => prim.name -> prim).toMap
  private val PrimByBoxed: Map[String, JvmPrim] = JvmPrims.map(prim => prim.boxed -> prim).toMap

  def jvmPrimOf(tpe: p.Type): Option[JvmPrim]        = PrimByType.get(tpe)
  def jvmPrimOfCode(code: Char): Option[JvmPrim]     = PrimByCode.get(code)
  def jvmPrimOfName(name: String): Option[JvmPrim]   = PrimByName.get(name)
  def jvmPrimOfBoxed(boxed: String): Option[JvmPrim] = PrimByBoxed.get(boxed)

  private val ByType: Map[p.Type, Row]        = Rows.map(r => r.tpe -> r).toMap
  private val ByRuntime: Map[String, Row]     = Rows.map(r => r.runtime.name -> r).toMap
  private val ByPrimitive: Map[String, Row]   = Rows.map(r => r.primitive -> r).toMap
  private val RuntimeExtras: Map[String, Int] = Map("Void" -> 0, "Ptr" -> 8, "Scratch" -> 8)

  def bytesOf(t: p.Type): Option[Int] = t match {
    case p.Type.Ptr(_, _) => Some(8)
    case t                => ByType.get(t).map(_.bytes)
  }

  def runtimeSize(name: String): Option[Int]       = ByRuntime.get(name).map(_.bytes).orElse(RuntimeExtras.get(name))
  def jniOfPrimitive(name: String): Option[String] = ByPrimitive.get(name).map(_.jni)
}
