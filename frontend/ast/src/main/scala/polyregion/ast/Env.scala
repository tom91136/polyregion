package polyregion.ast

object Env {

  inline val PolyregionDebug   = "POLYREGION_DEBUG"
  inline val PolyregionPassLog = "POLYREGION_PASS_LOG"
  inline val PolyregionAstDump = "POLYREGION_AST_DUMP"

  def debugEnabled: Boolean = sys.env.contains(PolyregionDebug)

  inline def debug[T](inline s: => T): Unit = if (debugEnabled) println(s)
}
