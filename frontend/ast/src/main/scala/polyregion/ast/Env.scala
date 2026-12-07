package polyregion.ast

object Env {

  inline val PolyregionDebug   = "POLYREGION_DEBUG"
  inline val PolyregionPassLog = "POLYREGION_PASS_LOG"
  inline val PolyregionAstDump = "POLYREGION_AST_DUMP"

  def debugEnabled: Boolean = sys.env.contains(PolyregionDebug)

  @SuppressWarnings(Array("scalafix:PublicSignatures.any-type"))
  inline def debug(inline s: => Any): Unit = if (debugEnabled) println(s)
}
