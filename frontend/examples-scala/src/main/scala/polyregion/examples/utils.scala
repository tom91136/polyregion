package polyregion.examples

@SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type", "scalafix:FilenameConventions.top-level-filename"))
inline def time[A](inline f: => A): (Long, A) = {
  val start = System.nanoTime()
  val a     = f
  (System.nanoTime() - start, a)
}
