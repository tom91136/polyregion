package polyregion.scalalang

object Support {

  inline def splitStatic(range: Range)(n: Int): Seq[Range] =
    if (range.isEmpty) Seq.empty
    else if (n == 1) Seq(range)
    else if (range.size < n) range.map(n => n to n)
    else {
      val xn = range.size
      val k  = xn / n
      val m  = xn % n

      val start = range.start
      if (range.isInclusive) range.end - 1 else range.end
      val step = range.step

      (0 until n).map { i =>

        val a = i * k + i.min(m)
        val b = (i + 1) * k + (i + 1).min(m)

        ((start + a) * step until (start + b) * step) by step
      }
    }

  @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
  inline def linearise(inline start: Int, inline step: Int)(inline index: Int): Int = start + (index * step)

}
