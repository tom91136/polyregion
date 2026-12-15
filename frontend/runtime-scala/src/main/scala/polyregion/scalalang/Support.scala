package polyregion.scalalang

object Support {

  @SuppressWarnings(Array("scalafix:PublicSignatures.primitive-run"))
  inline def linearise(inline start: Int, inline step: Int)(inline index: Int): Int = start + (index * step)
}
