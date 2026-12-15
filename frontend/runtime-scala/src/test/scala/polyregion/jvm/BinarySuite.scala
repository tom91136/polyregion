package polyregion.jvm

class BinarySuite extends munit.FunSuite {

  test("binary constants round-trip across more than one chunk") {
    val bytes  = Array.tabulate[Byte](200000)(i => (i * 31 + 7).toByte)
    val chunks = Binary.encode(bytes)
    assert(chunks.length > 1, s"expected more than one chunk, got ${chunks.length}")
    assert(chunks.forall(c => c.nonEmpty && c.length < 65535), "chunk exceeds the constant limit")
    assertEquals(Binary.decode(chunks).toList, bytes.toList)
  }
}
