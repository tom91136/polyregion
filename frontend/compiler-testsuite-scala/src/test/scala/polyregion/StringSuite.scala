package polyregion

class StringSuite extends BaseSuite {

  testDeferred("literal-length") {
    val s = "hello"
    s.length
  }

  testDeferred("literal-length-direct")("hello".length)

  testDeferred("literal-char-at") {
    val s = "hello"
    s.charAt(1).toInt
  }

  testDeferred("literal-is-empty") {
    val s = ""
    if (s.isEmpty) 1 else 0
  }

  testDeferred("literal-equality") {
    val a = "abc"
    val b = "abc"
    if (a == b) 1 else 0
  }

  testDeferred("concat") {
    val s = "ab" + "cd"
    s.length
  }

  testDeferred("interpolation") {
    val n = 3
    val s = s"n=$n"
    s.length
  }

  testDeferred("interpolation-int-min") {
    val s = s"${Int.MinValue}"
    s.length
  }

  testDeferred("interpolation-long-min") {
    val s = s"${Long.MinValue}"
    s.length
  }

  testDeferred("as-def-argument") {
    def size(s: String): Int = s.length
    size("hello")
  }

  testDeferred("in-lambda") {
    val f = (s: String) => s.length
    f("hello")
  }

  {
    val outer = "captured"
    testDeferred("captured-from-host")(outer.length)
    testDeferred("captured-char-at")(outer.charAt(1).toInt)
    testDeferred("captured-char-sum") {
      var acc = 0
      for (i <- 0 until outer.length) acc += outer.charAt(i).toInt
      acc
    }
  }

  {
    case class Named(name: String, n: Int)
    testDeferred("in-struct-field") {
      val v = Named("abc", 2)
      v.name.length * v.n
    }
  }

}
