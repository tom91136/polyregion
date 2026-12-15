package polyregion

class StdLibValueSuite extends BaseSuite {

  testDeferred("option-map")(Some(3).map(_ * 2).getOrElse(0))
  testDeferred("option-filter")(Some(4).filter(_ % 2 == 0).getOrElse(0))
  testDeferred("option-flat-map")(Some(3).flatMap(x => Some(x + 1)).getOrElse(0))
  testDeferred("option-fold")(Some(3).fold(0)(_ * 10))
  testDeferred("option-exists")(if (Some(3).exists(_ > 2)) 1 else 0)
  testDeferred("option-for-yield")((for {
    x <- Some(3)
    y <- Some(4)
  } yield x + y).getOrElse(0))

  testDeferred("string-substring")("hello".substring(1, 3).length)
  testDeferred("string-substring-charAt")("hello".substring(1, 3).charAt(0).toInt)
  testDeferred("string-starts-with")(if ("hello".startsWith("he")) 1 else 0)
  testDeferred("string-starts-with-miss")(if ("hello".startsWith("el")) 1 else 0)
  testDeferred("string-starts-with-longer")(if ("he".startsWith("hello")) 1 else 0)
  testDeferred("string-contains")(if ("hello".contains("ell")) 1 else 0)
  testDeferred("string-contains-miss")(if ("hello".contains("lle")) 1 else 0)
  testDeferred("string-index-of")("hello".indexOf("llo"))
  testDeferred("string-index-of-miss")("hello".indexOf("lle"))
  testDeferred("string-compare")("abc".compareTo("abd"))
  testDeferred("string-compare-eq")("abc".compareTo("abc"))
  testDeferred("string-compare-prefix")("abc".compareTo("ab"))
  testDeferred("string-is-empty")(if ("".isEmpty) 1 else 0)
  testDeferred("string-concat-length")(("ab" + "cde").length)
  testDeferred("string-interpolate-length")(s"n=${21 * 2}".length)
  testDeferred("string-equals")(if ("abc" == "abc") 1 else 0)
  testDeferred("string-char-loop") {
    val s   = "abcd"
    var acc = 0
    for (i <- 0 until s.length) acc += s.charAt(i).toInt
    acc
  }

  testDeferred("char-is-digit")(if ('7'.isDigit) 1 else 0)
  testDeferred("char-is-digit-miss")(if ('x'.isDigit) 1 else 0)
  testDeferred("char-is-letter")(if ('x'.isLetter) 1 else 0)
  testDeferred("char-to-upper")('a'.toUpper.toInt)
  testDeferred("char-to-upper-idempotent")('A'.toUpper.toInt)
  testDeferred("char-to-lower")('A'.toLower.toInt)
  testDeferred("char-arithmetic")(('a' + 2).toChar.toInt)

  testDeferred("math-abs")(math.abs(-7))
  testDeferred("math-max")(math.max(3, 9))
  testDeferred("math-min")(math.min(3, 9))
  testDeferred("math-sqrt")(math.sqrt(16.0).toInt)
  testDeferred("math-pow")(math.pow(2.0, 10.0).toInt)
  testDeferred("math-floor")(math.floor(3.7).toInt)
  testDeferred("math-ceil")(math.ceil(3.2).toInt)
  testDeferred("math-round")(math.round(3.6f))
  testDeferred("math-signum")(math.signum(-4))
  testDeferred("math-hypot")(math.hypot(3.0, 4.0).toInt)
  testDeferred("math-exp-log")(math.log(math.exp(1.0)).toInt)

  testDeferred("int-to-double")((7.toDouble / 2.0 * 2.0).toInt)
  testDeferred("double-to-int")(9.99.toInt)
  testDeferred("long-arithmetic")((3000000000L / 3L).toInt)
  testDeferred("int-max-value")(Int.MaxValue)
  testDeferred("int-min-value")(Int.MinValue)
  testDeferred("double-compare")(if (0.1 + 0.2 > 0.3) 1 else 0)
  testDeferred("int-div-mod")(17 / 5 * 100 + 17 % 5)
  testDeferred("bit-ops")((0xf0 & 0x3c) | (1 << 3) ^ 2)

  testDeferred("tuple-fields") {
    val t = (3, 4)
    t._1 * t._2
  }
  testDeferred("tuple-swap")((3, 4).swap._1)
  testDeferred("tuple-destructure") {
    val (a, b) = (5, 6)
    a + b
  }
  testDeferred("tuple3")((1, 2, 3)._3)

  testDeferred("compare-ints")(3.compare(5))
  testDeferred("max-of-two")(3.max(5))
  testDeferred("min-of-two")(3.min(5))

}
