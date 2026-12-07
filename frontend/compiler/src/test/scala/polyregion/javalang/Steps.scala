package polyregion.javalang

import polyregion.ast.Interpreter

object Steps {
  val Budget: Long = 1L << 20

  @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
  private var left = Long.MaxValue

  def tick(): Unit = {
    left -= 1
    if (left < 0) throw Interpreter.StepsExhausted()
  }

  def within[A](budget: Long)(f: => A): A = {
    left = budget
    try {
      val a = f
      if (left < 0) throw Interpreter.StepsExhausted()
      a
    } finally left = Long.MaxValue
  }
}
