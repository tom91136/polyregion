package polyregion.examples

import polyregion.scalalang.Buffer

object Simple {

  def main(args: Array[String]): Unit = {
    println("Start")

    val n = 10

    val xs = Buffer.range[Int](0, n)

    val cow = Array(42, 100)

    println(xs)
    println(cow.toList)

    import polyregion.scalalang.*
    import polyregion.scalalang.blocking.*

    Buffer[Boolean](true)

    Host.ops.task[Double] {
      val xs = Array.ofDim[Double](4)
      xs(0)

    }

    println(xs)
    println(cow.toList)

    println("Done!")
  }

}
