package example.bindings

import polyregion.jvm.runtime.Context
import polyregion.scalalang.launch

import scala.annotation.compileTimeOnly

object ExampleInterface {

  @compileTimeOnly("polyregion_interface:example:example.count")
  inline def count[T](in: Array[T], n: Int): Int =
    launch.call[Int]("example:example.count", Context.current(), in, n)

  @compileTimeOnly("polyregion_interface:example:example.transform")
  inline def transform[T, U](in: Array[T], out: Array[U], n: Int, inline op: T => U): Unit =
    launch.call[Unit]("example:example.transform", Context.current(), in, out, n, op)
}
