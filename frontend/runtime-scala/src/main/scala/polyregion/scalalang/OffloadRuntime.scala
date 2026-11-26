package polyregion.scalalang

import polyregion.javalang.Launch

object OffloadRuntime {

  trait Function[R] extends Launch.Function[R]

  trait Runnable extends Launch.Action

  def apply[R](f: Function[R]): R = Launch.runtime(f, f.getClass.getClassLoader)

  def apply(f: Runnable): Unit = {
    Launch.runtime(f, f.getClass.getClassLoader)
    ()
  }
}
