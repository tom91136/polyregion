package polyregion.benchmarks

import org.openjdk.jmh.annotations.*
import java.util.concurrent.TimeUnit
import scala.compiletime.uninitialized
import polyregion.par.*

import java.util.stream.IntStream

object Stream {

  @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
  @State(Scope.Thread) class Data {

    @Param(
      Array(
        "33554432"
      )
    )
    var size: Int = uninitialized

    @Param(
      Array(
        "10"
      )
    )
    var iter: Int = uninitialized

    @Param(
      Array(
        "0.4"
      )
    )
    var scalar: Double = uninitialized

    var a: Array[Double] = uninitialized
    var b: Array[Double] = uninitialized
    var c: Array[Double] = uninitialized

    @Setup(Level.Iteration) def setup(): Unit = {
      a = Array.fill(size)(0.1)
      b = Array.fill(size)(0.2)
      c = Array.fill(size)(0.0)
    }
  }
}

@OutputTimeUnit(TimeUnit.MILLISECONDS)
@BenchmarkMode(Array(Mode.AverageTime))
class Stream {

  @Benchmark
  def streamJVM(data: Stream.Data): Double =
    (0 until data.iter).foldLeft(0d) { (sum, _) =>
      IntStream.range(0, data.size).parallel().forEach(i => data.c(i) = data.a(i))
      IntStream.range(0, data.size).parallel().forEach(i => data.b(i) = data.scalar * data.c(i))
      IntStream.range(0, data.size).parallel().forEach(i => data.c(i) = data.a(i) + data.b(i))
      IntStream.range(0, data.size).parallel().forEach(i => data.a(i) = data.b(i) + (data.scalar * data.b(i)))
      IntStream.range(0, data.size).parallel().forEach(i => data.a(i) = data.b(i) * data.scalar * data.b(i))
      IntStream.range(0, data.size).parallel().mapToDouble(i => data.a(i) + data.b(i)).reduce(sum, _ + _)
    }

  @Benchmark
  def streamPolyregion(data: Stream.Data): Double = {
    val a      = data.a
    val b      = data.b
    val c      = data.c
    val scalar = data.scalar
    val size   = data.size
    (0 until data.iter).foldLeft(0d) { (sum, _) =>
      (0 until size).par.foreach(i => c(i) = a(i))
      (0 until size).par.foreach(i => b(i) = scalar * c(i))
      (0 until size).par.foreach(i => c(i) = a(i) + b(i))
      (0 until size).par.foreach(i => a(i) = b(i) + (scalar * b(i)))
      (0 until size).par.foreach(i => a(i) = b(i) * scalar * b(i))
      (0 until size).par.map(i => a(i) + b(i)).fold(sum)(_ + _)
    }
  }

}
