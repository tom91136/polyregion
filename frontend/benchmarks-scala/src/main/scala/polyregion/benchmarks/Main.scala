package polyregion.benchmarks

import org.openjdk.jmh.runner.Runner
import org.openjdk.jmh.runner.options.{OptionsBuilder, TimeValue}

object Main {

  private final val Iterations = 3
  private final val Forks      = 1
  private final val Time       = TimeValue.seconds(5)

  def main(args: Array[String]): Unit = {
    val opts = OptionsBuilder()
      .warmupTime(Time)
      .warmupIterations(Iterations)
      .measurementTime(Time)
      .measurementIterations(Iterations)
      .forks(Forks)
      .include(classOf[Stream].getCanonicalName)
      .shouldFailOnError(true)
      .build()

    Runner(opts).run()
  }

}
