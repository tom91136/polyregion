package polyregion.ast.pass

import polyregion.ast.{Env, Log, MsgPack, PolyAST as p}

object PluginEntry {
  object NoopLog extends Log {
    override def enabled: Boolean                     = false
    def info(message: String, details: String*): Unit = ()
    def subLog(name: String): Log                     = this
  }

  private class StderrLog(prefix: String) extends Log {
    def info(message: String, details: String*): Unit = {
      System.err.println(s"[polypass$prefix] $message")
      details.foreach(d => System.err.println(s"[polypass$prefix]   $d"))
    }
    def subLog(name: String): Log = StderrLog(s"$prefix/$name")
  }

  def defaultLog: Log = if (sys.env.contains(Env.PolyregionPassLog)) StderrLog("") else NoopLog

  private def timed[A](name: String, data: String)(f: => A): (A, p.Compile.Event) = {
    val epoch = System.currentTimeMillis()
    val start = System.nanoTime()
    val out   = f
    out -> p.Compile.Event(epoch, math.max(0L, System.nanoTime() - start), name, data)
  }
}

trait PluginEntry {
  def passNames: Vector[String]
  def passDescr(name: String): Option[String] = None

  def runSteps(steps: Vector[String], program: p.Program, log: Log): p.Pass.RunResult = {
    val specs = steps.zipWithIndex
      .foldRight(Right(Nil): Either[String, List[p.Pass.Spec]]) { case ((s, idx), acc) =>
        PassPipelineParser.parseStep(s.trim).left.map(e => s"step ${idx + 1}: $e").flatMap(spec => acc.map(spec :: _))
      }
      .fold(e => throw IllegalArgumentException(e), identity)
    val passes = PassRegistry.build(p.Pass.Pipeline(specs)).fold(e => throw IllegalArgumentException(e), identity)
    PassRunner().runPipeline(passes, program, log)
  }

  def runStepsMsgpack(steps: Vector[String], inBytes: Array[Byte]): Array[Byte] = {
    val rootEpoch = System.currentTimeMillis()
    val rootNanos = System.nanoTime()
    val (prog, deserialiseEvent) =
      PluginEntry.timed("polyast_msgpack_deserialise", s"bytes=${inBytes.length}") {
        MsgPack.decodeInput[p.Program](MsgPack.ArrayByteInput(inBytes)).fold(throw _, identity)
      }
    val passRun = runSteps(steps, prog, PluginEntry.defaultLog)
    val rootEvent = p.Compile.Event(
      rootEpoch,
      math.max(0L, System.nanoTime() - rootNanos),
      "PolyPass",
      steps.mkString(","),
      deserialiseEvent :: passRun.event.items
    )
    val out = MsgPack.ArrayByteOutput()
    MsgPack.encodeTo(p.Pass.RunResult(passRun.program, rootEvent), out)
    out.toByteArray
  }
}
