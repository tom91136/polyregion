package polyregion.javalang

import polyregion.ast.generated.PolyPackageWireSchema
import polyregion.ast.{MsgPack, PolyAST as p}
import polyregion.jvm.compiler.{Compiler, Opt}
import polyregion.launch.CompileOptions

import java.util.concurrent.{ConcurrentLinkedQueue, CountDownLatch, TimeUnit}
import scala.concurrent.duration.*

class CompileConcurrencySuite extends munit.FunSuite {

  override def munitTimeout: Duration = 2.minutes

  private val roots        = sys.props.getOrElse("polyregion.library.path", "").trim
  private val capabilities = sys.env.getOrElse("POLYFRONT_LIBRARY_CAPABILITIES", "spectra.dpl@host")

  private def request(entry: String): Array[Byte] = {
    val i32 = p.Type.IntS32
    val ptr = p.Type.Ptr(i32, p.Type.Space.Global)
    val x   = p.Named("x", i32)
    val op = p.Function(
      p.FunctionDecl(p.Sym("copy"), Nil, None, List(p.Arg(x)), Nil, Nil, i32, p.Function.Affinity.Host),
      List(p.Stmt.Return(p.Expr.Alias(p.Term.Select(x, Nil, i32)))),
      p.Function.Visibility.Internal,
      p.Function.FpMode.Relaxed,
      p.CallConvention.RegularCall
    )
    val args = List(ptr, ptr, i32, p.Type.FnRef(op.name))
    val root = p.Function(
      p.FunctionDecl(
        p.Sym(entry),
        Nil,
        None,
        args.zipWithIndex.map((tpe, index) => p.Arg(p.Named(s"arg$index", tpe))),
        Nil,
        Nil,
        p.Type.Unit0,
        p.Function.Affinity.Host
      ),
      Nil,
      p.Function.Visibility.Exported,
      p.Function.FpMode.Relaxed,
      p.CallConvention.RegularCall,
      Some(p.Sym("spectra.transform"))
    )
    val link = p.Program.LinkRequest(Nil, p.Program(None, List(root, op), Nil), Nil, List(p.Program.TypeSize(i32, 4)))
    MsgPack.encode(MsgPack.Versioned(PolyPackageWireSchema.Hash, link))
  }

  private def contend(rounds: Range): Unit = {
    val options =
      CompileOptions(
        List(CompileOptions.DeviceTarget("host", "native")),
        Opt.O2,
        jit = false,
        roots,
        List(capabilities)
      )
    val threads = 8
    val start   = CountDownLatch(1)
    val errors  = ConcurrentLinkedQueue[Throwable]()
    val workers = (0 until threads).map { worker =>
      Thread { () =>
        val compiler = Compiler.create()
        try {
          assert(start.await(60, TimeUnit.SECONDS))
          rounds.foreach { round =>
            val entry = s"concurrent_${worker}_$round"
            val bundles = compiler.compileInterface(
              "spectra",
              options.roots,
              "spectra.transform",
              entry,
              request(entry),
              options.capabilityList,
              options.targetList,
              options.opt,
              0
            )
            assert(bundles.nonEmpty, s"$entry produced no bundles")
          }
        } catch {
          case error: Throwable =>
            errors.add(error)
            ()
        } finally compiler.close()
      }
    }
    workers.foreach(_.start())
    start.countDown()
    workers.foreach { worker =>
      worker.join(60000)
      assert(!worker.isAlive)
    }
    assert(errors.isEmpty, errors.toString)
  }

  (0 until 6 by 2).foreach { first =>
    test(s"concurrent interface compilations keep the pass service usable, rounds $first to ${first + 1}") {
      assume(roots.nonEmpty, "no package directory is available")
      contend(first until first + 2)
    }
  }
}
