package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p}
import polyregion.ast.Traversal.*
import PassTest.*
import PluginEntry.NoopLog

import scala.concurrent.duration.*

@SuppressWarnings(Array("scalafix:DisableSyntax.var"))
class HigherOrderPassAllocationSuite extends munit.FunSuite {

  override def munitTimeout: Duration = 3.minutes

  override def beforeAll(): Unit = AllocationCounter.enable()

  private def allocated(run: () => Long): (Long, Long) = AllocationCounter.allocated(3)(run)

  private def allocationGrowth(small: () => Long, large: () => Long): (Long, Long, Long, Long) = {
    var warmup = 0
    while (warmup < 10) {
      small()
      large()
      warmup += 1
    }
    val samples = List.fill(5)(allocated(small) -> allocated(large))
    (
      samples.head._1._1,
      AllocationCounter.median(samples.map(_._1._2)),
      samples.head._2._1,
      AllocationCounter.median(samples.map(_._2._2))
    )
  }

  test("disabled specialisation logging avoids diagnostic allocation") {
    class SinkLog(override val enabled: Boolean) extends Log {
      var calls                                         = 0
      def info(message: String, details: String*): Unit = calls += 1
      def subLog(name: String): Log                     = this
    }

    val genericType = p.Type.Var("T")
    val callees = List.tabulate(128) { index =>
      val value = arg("value", genericType)
      fn(
        s"vendor.${"component" * 32}.$index",
        args = List(value),
        rtn = genericType,
        body = List(p.Stmt.Return(select(value.named))),
        tpeVars = List("T"),
        visibility = p.Function.Visibility.Internal
      )
    }
    val calls = callees.zipWithIndex.map { case (callee, index) =>
      p.Stmt.Var(
        named(s"result$index"),
        Some(
          p.Expr.Invoke(
            p.Type.FnRef(callee.name),
            List(p.Type.IntS32),
            None,
            List(p.Term.IntS32Const(index)),
            p.Type.IntS32
          )
        )
      )
    }
    val input = program(entry(body = calls :+ p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))), callees)

    assert(!NoopLog.enabled)

    val disabled = SinkLog(enabled = false)
    val enabled  = SinkLog(enabled = true)
    var warmup   = 0
    while (warmup < 10) {
      Specialisation(input, disabled)
      Specialisation(input, enabled)
      warmup += 1
    }
    disabled.calls = 0
    enabled.calls = 0
    val samples = List.fill(5) {
      allocated(() => Specialisation(input, disabled).functions.size.toLong) ->
        allocated(() => Specialisation(input, enabled).functions.size.toLong)
    }
    val disabledChecksum = samples.head._1._1
    val enabledChecksum  = samples.head._2._1
    val disabledBytes    = AllocationCounter.median(samples.map(_._1._2))
    val enabledBytes     = AllocationCounter.median(samples.map(_._2._2))

    assertEquals(disabledChecksum, enabledChecksum)
    assertEquals(disabled.calls, 0)
    assert(enabled.calls > 0)
    assert(enabledBytes - disabledBytes > 512 * 1024, clues(disabledBytes, enabledBytes))
  }

  test("flat-block inlining accumulation avoids quadratic allocation growth") {
    def input(size: Int): p.Program = {
      val statements = List.tabulate(size) { index =>
        p.Stmt.Var(
          named(s"value$index"),
          Some(p.Expr.Alias(p.Term.IntS32Const(index)))
        )
      }
      val callee = fn(
        "large.callee",
        body = statements :+ p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const)),
        visibility = p.Function.Visibility.Internal
      )
      val call = p.Expr.Invoke(p.Type.FnRef(callee.name), Nil, None, Nil, p.Type.Unit0)
      program(
        entry(
          body = List(
            p.Stmt.Var(named("call", p.Type.Unit0), Some(call)),
            p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
          )
        ),
        List(callee)
      )
    }

    val small = input(512)
    val large = input(1024)
    val (smallChecksum, smallBytes, largeChecksum, largeBytes) = allocationGrowth(
      () => FnInline(small, NoopLog).entry.get.body.size.toLong,
      () => FnInline(large, NoopLog).entry.get.body.size.toLong
    )

    assertEquals(largeChecksum - smallChecksum, 512L * 3)
    assert(largeBytes < smallBytes * 3, clues(smallBytes, largeBytes))
  }

  test("remote launch scalar-cast accumulation avoids quadratic allocation growth") {
    def input(size: Int): p.Program = {
      val kernel = fn(
        "cast.kernel",
        args = List.tabulate(size)(index => arg(s"value$index", p.Type.IntS64)),
        tpeVars = List("Unused")
      )
      val launch = remoteLaunch(
        p.Term.Poison(p.Type.FnRef(kernel.name)),
        tpeArgs = List(p.Type.IntS32),
        args = List.tabulate(size)(p.Term.IntS32Const.apply(_))
      )
      program(entry(body = List(p.Stmt.Return(p.Expr.SpecOp(launch)))), List(kernel))
    }

    val small = input(128)
    val large = input(256)
    val (smallChecksum, smallBytes, largeChecksum, largeBytes) = allocationGrowth(
      () => Specialisation(small, NoopLog).entry.get.body.size.toLong,
      () => Specialisation(large, NoopLog).entry.get.body.size.toLong
    )

    assertEquals(largeChecksum - smallChecksum, 128L * 3)
    assert(largeBytes < smallBytes * 3, clues(smallBytes, largeBytes))
  }

  test("remote launch declaration discovery avoids quadratic nesting growth") {
    def input(depth: Int): p.Program = {
      val kernel = fn(
        "nested.cast.kernel",
        args = List(arg("value", p.Type.IntS64)),
        tpeVars = List("Unused")
      )
      val launch = p.Expr.SpecOp(
        remoteLaunch(
          p.Term.Poison(p.Type.FnRef(kernel.name)),
          tpeArgs = List(p.Type.IntS32),
          args = List(p.Term.IntS32Const(1))
        )
      )
      val nested = (0 until depth).foldLeft(List[p.Stmt](p.Stmt.Return(launch))) { (body, index) =>
        List(
          p.Stmt.Var(named(s"nested$index"), Some(p.Expr.Alias(p.Term.IntS32Const(index)))),
          p.Stmt.Cond(p.Term.Bool1Const(true), body, Nil)
        )
      }
      program(entry(body = nested), List(kernel))
    }

    def declarations(program: p.Program): Long =
      Specialisation(program, NoopLog).entry.get.collectWhere[p.Stmt] { case p.Stmt.Var(_, _, _) => 1L }.sum

    val small = input(128)
    val large = input(256)
    val (smallChecksum, smallBytes, largeChecksum, largeBytes) = allocationGrowth(
      () => declarations(small),
      () => declarations(large)
    )

    assert(largeChecksum > smallChecksum)
    assert(largeBytes < smallBytes * 3, clues(smallBytes, largeBytes))
  }
}
