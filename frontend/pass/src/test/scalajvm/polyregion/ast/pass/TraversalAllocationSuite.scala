package polyregion.ast.pass

import polyregion.ast.Traversal.*
import polyregion.ast.PolyAST as p

import scala.concurrent.duration.*

class TraversalAllocationSuite extends munit.FunSuite {

  override def munitTimeout: Duration = 3.minutes

  test("visitAll scans a large program without materialising traversal results") {
    AllocationCounter.enable()

    val unit = p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
    val functions = List.tabulate(2000) { functionIndex =>
      val body = List.tabulate(12) { referenceIndex =>
        val resultType = p.Type.Struct(p.Sym(s"Record${referenceIndex % 31}"), List(p.Type.IntS32))
        p.Stmt.Var(
          p.Named(s"value$referenceIndex", resultType),
          Some(
            p.Expr.Invoke(
              p.Type.FnRef(p.Sym(s"callee${(functionIndex + referenceIndex) % 257}")),
              Nil,
              None,
              Nil,
              resultType
            )
          )
        )
      }
      p.Function(
        p.FunctionDecl(
          p.Sym(s"function$functionIndex"),
          Nil,
          None,
          Nil,
          Nil,
          Nil,
          p.Type.Unit0,
          p.Function.Affinity.Offload
        ),
        body :+ unit,
        p.Function.Visibility.Internal,
        p.Function.FpMode.Relaxed,
        p.CallConvention.RegularCall
      )
    }

    def collect(): Long = functions.foldLeft(0L) { (count, function) =>
      count + function
        .collectWhere[p.Type] {
          case p.Type.FnRef(_)     => 1L
          case p.Type.Struct(_, _) => 1L
        }
        .sum
    }

    @SuppressWarnings(Array("scalafix:DisableSyntax.var"))
    def visit(): Long = {
      var count = 0L
      functions.foreach(_.visitAll[p.Type] {
        case p.Type.FnRef(_)     => count += 1
        case p.Type.Struct(_, _) => count += 1
        case _                   => ()
      })
      count
    }

    val (collectChecksum, collectBytes) = AllocationCounter.allocated(10)(() => collect())
    val (visitChecksum, visitBytes)     = AllocationCounter.allocated(10)(() => visit())

    assertEquals(visitChecksum, collectChecksum)
    assert(visitBytes * 2 < collectBytes, clues(visitBytes, collectBytes))
  }
}
