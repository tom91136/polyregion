package polyregion.ast.pass

import polyregion.ast.{Log, PolyAST as p, *, given}
import polyregion.ast.Traversal.*
import PassTest.*

class TermCaptureRootSuite extends munit.FunSuite {

  private class CaptureLog extends Log {
    val messages                                      = scala.collection.mutable.ArrayBuffer.empty[String]
    def info(message: String, details: String*): Unit = messages += (message +: details).mkString(" ")
    def subLog(name: String): Log                     = this
  }

  test("roots term captures and reports non-entry references") {
    val cap = named("cap", p.Type.IntS32)
    val entry = fn(
      p.Conventions.EntryName,
      body = List(p.Stmt.Return(p.Expr.Alias(selectT(cap)))),
      termCaptures = List(p.Arg(cap))
    )
    val helper = fn("helper", body = List(p.Stmt.Return(p.Expr.Alias(selectT(cap)))))
    val log    = new CaptureLog
    val out    = TermCaptureRoot(program(entry, List(helper)), log)

    assert(out.entry.exists(_.decl.args.exists(_.named.symbol == p.Conventions.CaptureArg)))
    assert(out.entry.exists(_.decl.termCaptures.isEmpty))
    assert(log.messages.exists(_.contains("non-entry")))
  }

  test("keeps a raw pointer capture a pointer after rooting") {
    val tpe = p.Type.Ptr(p.Type.IntS32, p.Type.Space.Global)
    val cap = named("arr", tpe)
    val entry = fn(
      p.Conventions.EntryName,
      body = List(p.Stmt.Return(p.Expr.Alias(selectT(cap)))),
      termCaptures = List(p.Arg(cap))
    )
    val out = TermCaptureRoot(program(entry, Nil), new CaptureLog)
    val selects: List[p.Term.Select] = out.entry.toList
      .flatMap(_.body.toList)
      .flatMap(stmt => summon[Traversal[p.Stmt, p.Term]].collectAll(stmt))
      .collect { case s: p.Term.Select => s }
    val select = selects.find(_.root.symbol == p.Conventions.CaptureArg)

    assert(select.isDefined)
    assert(select.get.steps == List(p.PathStep.Field("arr")))
    assert(select.get.tpe == tpe)
  }
}
