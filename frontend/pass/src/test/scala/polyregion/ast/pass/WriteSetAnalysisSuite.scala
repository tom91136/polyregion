package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}
import PassTest.*

class WriteSetAnalysisSuite extends munit.FunSuite {

  private val i32 = p.Type.IntS32
  private val g   = p.Type.Space.Global
  private val pi  = p.Type.Ptr(i32, g)

  private val capSym = sym("Cap")
  private val capT   = p.Type.Struct(capSym, Nil)
  private val capDef = p.StructDef(
    capSym,
    Nil,
    List(
      named("stored", pi),
      named("readonly", pi),
      named("alias", pi),
      named("aliasSource", pi),
      named("escaping", pi),
      named("value", i32)
    ),
    Nil
  )

  private val cap                                                = arg("cap", p.Type.Ptr(capT, g))
  private def field(name: String, t: p.Type = pi): p.Term.Select = fieldOf(cap.named)(name, t)
  private def int(v: Int): p.Term                                = p.Term.IntS32Const(v)
  private def read(t: p.Term): p.Expr                            = p.Expr.Alias(t)

  private val body: List[p.Stmt] = List(
    p.Stmt.Update(field("stored"), int(0), int(7)),
    p.Stmt.Var(named("r", pi), Some(read(field("readonly")))),
    p.Stmt.Mut(field("alias"), read(field("aliasSource"))),
    p.Stmt.Update(field("alias"), int(0), int(9)),
    p.Stmt.Var(named("e", p.Type.Unit0), Some(p.Expr.ForeignCall("opaque", List(field("escaping")), p.Type.Unit0))),
    p.Stmt.Var(named("v", i32), Some(read(field("value", i32)))),
    p.Stmt.Return(p.Expr.Alias(int(0)))
  )

  private val input = program(entry(args = List(cap), body = body), Nil, List(capDef))

  test("write set marks stored, aliased and escaping fields written") {
    val written = WriteSetAnalysis.written(input)
    assertEquals(written.getOrElse(capSym, Set.empty), Set("stored", "alias", "aliasSource", "escaping"))
  }

  test("pass marks never-stored fields read-only in the capture struct") {
    val out  = WriteSetAnalysis()(input, NoopLog)
    val defn = out.defs.find(_.name == capSym).get
    assertEquals(defn.readOnlyMembers.toSet, Set("readonly"))
  }

  test("a pointer copied into a local keeps its provenance") {
    val local = named("aliasLocal", pi)
    val withLocal = input.copy(entry = input.entry.map { f =>
      f.copy(body =
        p.Stmt.Var(local, Some(read(field("readonly")))) ::
          p.Stmt.Update(p.Term.Select(local, Nil, pi), int(0), int(3)) :: f.body
      )
    })
    val written = WriteSetAnalysis.written(withLocal)
    assertEquals(written.getOrElse(capSym, Set.empty).contains("readonly"), true)
  }

  test("a struct member holding a written pointer stays writeable") {
    val outerSym  = sym("Outer")
    val nestedSym = sym("Nested")
    val outerDef  = p.StructDef(outerSym, Nil, List(named("nested", p.Type.Struct(nestedSym, Nil))), Nil)
    val nestedDef = p.StructDef(nestedSym, Nil, List(named("data", pi)), Nil)
    val outerCap  = arg("outer", p.Type.Ptr(p.Type.Struct(outerSym, Nil), g))
    val nested: p.Term.Select =
      p.Term.Select(outerCap.named, List(p.PathStep.Field("nested"), p.PathStep.Field("data")), pi)
    val in = program(
      entry(args = List(outerCap), body = List(p.Stmt.Update(nested, int(0), int(1)))),
      Nil,
      List(outerDef, nestedDef)
    )
    val out = WriteSetAnalysis()(in, NoopLog)
    assertEquals(out.defs.find(_.name == outerSym).get.readOnlyMembers, Nil)
  }

  private def fnWith(name: String, args: List[p.Arg], body: List[p.Stmt]): p.Function =
    fn(name, args, p.Type.Unit0, body)

  private def call(callee: p.Sym, args: List[p.Term]): p.Expr =
    p.Expr.Invoke(p.Type.FnRef(callee), Nil, None, args, p.Type.Unit0)

  private def store(name: p.Named): p.Stmt = p.Stmt.Update(p.Term.Select(name, Nil, pi), int(0), int(1))

  test("a write through a two-level call chain marks the caller field written") {
    val hSym = sym("h")
    val gSym = sym("g")
    val fSym = sym("f")
    val y    = arg("y", pi)
    val x    = arg("x", pi)
    val a    = arg("a", pi)
    val h    = fnWith("h", List(y), List(store(y.named)))
    val g = fnWith("g", List(x), List(p.Stmt.Var(named("v0", p.Type.Unit0), Some(call(hSym, List(selectT(x.named)))))))
    val f = fnWith("f", List(a), List(p.Stmt.Var(named("v1", p.Type.Unit0), Some(call(gSym, List(selectT(a.named)))))))
    val s = sym("Sink")
    val sdef   = p.StructDef(s, Nil, List(named("target", pi)), Nil)
    val sink   = arg("sink", p.Type.Ptr(p.Type.Struct(s, Nil), p.Type.Space.Global))
    val target = fieldOf(sink.named)("target", pi)
    val in = program(
      entry(args = List(sink), body = List(p.Stmt.Var(named("v2", p.Type.Unit0), Some(call(fSym, List(target)))))),
      List(h, g, f),
      List(sdef)
    )
    assertEquals(WriteSetAnalysis.written(in).getOrElse(s, Set.empty), Set("target"))
  }

  test("a callee write maps back to the caller argument it came from") {
    val gSym = sym("g2")
    val fSym = sym("f2")
    val pArg = arg("p", pi)
    val a    = arg("a", pi)
    val b    = arg("b", pi)
    val g    = fnWith("g2", List(pArg), List(store(pArg.named)))
    val f =
      fnWith("f2", List(a, b), List(p.Stmt.Var(named("v0", p.Type.Unit0), Some(call(gSym, List(selectT(b.named)))))))
    val s    = sym("Pair")
    val sdef = p.StructDef(s, Nil, List(named("x", pi), named("y", pi)), Nil)
    val cap2 = arg("pair", p.Type.Ptr(p.Type.Struct(s, Nil), p.Type.Space.Global))
    val x    = fieldOf(cap2.named)("x", pi)
    val y    = fieldOf(cap2.named)("y", pi)
    val in = program(
      entry(args = List(cap2), body = List(p.Stmt.Var(named("v1", p.Type.Unit0), Some(call(fSym, List(x, y)))))),
      List(g, f),
      List(sdef)
    )
    assertEquals(WriteSetAnalysis.written(in).getOrElse(s, Set.empty), Set("y"))
  }

  test("a local name in another function does not supply provenance") {
    val s1    = sym("S1")
    val s2    = sym("S2")
    val s1def = p.StructDef(s1, Nil, List(named("src", pi)), Nil)
    val s2def = p.StructDef(s2, Nil, List(named("ro", pi)), Nil)
    val c1    = arg("one", p.Type.Ptr(p.Type.Struct(s1, Nil), g))
    val c2    = arg("two", p.Type.Ptr(p.Type.Struct(s2, Nil), g))
    val tmp   = named("tmp", pi)
    val body = List(
      p.Stmt.Var(tmp, Some(read(fieldOf(c1.named)("src", pi)))),
      p.Stmt.Return(p.Expr.Alias(int(0)))
    )
    val writer = fnWith("writer", List(c2), List(store(tmp)))
    val in     = program(entry(args = List(c1), body = body), List(writer), List(s1def, s2def))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(s1, Set.empty), Set.empty)
  }

  test("an opaque store into a nested pointer field marks the field written") {
    val viewSym             = sym("OpaqueView")
    val viewDef             = p.StructDef(viewSym, Nil, List(named("data", pi)), Nil)
    val recv                = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(viewSym, Nil), g))
    val data: p.Term.Select = p.Term.Select(recv.named, List(p.PathStep.Field("data")), pi)
    val unknown             = p.Term.Select(named("opaqueSource", pi), Nil, pi)
    val ctor                = fnWith("ctor", List(recv), List(p.Stmt.Mut(data, read(unknown))))
    val holderSym           = sym("Holder")
    val holderDef           = p.StructDef(holderSym, Nil, List(named("view", p.Type.Struct(viewSym, Nil))), Nil)
    val holder              = arg("holder", p.Type.Ptr(p.Type.Struct(holderSym, Nil), g))
    val in                  = program(entry(args = List(holder), body = Nil), List(ctor), List(holderDef, viewDef))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(viewSym, Set.empty), Set("data"))
  }

  test("a store before a throw keeps the payload field writeable") {
    val payloadSym          = sym("Payload")
    val payloadDef          = p.StructDef(payloadSym, Nil, List(named("data", pi)), Nil)
    val recv                = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(payloadSym, Nil), g))
    val data: p.Term.Select = p.Term.Select(recv.named, List(p.PathStep.Field("data")), pi)
    val unknown             = p.Term.Select(named("opaqueSource", pi), Nil, pi)
    val thrower = fnWith(
      "thrower",
      List(recv),
      List(p.Stmt.Mut(data, read(unknown)), p.Stmt.Raise(int(7), p.ExceptionKind(i32, "int")))
    )
    val holderSym = sym("Holder")
    val holderDef = p.StructDef(holderSym, Nil, List(named("payload", p.Type.Struct(payloadSym, Nil))), Nil)
    val holder    = arg("holder", p.Type.Ptr(p.Type.Struct(holderSym, Nil), g))
    val in        = program(entry(args = List(holder), body = Nil), List(thrower), List(holderDef, payloadDef))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(payloadSym, Set.empty), Set("data"))
    val out = WriteSetAnalysis()(in, NoopLog)
    assertEquals(out.defs.find(_.name == payloadSym).get.readOnlyMembers, Nil)
  }
}
