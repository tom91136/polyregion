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

  test("an unknown-provenance rebind keeps the real pointer target writeable") {
    val s    = sym("S")
    val sdef = p.StructDef(s, Nil, List(named("m_p", pi), named("m_q", pi)), Nil)
    val recv = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(s, Nil), g))
    def member(name: String, steps: List[p.PathStep], t: p.Type): p.Term.Select =
      p.Term.Select(recv.named, p.PathStep.Field(name) :: steps, t)
    val getQ = fnWith(
      "get_q",
      List(recv),
      List(p.Stmt.Return(p.Expr.Alias(member("m_q", Nil, pi))))
    )
    val f = fnWith(
      "f",
      List(recv),
      List(
        p.Stmt.Mut(member("m_p", Nil, pi), call(sym("get_q"), List(selectT(recv.named)))),
        p.Stmt.Update(member("m_p", List(p.PathStep.Index(0)), i32), int(0), int(7))
      )
    )
    val in = program(entry(), List(getQ, f), List(sdef))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(s, Set.empty), Set("m_p", "m_q"))
  }

  test("a local rebound from an unknown value keeps the real pointer target writeable") {
    val s    = sym("S")
    val sdef = p.StructDef(s, Nil, List(named("m_p", pi), named("m_q", pi), named("m_r", pi)), Nil)
    val recv = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(s, Nil), g))
    def member(name: String): p.Term.Select = fieldOf(recv.named)(name, pi)
    val getR = fnWith("get_r", List(recv), List(p.Stmt.Return(p.Expr.Alias(member("m_r")))))
    val q    = named("q", pi)
    val f = fnWith(
      "f",
      List(recv),
      List(
        p.Stmt.Var(q, Some(p.Expr.Alias(member("m_p")))),
        p.Stmt.Mut(p.Term.Select(q, Nil, pi), call(sym("get_r"), List(selectT(recv.named)))),
        p.Stmt.Update(p.Term.Select(q, Nil, pi), int(0), int(7))
      )
    )
    val in = program(entry(), List(getR, f), List(sdef))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(s, Set.empty), Set("m_p", "m_q", "m_r"))
  }

  test("a write through nested struct steps marks every field on the path") {
    val s    = sym("S")
    val t    = sym("T")
    val sdef = p.StructDef(s, Nil, List(named("m_p", p.Type.Ptr(p.Type.Struct(t, Nil), g))), Nil)
    val tdef = p.StructDef(t, Nil, List(named("m_q", pi)), Nil)
    val recv = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(s, Nil), g))
    val path: p.Term.Select = p.Term.Select(
      recv.named,
      List(p.PathStep.Field("m_p"), p.PathStep.Deref, p.PathStep.Field("m_q"), p.PathStep.Index(0)),
      i32
    )
    val f    = fnWith("f", List(recv), List(p.Stmt.Update(path, int(0), int(7))))
    val in   = program(entry(), List(f), List(sdef, tdef))
    val seen = WriteSetAnalysis.written(in)
    assertEquals(seen.getOrElse(s, Set.empty), Set("m_p"))
    assertEquals(seen.getOrElse(t, Set.empty), Set("m_q"))
  }

  test("a write into an embedded struct marks the nested pointer member") {
    val outer               = sym("Outer")
    val inner               = sym("Inner")
    val outerDef            = p.StructDef(outer, Nil, List(named("inner", p.Type.Struct(inner, Nil))), Nil)
    val innerDef            = p.StructDef(inner, Nil, List(named("ptr", pi)), Nil)
    val recv                = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(outer, Nil), g))
    val path: p.Term.Select = p.Term.Select(recv.named, List(p.PathStep.Field("inner"), p.PathStep.Field("ptr")), pi)
    val f                   = fnWith("f", List(recv), List(p.Stmt.Update(path, int(0), int(7))))
    val in                  = program(entry(), List(f), List(outerDef, innerDef))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(inner, Set.empty), Set("ptr"))
  }

  test("a struct-valued store with unknown provenance marks its pointer members") {
    val outer                 = sym("Outer")
    val inner                 = sym("Inner")
    val outerDef              = p.StructDef(outer, Nil, List(named("inner", p.Type.Struct(inner, Nil))), Nil)
    val innerDef              = p.StructDef(inner, Nil, List(named("ptr", pi)), Nil)
    val recv                  = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(outer, Nil), g))
    val target: p.Term.Select = p.Term.Select(recv.named, List(p.PathStep.Field("inner")), p.Type.Struct(inner, Nil))
    val value                 = p.Expr.ForeignCall("opaque", Nil, p.Type.Struct(inner, Nil))
    val f                     = fnWith("f", List(recv), List(p.Stmt.Mut(target, value)))
    val in                    = program(entry(), List(f), List(outerDef, innerDef))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(inner, Set.empty), Set("ptr"))
  }

  test("marks reach aliases at any depth") {
    val s    = sym("S")
    val sdef = p.StructDef(s, Nil, List(named("m_p", pi), named("m_q", pi), named("m_r", pi)), Nil)
    val recv = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(s, Nil), g))
    def member(name: String): p.Term.Select = fieldOf(recv.named)(name, pi)
    val f = fnWith(
      "f",
      List(recv),
      List(
        p.Stmt.Mut(member("m_q"), p.Expr.Alias(member("m_r"))),
        p.Stmt.Mut(member("m_p"), p.Expr.Alias(member("m_q"))),
        p.Stmt.Update(member("m_p"), int(0), int(7))
      )
    )
    val in = program(entry(), List(f), List(sdef))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(s, Set.empty), Set("m_p", "m_q", "m_r"))
  }

  test("a known-provenance pointer store keeps both fields read-only") {
    val s    = sym("S")
    val sdef = p.StructDef(s, Nil, List(named("p", pi), named("q", pi)), Nil)
    val recv = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(s, Nil), g))
    val f = fnWith(
      "f",
      List(recv),
      List(p.Stmt.Mut(fieldOf(recv.named)("p", pi), p.Expr.Alias(fieldOf(recv.named)("q", pi))))
    )
    val in  = program(entry(), List(f), List(sdef))
    val out = WriteSetAnalysis()(in, NoopLog)
    assertEquals(out.defs.find(_.name == s).get.readOnlyMembers.toSet, Set("p", "q"))
  }
}
