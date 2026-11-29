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
    val stmts = List(
      p.Stmt.Var(tmp, Some(read(fieldOf(c1.named)("src", pi)))),
      p.Stmt.Return(p.Expr.Alias(int(0)))
    )
    val writer = fnWith("writer", List(c2), List(store(tmp)))
    val in     = program(entry(args = List(c1), body = stmts), List(writer), List(s1def, s2def))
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

  test("an update value array stays read-only") {
    val s    = sym("UpdateValue")
    val sdef = p.StructDef(s, Nil, List(named("out", pi), named("heap", pi)), Nil)
    val cap2 = arg("capture", p.Type.Ptr(p.Type.Struct(s, Nil), g))
    def at(name: String, i: Int): p.Term.Select =
      p.Term.Select(cap2.named, List(p.PathStep.Field(name), p.PathStep.Index(i)), i32)
    val in = program(
      entry(args = List(cap2), body = List(p.Stmt.Update(at("out", 0), int(0), at("heap", 0)))),
      Nil,
      List(sdef)
    )
    assertEquals(WriteSetAnalysis.written(in).getOrElse(s, Set.empty), Set("out"))
    val out = WriteSetAnalysis()(in, NoopLog)
    assertEquals(out.defs.find(_.name == s).get.readOnlyMembers.toSet, Set("heap"))
  }

  test("real writes through aliases, fields, callees and read targets stay in the write set") {
    val s      = sym("Guards")
    val nested = sym("GuardInner")
    val sdef = p.StructDef(
      s,
      Nil,
      List(
        named("out", pi),
        named("src", pi),
        named("alias", pi),
        named("aliasSource", pi),
        named("view", p.Type.Ptr(p.Type.Struct(nested, Nil), g)),
        named("passed", pi),
        named("target", pi)
      ),
      Nil
    )
    val ndef                               = p.StructDef(nested, Nil, List(named("data", pi)), Nil)
    val cap2                               = arg("capture", p.Type.Ptr(p.Type.Struct(s, Nil), g))
    def field(name: String): p.Term.Select = fieldOf(cap2.named)(name, pi)
    def at(name: String, i: Int): p.Term.Select =
      p.Term.Select(cap2.named, List(p.PathStep.Field(name), p.PathStep.Index(i)), i32)
    val viewData: p.Term.Select = p.Term.Select(
      cap2.named,
      List(p.PathStep.Field("view"), p.PathStep.Deref, p.PathStep.Field("data"), p.PathStep.Index(0)),
      i32
    )
    val local     = named("local", pi)
    val writerSym = sym("writer")
    val wArg      = arg("p", pi)
    val writer    = fnWith("writer", List(wArg), List(p.Stmt.Update(selectT(wArg.named), int(0), int(1))))
    val stmts = List(
      p.Stmt.Var(local, Some(read(field("src")))),
      p.Stmt.Update(at("out", 0), int(0), p.Term.Select(local, List(p.PathStep.Index(0)), i32)),
      p.Stmt.Update(at("target", 0), int(0), at("target", 1)),
      p.Stmt.Mut(field("alias"), read(field("aliasSource"))),
      p.Stmt.Update(at("alias", 0), int(0), int(3)),
      p.Stmt.Update(viewData, int(0), int(4)),
      p.Stmt.Var(named("v", p.Type.Unit0), Some(call(writerSym, List(field("passed")))))
    )
    val in      = program(entry(args = List(cap2), body = stmts), List(writer), List(sdef, ndef))
    val written = WriteSetAnalysis.written(in)
    assertEquals(written.getOrElse(s, Set.empty), Set("out", "target", "alias", "aliasSource", "view", "passed"))
    assertEquals(written.getOrElse(nested, Set.empty), Set("data"))
    val out = WriteSetAnalysis()(in, NoopLog)
    assertEquals(out.defs.find(_.name == s).get.readOnlyMembers.toSet, Set("src"))
  }

  test("a loop write before an aliasing update marks the stored pointee") {
    val aSym = sym("LoopA")
    val bSym = sym("LoopB")
    val ppi  = p.Type.Ptr(pi, g)
    val adef = p.StructDef(aSym, Nil, List(named("p", ppi)), Nil)
    val bdef = p.StructDef(bSym, Nil, List(named("p", ppi)), Nil)
    val cap2 = arg("capture", p.Type.Ptr(p.Type.Struct(sym("LoopCap"), Nil), g))
    def member(name: String): p.Term.Select = p.Term.Select(
      cap2.named,
      List(p.PathStep.Field(name), p.PathStep.Deref, p.PathStep.Field("p")),
      ppi
    )
    val cell: p.Term.Select = p.Term.Select(
      cap2.named,
      List(p.PathStep.Field("a"), p.PathStep.Deref, p.PathStep.Field("p"), p.PathStep.Index(0), p.PathStep.Index(0)),
      i32
    )
    val stmts = List(
      p.Stmt.Mut(cell, read(int(7))),
      p.Stmt.Update(member("a"), int(0), member("b"))
    )
    val captureDef = p.StructDef(
      sym("LoopCap"),
      Nil,
      List(named("a", p.Type.Ptr(p.Type.Struct(aSym, Nil), g)), named("b", p.Type.Ptr(p.Type.Struct(bSym, Nil), g))),
      Nil
    )
    val in = program(
      entry(args = List(cap2), body = List(p.Stmt.While(p.Term.Bool1Const(true), stmts))),
      Nil,
      List(captureDef, adef, bdef)
    )
    assertEquals(WriteSetAnalysis.written(in).getOrElse(aSym, Set.empty), Set("p"))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(bSym, Set.empty), Set("p"))
  }

  test("a loop write before an aliasing mut marks the stored pointee") {
    val aSym = sym("MutA")
    val bSym = sym("MutB")
    val ppi  = p.Type.Ptr(pi, g)
    val adef = p.StructDef(aSym, Nil, List(named("p", ppi)), Nil)
    val bdef = p.StructDef(bSym, Nil, List(named("p", pi)), Nil)
    val cap2 = arg("capture", p.Type.Ptr(p.Type.Struct(sym("MutCap"), Nil), g))
    val cell: p.Term.Select = p.Term.Select(
      cap2.named,
      List(p.PathStep.Field("a"), p.PathStep.Deref, p.PathStep.Field("p"), p.PathStep.Index(0), p.PathStep.Index(0)),
      i32
    )
    val slot: p.Term.Select = p.Term.Select(
      cap2.named,
      List(p.PathStep.Field("a"), p.PathStep.Deref, p.PathStep.Field("p"), p.PathStep.Index(0)),
      pi
    )
    val bP: p.Term.Select =
      p.Term.Select(cap2.named, List(p.PathStep.Field("b"), p.PathStep.Deref, p.PathStep.Field("p")), pi)
    val captureDef = p.StructDef(
      sym("MutCap"),
      Nil,
      List(named("a", p.Type.Ptr(p.Type.Struct(aSym, Nil), g)), named("b", p.Type.Ptr(p.Type.Struct(bSym, Nil), g))),
      Nil
    )
    val stmts = List(p.Stmt.Mut(cell, read(int(7))), p.Stmt.Mut(slot, p.Expr.Alias(bP)))
    val in = program(
      entry(args = List(cap2), body = List(p.Stmt.While(p.Term.Bool1Const(true), stmts))),
      Nil,
      List(captureDef, adef, bdef)
    )
    assertEquals(WriteSetAnalysis.written(in).getOrElse(aSym, Set.empty), Set("p"))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(bSym, Set.empty), Set("p"))
  }

  test("a callee storing its value parameter marks the caller value") {
    val s                                  = sym("StoredValue")
    val sdef                               = p.StructDef(s, Nil, List(named("t", pi), named("v", pi)), Nil)
    val cap2                               = arg("capture", p.Type.Ptr(p.Type.Struct(s, Nil), g))
    def field(name: String): p.Term.Select = fieldOf(cap2.named)(name, pi)
    def at(name: String, i: Int): p.Term.Select =
      p.Term.Select(cap2.named, List(p.PathStep.Field(name), p.PathStep.Index(i)), i32)
    val dst  = arg("dst", pi)
    val src  = arg("src", pi)
    val gSym = sym("store_value")
    val storeFn =
      fnWith("store_value", List(dst, src), List(p.Stmt.Update(selectT(dst.named), int(0), selectT(src.named))))
    val in = program(
      entry(
        args = List(cap2),
        body = List(
          p.Stmt.Var(named("r", p.Type.Unit0), Some(call(gSym, List(field("t"), field("v"))))),
          p.Stmt.Mut(at("t", 0), read(int(9)))
        )
      ),
      List(storeFn),
      List(sdef)
    )
    assertEquals(WriteSetAnalysis.written(in).getOrElse(s, Set.empty), Set("t", "v"))
  }

  test("a wrapper of a storing callee marks the caller value") {
    val s                                  = sym("Wrapper")
    val sdef                               = p.StructDef(s, Nil, List(named("t", pi), named("v", pi)), Nil)
    val cap2                               = arg("capture", p.Type.Ptr(p.Type.Struct(s, Nil), g))
    def field(name: String): p.Term.Select = fieldOf(cap2.named)(name, pi)
    def at(name: String, i: Int): p.Term.Select =
      p.Term.Select(cap2.named, List(p.PathStep.Field(name), p.PathStep.Index(i)), i32)
    val dstSym = sym("w_store")
    val dst    = arg("dst", pi)
    val src    = arg("src", pi)
    val store  = fnWith("w_store", List(dst, src), List(p.Stmt.Update(selectT(dst.named), int(0), selectT(src.named))))
    val x      = arg("x", pi)
    val y      = arg("y", pi)
    val fSym   = sym("w_wrap")
    val f = fnWith(
      "w_wrap",
      List(x, y),
      List(p.Stmt.Var(named("r", p.Type.Unit0), Some(call(dstSym, List(selectT(x.named), selectT(y.named))))))
    )
    val in = program(
      entry(
        args = List(cap2),
        body = List(
          p.Stmt.Var(named("r", p.Type.Unit0), Some(call(fSym, List(field("t"), field("v"))))),
          p.Stmt.Mut(at("t", 0), read(int(9)))
        )
      ),
      List(store, f),
      List(sdef)
    )
    assertEquals(WriteSetAnalysis.written(in).getOrElse(s, Set.empty), Set("t", "v"))
  }

  test("a wrapper returning a writing call marks its argument") {
    val s                = sym("ReturnWrapper")
    val sdef             = p.StructDef(s, Nil, List(named("t", pi)), Nil)
    val cap2             = arg("capture", p.Type.Ptr(p.Type.Struct(s, Nil), g))
    val t: p.Term.Select = fieldOf(cap2.named)("t", pi)
    val hSym             = sym("ret_write")
    val hArg             = arg("p", pi)
    val h                = fnWith("ret_write", List(hArg), List(p.Stmt.Update(selectT(hArg.named), int(0), int(1))))
    val gArg             = arg("q", pi)
    val gSym             = sym("ret_wrap")
    val wrapper          = fnWith("ret_wrap", List(gArg), List(p.Stmt.Return(call(hSym, List(selectT(gArg.named))))))
    val in = program(
      entry(
        args = List(cap2),
        body = List(p.Stmt.Var(named("r", p.Type.Unit0), Some(call(gSym, List(t)))))
      ),
      List(h, wrapper),
      List(sdef)
    )
    assertEquals(WriteSetAnalysis.written(in).getOrElse(s, Set.empty), Set("t"))
  }

  private val calleeSym = sym("Callee")
  private val calleeDef = p.StructDef(calleeSym, Nil, List(named("x", pi), named("y", pi), named("z", pi)), Nil)
  private val self      = arg("self", p.Type.Ptr(p.Type.Struct(calleeSym, Nil), g))
  private def own(name: String): p.Term.Select = fieldOf(self.named)(name, pi)
  private def run(name: String, callee: p.Sym, args: p.Term*): p.Stmt =
    p.Stmt.Var(named(name, p.Type.Unit0), Some(call(callee, args.toList)))
  private def writtenBySelf(body: List[p.Stmt], functions: p.Function*): Set[String] = WriteSetAnalysis
    .written(program(entry(args = List(self), body = body), functions.toList, List(calleeDef)))
    .getOrElse(calleeSym, Set.empty)

  test("a loop write before an aliasing mut in a counted loop marks the stored pointee") {
    val ppi  = p.Type.Ptr(pi, g)
    val sdef = p.StructDef(calleeSym, Nil, List(named("x", ppi), named("y", pi), named("z", pi)), Nil)
    val cell: p.Term.Select =
      p.Term.Select(self.named, List(p.PathStep.Field("x"), p.PathStep.Index(0), p.PathStep.Index(0)), i32)
    val slot: p.Term.Select = p.Term.Select(self.named, List(p.PathStep.Field("x"), p.PathStep.Index(0)), pi)
    val loop = p.Stmt.ForRange(
      named("i", i32),
      int(0),
      int(2),
      int(1),
      List(p.Stmt.Mut(cell, read(int(7))), p.Stmt.Mut(slot, read(own("y"))))
    )
    val in = program(entry(args = List(self), body = List(loop)), Nil, List(sdef))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(calleeSym, Set.empty), Set("x", "y"))
  }

  test("a pointer swap in a loop terminates and marks both pointees") {
    val a   = named("a", pi)
    val b   = named("b", pi)
    val tmp = named("tmp", pi)
    val stmts = List(
      p.Stmt.Var(a, Some(read(own("x")))),
      p.Stmt.Var(b, Some(read(own("y")))),
      p.Stmt.While(
        p.Term.Bool1Const(true),
        List(
          p.Stmt.Var(tmp, Some(read(selectT(a)))),
          p.Stmt.Mut(selectT(a), read(selectT(b))),
          p.Stmt.Mut(selectT(b), read(selectT(tmp)))
        )
      ),
      store(a)
    )
    assertEquals(writtenBySelf(stmts), Set("x", "y"))
  }

  private def mutual: List[p.Function] = {
    val a = arg("a", pi)
    val b = arg("b", pi)
    val q = arg("q", pi)
    def next(own: p.Arg, callee: String): List[p.Stmt] = List(
      run("r0", sym("m_g"), selectT(own.named)),
      run("r1", sym(callee), selectT(a.named), selectT(b.named))
    )
    List(
      fnWith("m_g", List(q), List(store(q.named))),
      fnWith("m_f", List(a, b), next(a, "m_h")),
      fnWith("m_h", List(a, b), next(b, "m_f"))
    )
  }

  private val quadDef = p.StructDef(calleeSym, Nil, List("x", "y", "z", "w", "idle").map(named(_, pi)), Nil)

  private def mutualWrites(first: String, second: String): Set[String] = WriteSetAnalysis
    .written(
      program(
        entry(
          args = List(self),
          body = List(run("c0", sym(first), own("x"), own("y")), run("c1", sym(second), own("z"), own("w")))
        ),
        mutual,
        List(quadDef)
      )
    )
    .getOrElse(calleeSym, Set.empty)

  test("mutually recursive summaries hold when the first member is called first") {
    assertEquals(mutualWrites("m_f", "m_h"), Set("x", "y", "z", "w"))
  }

  test("mutually recursive summaries hold when the second member is called first") {
    assertEquals(mutualWrites("m_h", "m_f"), Set("x", "y", "z", "w"))
  }

  test("a self recursive summary follows swapped arguments") {
    val a = arg("a", pi)
    val b = arg("b", pi)
    val q = arg("q", pi)
    val w = fnWith("s_g", List(q), List(store(q.named)))
    val f = fnWith(
      "s_f",
      List(a, b),
      List(
        p.Stmt.Cond(
          p.Term.Bool1Const(true),
          List(run("r0", sym("s_g"), selectT(a.named)), run("r1", sym("s_f"), selectT(b.named), selectT(a.named))),
          Nil
        )
      )
    )
    assertEquals(writtenBySelf(List(run("c0", sym("s_f"), own("x"), own("y"))), w, f), Set("x", "y"))
  }

  test("a callee write in raise cleanup reaches the caller") {
    val q = arg("q", pi)
    val k = fnWith("k", List(q), List(raise(int(7), "int", List(store(q.named)))))
    assertEquals(writtenBySelf(List(run("c0", sym("k"), own("x"))), k), Set("x"))
  }

  private def atomic(ptr: p.Named): p.Expr = p.Expr.SpecOp(
    p.Spec.GpuAtomicRMW(p.AtomicOp.Add, selectT(ptr), int(1), p.MemScope.Device, p.MemOrder.Relaxed, i32)
  )

  test("a callee atomic bound to a local reaches the caller") {
    val q = arg("q", pi)
    val f = fnWith("at_var", List(q), List(p.Stmt.Var(named("old", i32), Some(atomic(q.named)))))
    assertEquals(writtenBySelf(List(run("c0", sym("at_var"), own("x"))), f), Set("x"))
  }

  test("a callee atomic in a return reaches the caller") {
    val q = arg("q", pi)
    val f = fnWith("at_ret", List(q), List(p.Stmt.Return(atomic(q.named))))
    assertEquals(writtenBySelf(List(run("c0", sym("at_ret"), own("x"))), f), Set("x"))
  }

  test("an indirect call inside a callee writes its arguments") {
    val q      = arg("q", pi)
    val target = p.Type.Exec(Nil, List(pi), p.Type.Unit0)
    val f = fnWith(
      "indirect",
      List(q),
      List(
        p.Stmt.Var(
          named("r", p.Type.Unit0),
          Some(p.Expr.Invoke(target, Nil, None, List(selectT(q.named)), p.Type.Unit0))
        )
      )
    )
    assertEquals(writtenBySelf(List(run("c0", sym("indirect"), own("x"))), f), Set("x"))
  }

  test("a callee write through a local copy of its parameter reaches the caller") {
    val a      = arg("a", pi)
    val v      = arg("v", pi)
    val q      = named("q", pi)
    val inner  = fnWith("l_f", List(a), List(p.Stmt.Var(q, Some(read(selectT(a.named)))), store(q)))
    val accCap = fnWith("l_w", List(v), List(run("r0", sym("l_f"), selectT(v.named))))
    assertEquals(writtenBySelf(List(run("c0", sym("l_w"), own("x"))), inner, accCap), Set("x"))
  }

  test("a callee write through an unknown pointer keeps its arguments writeable") {
    val a = arg("a", pi)
    val q = named("q", pi)
    val f =
      fnWith("u_f", List(a), List(p.Stmt.Var(q, Some(p.Expr.ForeignCall("opaque", Nil, pi))), store(q)))
    assertEquals(writtenBySelf(List(run("c0", sym("u_f"), own("x"))), f), Set("x"))
  }

  test("a callee write through a pointer parked in a local array reaches the caller") {
    val a     = arg("a", pi)
    val table = named("table", p.Type.Arr(pi, 1, g))
    val q     = named("q", pi)
    val f = fnWith(
      "park",
      List(a),
      List(
        p.Stmt.Var(table, None),
        p.Stmt.Mut(p.Term.Select(table, List(p.PathStep.Index(0)), pi), read(selectT(a.named))),
        p.Stmt.Var(q, Some(p.Expr.Index(selectT(table), int(0), pi))),
        store(q)
      )
    )
    assertEquals(writtenBySelf(List(run("c0", sym("park"), own("x"))), f), Set("x"))
  }

  test("a write through a variable later rebound keeps its unknown initialiser conservative") {
    val captured = arg(p.Conventions.CaptureArg, self.named.tpe)
    val q        = named("q", pi)
    val stmts = List(
      p.Stmt.Var(q, Some(p.Expr.ForeignCall("opaque", Nil, pi))),
      store(q),
      p.Stmt.Mut(selectT(q), read(fieldOf(captured.named)("x", pi)))
    )
    val in = program(entry(args = List(captured), body = stmts), Nil, List(calleeDef))
    assertEquals(WriteSetAnalysis.written(in).getOrElse(calleeSym, Set.empty), Set("x", "y", "z"))
  }

  test("a pointer copied byte by byte keeps its source writeable") {
    val ppi   = p.Type.Ptr(pi, g)
    val bytes = p.Type.Ptr(p.Type.IntS8, g)
    val into  = named("into", ppi)
    val from  = named("from", ppi)
    val to    = named("to", bytes)
    val of    = named("of", bytes)
    val byte  = named("byte", p.Type.IntS8)
    val q     = named("q", pi)
    def addressOf(name: p.Named, field: String): p.Stmt =
      p.Stmt.Var(name, Some(p.Expr.RefTo(own(field), None, pi, g, p.Region.Opaque)))
    val stmts = List(
      addressOf(into, "x"),
      addressOf(from, "y"),
      p.Stmt.Var(to, Some(p.Expr.Cast(selectT(into), bytes))),
      p.Stmt.Var(of, Some(p.Expr.Cast(selectT(from), bytes))),
      p.Stmt.Var(byte, Some(p.Expr.Index(selectT(of), int(0), p.Type.IntS8))),
      p.Stmt.Update(selectT(to), int(0), selectT(byte)),
      p.Stmt.Var(q, Some(read(own("x")))),
      store(q)
    )
    assertEquals(writtenBySelf(stmts), Set("x", "y"))
  }

  private val accSym    = sym("View")
  private val accT      = p.Type.Struct(accSym, Nil)
  private val accPtr    = p.Type.Ptr(accT, g)
  private val accDef    = p.StructDef(accSym, Nil, List(named("p", pi)), Nil)
  private val accCapSym = sym("ViewCap")
  private val accCapDef =
    p.StructDef(accCapSym, Nil, List(named("v", accT), named("in", pi), named("out", pi)), Nil)
  private val accCap  = arg(p.Conventions.CaptureArg, p.Type.Ptr(p.Type.Struct(accCapSym, Nil), g))
  private val accRecv = arg(p.Conventions.ThisReceiver, accPtr)
  private val view    = named("view", accPtr)
  private val bindAcc: p.Stmt = p.Stmt.Var(
    view,
    Some(p.Expr.RefTo(fieldOf(accCap.named)("v", accT), None, accT, g, p.Region.Opaque))
  )
  private val element: p.Expr =
    p.Expr.RefTo(fieldOf(accRecv.named)("p", pi), Some(int(3)), i32, g, p.Region.Opaque)
  private def returning(name: String, body: List[p.Stmt]): p.Function = fn(name, List(accRecv), pi, body)
  private val at                                                      = returning("at", List(p.Stmt.Return(element)))
  private def accessed(callee: String, r: p.Named): p.Stmt =
    p.Stmt.Var(r, Some(p.Expr.Invoke(p.Type.FnRef(sym(callee)), Nil, None, List(selectT(view)), pi)))
  private def accReadOnly(body: List[p.Stmt], functions: p.Function*): (List[String], List[String]) = {
    val in           = program(entry(args = List(accCap), body = body), functions.toList, List(accCapDef, accDef))
    val out          = WriteSetAnalysis()(in, NoopLog)
    def of(s: p.Sym) = out.defs.find(_.name == s).toList.flatMap(_.readOnlyMembers)
    (of(accSym), of(accCapSym))
  }

  test("a write through a returned element reference marks the member") {
    val r = named("r", pi)
    assertEquals(accReadOnly(List(bindAcc, accessed("at", r), store(r)), at), (Nil, List("in", "out")))
  }

  test("a write through a returned local element reference marks the member") {
    val t = named("t", pi)
    val r = named("r", pi)
    val index =
      returning("index", List(p.Stmt.Var(t, Some(element)), p.Stmt.Return(read(selectT(t)))))
    val write = p.Stmt.Mut(p.Term.Select(r, List(p.PathStep.Index(0)), i32), read(int(42)))
    assertEquals(accReadOnly(List(bindAcc, accessed("index", r), write), index), (Nil, List("in", "out")))
  }

  test("a write through a returned member pointer marks the member") {
    val r    = named("r", pi)
    val data = returning("data", List(p.Stmt.Return(read(fieldOf(accRecv.named)("p", pi)))))
    assertEquals(accReadOnly(List(bindAcc, accessed("data", r), store(r)), data), (Nil, List("in", "out")))
  }

  test("a write through a forwarded element reference marks the member") {
    val r = named("r", pi)
    val back = returning(
      "back",
      List(p.Stmt.Return(p.Expr.Invoke(p.Type.FnRef(sym("at")), Nil, None, List(selectT(accRecv.named)), pi)))
    )
    assertEquals(accReadOnly(List(bindAcc, accessed("back", r), store(r)), back, at), (Nil, List("in", "out")))
  }

  test("a read through a returned element reference keeps the member read-only") {
    val r = named("r", pi)
    val x = named("x", i32)
    val stmts = List(
      bindAcc,
      accessed("at", r),
      p.Stmt.Var(x, Some(p.Expr.Index(selectT(r), int(0), i32))),
      p.Stmt.Update(fieldOf(accCap.named)("out", pi), int(0), selectT(x))
    )
    assertEquals(accReadOnly(stmts, at), (List("p"), List("in")))
  }

  test("constructing a local view marks only the pointer written through it") {
    val d = arg("d", pi)
    val ctor =
      fnWith("ctor", List(accRecv, d), List(p.Stmt.Mut(fieldOf(accRecv.named)("p", pi), read(selectT(d.named)))))
    val local = named("local", accT)
    val r     = named("r", pi)
    val stmts = List(
      p.Stmt.Var(local, None),
      p.Stmt.Var(view, Some(p.Expr.RefTo(selectT(local), None, accT, g, p.Region.Opaque))),
      run("c0", sym("ctor"), selectT(view), fieldOf(accCap.named)("out", pi)),
      accessed("at", r),
      store(r)
    )
    assertEquals(accReadOnly(stmts, ctor, at), (Nil, List("in")))
  }

  test("a pointer handed out through an out parameter stays writeable") {
    val slot = arg("slot", p.Type.Ptr(pi, g))
    val leak = fnWith(
      "leak",
      List(accRecv, slot),
      List(p.Stmt.Mut(p.Term.Select(slot.named, List(p.PathStep.Index(0)), pi), read(fieldOf(accRecv.named)("p", pi))))
    )
    val q   = named("q", pi)
    val ref = named("ref", p.Type.Ptr(pi, g))
    val stmts = List(
      bindAcc,
      p.Stmt.Var(q, None),
      p.Stmt.Var(ref, Some(p.Expr.RefTo(selectT(q), None, pi, g, p.Region.Opaque))),
      run("c0", sym("leak"), selectT(view), selectT(ref)),
      store(q)
    )
    assertEquals(accReadOnly(stmts, leak)._1, Nil)
  }

  private def launchReadOnly(target: p.Sym, kernels: p.Function*): List[String] = {
    val launcherSym = sym("Launcher")
    val launcherDef = p.StructDef(launcherSym, Nil, List(named("out", pi), named("in", pi)), Nil)
    val launcher    = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(launcherSym, Nil), g))
    val one         = int(1)
    val launch = p.Spec.RemoteLaunch(
      context = p.Term.NullPtrConst(p.Type.IntU8, g, p.Region.Opaque),
      kernel = p.Term.Poison(p.Type.FnRef(target)),
      tpeArgs = Nil,
      gridX = one,
      gridY = one,
      gridZ = one,
      blockX = one,
      blockY = one,
      blockZ = one,
      shmem = int(0),
      args = List(
        p.Term.NullPtrConst(i32, g, p.Region.Opaque),
        fieldOf(launcher.named)("out", pi),
        fieldOf(launcher.named)("in", pi)
      )
    )
    val stmts = List(p.Stmt.Var(named("launched", p.Type.Unit0), Some(p.Expr.SpecOp(launch))))
    val in    = program(entry(args = List(launcher), body = stmts), kernels.toList, List(launcherDef))
    WriteSetAnalysis()(in, NoopLog).defs.find(_.name == launcherSym).toList.flatMap(_.readOnlyMembers)
  }

  test("a write by a launched kernel marks the launch argument") {
    val error = arg(p.Conventions.ErrorArg, pi)
    val dst   = arg("dst", pi)
    val src   = arg("src", pi)
    val x     = named("x", i32)
    val copy = List(
      p.Stmt.Var(x, Some(p.Expr.Index(selectT(src.named), int(0), i32))),
      p.Stmt.Update(selectT(dst.named), int(0), selectT(x))
    )
    val kernel = fn("kernel", List(error, dst, src), p.Type.Unit0, copy)
    assertEquals(launchReadOnly(kernel.name, kernel), List("in"))
  }

  test("a launch of an unknown kernel keeps every pointer argument writeable") {
    assertEquals(launchReadOnly(sym("missing")), Nil)
  }

  test("every overload sharing a name is analysed") {
    val out    = arg("out", pi)
    val value  = arg("value", i32)
    val writer = fnWith("put", List(out), List(store(out.named)))
    val reader = fnWith("put", List(value), Nil)
    assertEquals(writtenBySelf(List(run("c0", sym("put"), own("x"))), writer, reader), Set("x"))
  }

  private val cellSym         = sym("Cell")
  private val cellPtr         = p.Type.Ptr(p.Type.Struct(cellSym, Nil), g)
  private val cellDef         = p.StructDef(cellSym, Nil, List(named("val", pi)), Nil)
  private val unknown: p.Expr = p.Expr.ForeignCall("ext", Nil, pi)
  private def writtenCell(receiver: p.Arg, body: List[p.Stmt], defs: List[p.StructDef], functions: p.Function*) =
    WriteSetAnalysis
      .written(program(entry(args = List(receiver), body = body), functions.toList, cellDef :: defs))
      .getOrElse(cellSym, Set.empty)
  private def writtenThroughCallee(body: p.Named => p.Stmt): Set[String] = {
    val receiver = arg(p.Conventions.ThisReceiver, cellPtr)
    val c        = arg("c", cellPtr)
    val callee   = fnWith("store", List(c), List(body(c.named)))
    writtenCell(receiver, List(run("c0", sym("store"), selectT(receiver.named))), Nil, callee)
  }

  test("a callee storing an unknown pointer through the receiver marks the member") {
    val written = writtenThroughCallee(c => p.Stmt.Mut(p.Term.Select(c, List(p.PathStep.Field("val")), pi), unknown))
    assertEquals(written, Set("val"))
  }

  test("a foreign write through the receiver in a callee marks its pointer members") {
    val written = writtenThroughCallee(c =>
      p.Stmt.Var(named("e", p.Type.Unit0), Some(p.Expr.ForeignCall("ext", List(selectT(c)), p.Type.Unit0)))
    )
    assertEquals(written, Set("val"))
  }

  test("an unknown pointer stored behind a member pointer marks the final member") {
    val entrySym = sym("Entry")
    val entryDef = p.StructDef(entrySym, Nil, List(named("cell", cellPtr)), Nil)
    val receiver = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(entrySym, Nil), g))
    val slot: p.Term.Select = p.Term.Select(
      receiver.named,
      List(p.PathStep.Field("cell"), p.PathStep.Deref, p.PathStep.Field("val")),
      pi
    )
    assertEquals(writtenCell(receiver, List(p.Stmt.Mut(slot, unknown)), List(entryDef)), Set("val"))
  }

  private val storesSym  = sym("Holder")
  private val cellStruct = p.Type.Struct(cellSym, Nil)
  private val storesDef = p.StructDef(
    storesSym,
    Nil,
    List(
      named("cell", cellPtr),
      named("embedded", cellStruct),
      named("other", pi),
      named("slots", p.Type.Arr(pi, 4, g))
    ),
    Nil
  )
  private val stores = arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(storesSym, Nil), g))
  private val known  = fieldOf(stores.named)("other", pi)
  private def writtenByStores(body: List[p.Stmt]): Map[p.Sym, Set[String]] =
    WriteSetAnalysis.written(program(entry(args = List(stores), body = body), Nil, List(storesDef, cellDef)))

  private val storeCursor       = named("local", cellPtr)
  private val deref             = p.PathStep.Deref
  private def member(n: String) = p.PathStep.Field(n)
  private val indexed           = p.PathStep.IndexDyn(p.Term.IntS32Const(1))
  private val boundToMember     = p.Stmt.Var(storeCursor, Some(read(fieldOf(stores.named)("cell", cellPtr))))
  private val boundToEmbedded: p.Stmt =
    p.Stmt.Var(
      storeCursor,
      Some(p.Expr.RefTo(fieldOf(stores.named)("embedded", cellStruct), None, cellStruct, g, p.Region.Opaque))
    )

  List(
    ("behind a member pointer", Nil, stores.named, List(member("cell"), deref, member("val"))),
    ("into an indexed member struct", Nil, stores.named, List(member("cell"), indexed, member("val"))),
    ("through a local copy of a member pointer", List(boundToMember), storeCursor, List(deref, member("val"))),
    ("through a reference to an embedded struct", List(boundToEmbedded), storeCursor, List(deref, member("val")))
  ).foreach { (shape, prelude, root, steps) =>
    test(s"a known pointer stored $shape marks the final member") {
      val slot: p.Term.Select = p.Term.Select(root, steps, pi)
      val written             = writtenByStores(prelude :+ p.Stmt.Mut(slot, read(known)))
      assertEquals(written.getOrElse(cellSym, Set.empty), Set("val"))
    }
  }

  test("a known pointer stored through an explicit receiver deref marks both pointers") {
    val slot: p.Term.Select = p.Term.Select(stores.named, List(deref, member("cell"), deref, member("val")), pi)
    val written             = writtenByStores(List(p.Stmt.Mut(slot, read(known))))
    assertEquals(written.getOrElse(storesSym, Set.empty), Set("cell", "other"))
  }

  test("a pointer updated into a member array keeps its source writeable") {
    val slots   = fieldOf(stores.named)("slots", p.Type.Arr(pi, 4, g))
    val written = writtenByStores(List(p.Stmt.Update(slots, int(0), known)))
    assertEquals(written.getOrElse(storesSym, Set.empty), Set("slots", "other"))
  }
}
