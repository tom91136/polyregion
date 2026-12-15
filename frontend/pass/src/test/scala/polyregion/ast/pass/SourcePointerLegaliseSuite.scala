package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}
import polyregion.ast.Traversal.*
import PassTest.*
import PluginEntry.NoopLog

class SourcePointerLegaliseSuite extends munit.FunSuite {

  private val globalPtr = p.Type.Ptr(p.Type.IntS32, p.Type.Space.Global)

  test("an immediately-read cross-space pointer merge becomes a scalar merge") {
    val input        = named("input", globalPtr)
    val value        = named("value")
    val merged       = named("merged", globalPtr)
    val result       = named("result")
    val assignGlobal = p.Stmt.Mut(selectT(merged), p.Expr.Alias(selectT(input)))
    val assignPrivate = p.Stmt.Mut(
      selectT(merged),
      p.Expr.RefTo(selectT(value), None, p.Type.IntS32, p.Type.Space.Private, p.Region.Opaque)
    )
    val kernel = entry(
      args = List(p.Arg(input)),
      body = List(
        p.Stmt.Var(value, None, isMutable = true),
        p.Stmt.Var(merged, None, isMutable = true),
        p.Stmt.Cond(p.Term.Bool1Const(true), List(assignGlobal), List(assignPrivate)),
        p.Stmt.Var(result, Some(p.Expr.Alias(p.Term.Select(merged, List(p.PathStep.Deref), p.Type.IntS32)))),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out = SourcePointerLegalise()(program(kernel), NoopLog).entry.required

    val mergedTypes = out
      .collectAll[p.Stmt]
      .collect {
        case p.Stmt.Var(name, _, _) if name.symbol == merged.symbol => name.tpe
      }
      .toSet
    assertEquals(mergedTypes, Set[p.Type](p.Type.IntS32))
    assertEquals(
      out
        .collectAll[p.Stmt]
        .collect {
          case p.Stmt.Mut(p.Term.Select(root, Nil, p.Type.IntS32), expression) if root.symbol == merged.symbol =>
            expression
        }
        .size,
      2
    )
  }

  test("concrete aggregate objects receive address-space-specialised representations") {
    val boxSym     = sym("Box")
    val box        = p.Type.Struct(boxSym, Nil)
    val boxDef     = p.StructDef(boxSym, Nil, List(named("ptr", globalPtr)), Nil)
    val input      = named("input", globalPtr)
    val value      = named("value")
    val globalBox  = named("globalBox", box)
    val privateBox = named("privateBox", box)
    def member(owner: p.Named): p.Term.Select =
      p.Term.Select(owner, List(p.PathStep.Field("ptr")), globalPtr)
    val poison = p.Expr.Alias(p.Term.Poison(box))
    val kernel = entry(
      args = List(p.Arg(input)),
      body = List(
        p.Stmt.Var(value, None, isMutable = true),
        p.Stmt.Var(globalBox, Some(poison), isMutable = true),
        p.Stmt.Mut(member(globalBox), p.Expr.Alias(selectT(input))),
        p.Stmt.Var(privateBox, Some(poison), isMutable = true),
        p.Stmt.Mut(
          member(privateBox),
          p.Expr.RefTo(selectT(value), None, p.Type.IntS32, p.Type.Space.Private, p.Region.Opaque)
        ),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out = SourcePointerLegalise()(program(kernel, defs = List(boxDef)), NoopLog)
    val privateClone = out.defs
      .find(_.members.exists {
        case p.Named("ptr", p.Type.Ptr(_, p.Type.Space.Private), _) => true
        case _                                                      => false
      })
      .getOrElse(fail("missing private Box specialisation"))
    val privateType = out.entry.required.collectAll[p.Stmt].collectFirst {
      case p.Stmt.Var(name, _, _) if name.symbol == privateBox.symbol => name.tpe
    }
    assertEquals(privateType, Some(p.Type.Struct(privateClone.name, Nil)))
  }

  test("non-strict source pointers retain declared aggregate field views") {
    val boxSym                = sym("Box")
    val box                   = p.Type.Struct(boxSym, Nil)
    val boxDef                = p.StructDef(boxSym, Nil, List(named("ptr", globalPtr)), Nil)
    val value                 = named("value")
    val privateBox            = named("privateBox", box)
    val member: p.Term.Select = p.Term.Select(privateBox, List(p.PathStep.Field("ptr")), globalPtr)
    val kernel = entry(
      body = List(
        p.Stmt.Var(value, None, isMutable = true),
        p.Stmt.Var(privateBox, Some(p.Expr.Alias(p.Term.Poison(box))), isMutable = true),
        p.Stmt.Mut(
          member,
          p.Expr.RefTo(selectT(value), None, p.Type.IntS32, p.Type.Space.Private, p.Region.Opaque)
        ),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val pointerLegal = SourcePointerLegalise(requiresConcreteSpaces = false)(
      program(kernel, defs = List(boxDef)),
      NoopLog
    )
    val selected = SourceSelectionLegalise(pointerLegal, NoopLog)

    assertEquals(
      selected.entry.required.collectAll[p.Stmt].collectFirst { case p.Stmt.Mut(lhs, _) => lhs.tpe },
      Some[p.Type](globalPtr)
    )
  }

  test("aggregate pointer fields use refined provenance through stale casts") {
    val boxSym                 = sym("Box")
    val box                    = p.Type.Struct(boxSym, Nil)
    val boxDef                 = p.StructDef(boxSym, Nil, List(named("ptr", globalPtr)), Nil)
    val value                  = named("value")
    val source                 = named("source", p.Type.Ptr(p.Type.IntS32, p.Type.Space.Private))
    val local                  = named("local", box)
    val pointer: p.Term.Select = p.Term.Select(local, List(p.PathStep.Field("ptr")), globalPtr)
    val kernel = entry(
      body = List(
        p.Stmt.Var(value, None, isMutable = true),
        p.Stmt.Var(
          source,
          Some(p.Expr.RefTo(selectT(value), None, p.Type.IntS32, p.Type.Space.Private, p.Region.Opaque))
        ),
        p.Stmt.Var(local, Some(p.Expr.Alias(p.Term.Poison(box))), isMutable = true),
        p.Stmt.Mut(pointer, p.Expr.Cast(selectT(source), globalPtr)),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out = SourcePointerLegalise()(program(kernel, defs = List(boxDef)), NoopLog)

    val localType = out.entry.required.collectAll[p.Stmt].collectFirst {
      case p.Stmt.Var(name, _, _) if name.symbol == local.symbol => name.tpe
    }
    val clone = localType.collect { case structure: p.Type.Struct if structure.name != boxSym => structure }
    assert(clone.nonEmpty, clues(out.defs, out.entry))
    assertEquals(
      out.defs.find(_.name == clone.get.name).flatMap(_.members.headOption.map(_.tpe)),
      Some[p.Type](p.Type.Ptr(p.Type.IntS32, p.Type.Space.Private))
    )
    assertEquals(
      out.entry.required.collectAll[p.Stmt].collectFirst { case p.Stmt.Mut(_, p.Expr.Cast(_, as)) =>
        as
      },
      Some[p.Type](p.Type.Ptr(p.Type.IntS32, p.Type.Space.Private))
    )
  }

  test("equal specialisations reached through different requirements share one clone") {
    val innerSym = sym("Inner")
    val inner    = p.Type.Struct(innerSym, Nil)
    val outerSym = sym("Outer")
    val outer    = p.Type.Struct(outerSym, Nil)
    val innerDef = p.StructDef(innerSym, Nil, List(named("k", globalPtr)), Nil)
    val outerDef = p.StructDef(outerSym, Nil, List(named("rng", globalPtr), named("inner", inner)), Nil)
    val input    = named("input", globalPtr)
    val value    = named("value")
    val source   = named("source", outer)
    val local    = named("local", outer)
    val address  = named("address", p.Type.Ptr(outer, p.Type.Space.Private))
    def rng(owner: p.Named): p.Term.Select = p.Term.Select(owner, List(p.PathStep.Field("rng")), globalPtr)
    val key: p.Term.Select = p.Term.Select(address, List(p.PathStep.Field("inner"), p.PathStep.Field("k")), globalPtr)
    val kernel = entry(
      args = List(p.Arg(input)),
      body = List(
        p.Stmt.Var(value, None, isMutable = true),
        p.Stmt.Var(source, Some(p.Expr.Alias(p.Term.Poison(outer))), isMutable = true),
        p.Stmt.Mut(
          rng(source),
          p.Expr.RefTo(selectT(value), None, p.Type.IntS32, p.Type.Space.Private, p.Region.Opaque)
        ),
        p.Stmt.Var(local, Some(p.Expr.Alias(p.Term.Poison(outer))), isMutable = true),
        p.Stmt.Var(address, Some(p.Expr.RefTo(selectT(local), None, outer, p.Type.Space.Private, p.Region.Opaque))),
        p.Stmt.Mut(rng(address), p.Expr.Alias(rng(source))),
        p.Stmt.Mut(key, p.Expr.Alias(selectT(input))),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out = SourcePointerLegalise()(program(kernel, defs = List(innerDef, outerDef)), NoopLog)

    def structOfVar(named: p.Named): Set[p.Type.Struct] = out.entry.required
      .collectAll[p.Stmt]
      .collect { case p.Stmt.Var(name, _, _) if name.symbol == named.symbol => name.tpe }
      .collect {
        case structure: p.Type.Struct                => structure
        case p.Type.Ptr(structure: p.Type.Struct, _) => structure
      }
      .toSet
    val used      = structOfVar(source) ++ structOfVar(local) ++ structOfVar(address)
    val usedNames = used.map(_.name)
    val clones    = out.defs.filter(definition => usedNames(definition.name) && definition.name != outerSym)
    assertEquals(clones.map(_.name).toSet.size, 1, clues(used, out.defs))
  }

  test("a pointer loaded from a specialised aggregate field follows the field's space") {
    val nodeSym = sym("Node")
    val node    = p.Type.Struct(nodeSym, Nil)
    val nodeDef = p.StructDef(nodeSym, Nil, List(named("self", p.Type.Ptr(node, p.Type.Space.Global))), Nil)
    val storage = named("storage", p.Type.Arr(p.Type.IntU8, 16, p.Type.Space.Global))
    val erased  = named("erased", p.Type.Ptr(p.Type.Unit0, p.Type.Space.Private))
    val local   = named("local", p.Type.Ptr(node, p.Type.Space.Private))
    val alias   = named("alias", p.Type.Ptr(node, p.Type.Space.Global))
    val owner   = named("owner", p.Type.Ptr(node, p.Type.Space.Global))
    val view    = named("view", p.Type.Ptr(node, p.Type.Space.Private))
    val loaded  = named("loaded", p.Type.Ptr(node, p.Type.Space.Global))
    val casted  = named("casted", p.Type.Ptr(node, p.Type.Space.Global))
    val kernel = entry(
      body = List(
        p.Stmt.Var(storage, None, isMutable = true),
        p.Stmt.Var(erased, Some(p.Expr.Cast(selectT(storage), erased.tpe))),
        p.Stmt.Var(local, Some(p.Expr.Cast(selectT(erased), local.tpe))),
        p.Stmt.Var(alias, Some(p.Expr.Cast(selectT(local), alias.tpe))),
        p.Stmt.Var(owner, Some(p.Expr.Alias(selectT(alias))), true),
        p.Stmt.Mut(
          p.Term.Select(owner, List(p.PathStep.Field("self")), p.Type.Ptr(node, p.Type.Space.Global)),
          p.Expr.Alias(selectT(owner))
        ),
        p.Stmt.Var(view, Some(p.Expr.Alias(selectT(local))), true),
        p.Stmt.Var(
          loaded,
          Some(
            p.Expr.Alias(p.Term.Select(view, List(p.PathStep.Field("self")), p.Type.Ptr(node, p.Type.Space.Global)))
          )
        ),
        p.Stmt.Var(casted, Some(p.Expr.Cast(selectT(view), casted.tpe))),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out   = SourcePointerLegalise()(program(kernel, defs = List(nodeDef)), NoopLog)
    val clone = out.defs.find(_.name != nodeSym).getOrElse(fail("missing private Node specialisation"))

    assertEquals(
      out.entry.required.collectAll[p.Stmt].collectFirst {
        case p.Stmt.Var(name, _, _) if name.symbol == loaded.symbol => name.tpe: p.Type
      },
      Some[p.Type](p.Type.Ptr(p.Type.Struct(clone.name, Nil), p.Type.Space.Private))
    )
  }

  test("an address-space-specialised recursive aggregate points to its specialised type") {
    val nodeSym = sym("Node")
    val node    = p.Type.Struct(nodeSym, Nil)
    val nodeDef = p.StructDef(
      nodeSym,
      Nil,
      List(named("self", p.Type.Ptr(node, p.Type.Space.Global))),
      Nil
    )
    val local   = named("local", node)
    val address = named("address", p.Type.Ptr(node, p.Type.Space.Private))
    val self: p.Term.Select =
      p.Term.Select(local, List(p.PathStep.Field("self")), p.Type.Ptr(node, p.Type.Space.Global))
    val kernel = entry(
      body = List(
        p.Stmt.Var(local, Some(p.Expr.Alias(p.Term.Poison(node))), isMutable = true),
        p.Stmt.Var(
          address,
          Some(p.Expr.RefTo(selectT(local), None, node, p.Type.Space.Private, p.Region.Opaque))
        ),
        p.Stmt.Mut(self, p.Expr.Alias(selectT(address))),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out   = SourcePointerLegalise()(program(kernel, defs = List(nodeDef)), NoopLog)
    val clone = out.defs.find(_.name != nodeSym).getOrElse(fail("missing private Node specialisation"))

    assertEquals(
      clone.members.head.tpe,
      p.Type.Ptr(p.Type.Struct(clone.name, Nil), p.Type.Space.Private)
    )
  }

  test("a recursive aggregate reached through a pointer uses refined cast provenance") {
    val nodeSym = sym("Node")
    val node    = p.Type.Struct(nodeSym, Nil)
    val nodePtr = p.Type.Ptr(node, p.Type.Space.Private)
    val bytePtr = p.Type.Ptr(p.Type.IntU8, p.Type.Space.Private)
    val voidPtr = p.Type.Ptr(p.Type.Nothing, p.Type.Space.Private)
    val nodeDef = p.StructDef(
      nodeSym,
      Nil,
      List(named("self", p.Type.Ptr(node, p.Type.Space.Global))),
      Nil
    )
    val storage = named("storage", p.Type.Arr(p.Type.IntU8, 16, p.Type.Space.Global))
    val address = named("address", bytePtr)
    val erased  = named("erased", voidPtr)
    val pointer = named("pointer", nodePtr)
    val self: p.Term.Select = p.Term.Select(
      pointer,
      List(p.PathStep.Deref, p.PathStep.Field("self")),
      p.Type.Ptr(node, p.Type.Space.Global)
    )
    val kernel = entry(
      body = List(
        p.Stmt.Var(storage, None, isMutable = true),
        p.Stmt.Var(
          address,
          Some(
            p.Expr.RefTo(
              selectT(storage),
              Some(p.Term.IntS64Const(0)),
              p.Type.IntU8,
              p.Type.Space.Global,
              p.Region.Opaque
            )
          )
        ),
        p.Stmt.Var(erased, Some(p.Expr.Cast(selectT(address), voidPtr))),
        p.Stmt.Var(pointer, Some(p.Expr.Cast(selectT(erased), nodePtr))),
        p.Stmt.Mut(self, p.Expr.Cast(selectT(pointer), p.Type.Ptr(node, p.Type.Space.Global))),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out   = SourcePointerLegalise()(program(kernel, defs = List(nodeDef)), NoopLog)
    val clone = out.defs.find(_.name != nodeSym).getOrElse(fail("missing private Node specialisation"))

    assertEquals(
      clone.members.head.tpe,
      p.Type.Ptr(p.Type.Struct(clone.name, Nil), p.Type.Space.Private)
    )
    assertEquals(
      out.entry.required.collectAll[p.Expr].collectFirst {
        case p.Expr.Cast(p.Term.Select(root, Nil, _), as) if root.symbol == pointer.symbol => as: p.Type
      },
      Some[p.Type](p.Type.Ptr(p.Type.Struct(clone.name, Nil), p.Type.Space.Private))
    )
  }

  test("an indexed aggregate address points to its specialised element") {
    val nodeSym = sym("Node")
    val node    = p.Type.Struct(nodeSym, Nil)
    val nodeDef = p.StructDef(
      nodeSym,
      Nil,
      List(named("self", p.Type.Ptr(node, p.Type.Space.Global))),
      Nil
    )
    val values  = named("values", p.Type.Arr(node, 2, p.Type.Space.Global))
    val pointer = named("pointer", p.Type.Ptr(node, p.Type.Space.Private))
    val self: p.Term.Select = p.Term.Select(
      pointer,
      List(p.PathStep.Deref, p.PathStep.Field("self")),
      p.Type.Ptr(node, p.Type.Space.Global)
    )
    val kernel = entry(
      body = List(
        p.Stmt.Var(values, None, isMutable = true),
        p.Stmt.Var(
          pointer,
          Some(
            p.Expr.RefTo(
              selectT(values),
              Some(p.Term.IntS64Const(0)),
              node,
              p.Type.Space.Global,
              p.Region.Opaque
            )
          )
        ),
        p.Stmt.Mut(self, p.Expr.Cast(selectT(pointer), p.Type.Ptr(node, p.Type.Space.Global))),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out   = SourcePointerLegalise()(program(kernel, defs = List(nodeDef)), NoopLog)
    val clone = out.defs.find(_.name != nodeSym).getOrElse(fail("missing private Node specialisation"))

    assertEquals(
      out.entry.required.collectAll[p.Stmt].collectFirst {
        case p.Stmt.Var(name, _, _) if name.symbol == pointer.symbol => name.tpe: p.Type
      },
      Some[p.Type](p.Type.Ptr(p.Type.Struct(clone.name, Nil), p.Type.Space.Private))
    )
  }

  test("taking the address of a pointer preserves its pointee space and uses private slot storage") {
    val local   = named("local", p.Type.Ptr(p.Type.IntS32, p.Type.Space.Local))
    val stale   = p.Type.Ptr(p.Type.Ptr(p.Type.IntS32, p.Type.Space.Global), p.Type.Space.Global)
    val address = named("address", stale)
    val kernel = entry(
      body = List(
        p.Stmt.Var(local, None, isMutable = true),
        p.Stmt.Var(
          address,
          Some(
            p.Expr.RefTo(
              selectT(local),
              None,
              p.Type.Ptr(p.Type.IntS32, p.Type.Space.Global),
              p.Type.Space.Global,
              p.Region.Opaque
            )
          )
        ),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out      = SourcePointerLegalise()(program(kernel), NoopLog).entry.required
    val expected = p.Type.Ptr(p.Type.Ptr(p.Type.IntS32, p.Type.Space.Local), p.Type.Space.Private)
    assertEquals(
      out.collectAll[p.Stmt].collectFirst { case p.Stmt.Var(name, _, _) if name.symbol == address.symbol => name.tpe },
      Some(expected)
    )
    assertEquals(
      out.collectAll[p.Expr].collectFirst { case ref: p.Expr.RefTo => ref.tpe },
      Some(expected)
    )
  }

  test("an indexed address through a pointer stored in a local aggregate keeps that pointer's space") {
    val baseSym   = sym("ConstIter")
    val iterSym   = sym("Iter")
    val baseTpe   = p.Type.Struct(baseSym, Nil)
    val iterTpe   = p.Type.Struct(iterSym, Nil)
    val baseField = s"${p.Conventions.BaseFieldPrefix}_ConstIter"
    val input     = named("input", globalPtr)
    val iter      = named("iter", iterTpe)
    val advanced  = named("advanced", globalPtr)
    val stored: p.Term.Select =
      p.Term.Select(iter, List(p.PathStep.Field(baseField), p.PathStep.Field("ptr")), globalPtr)
    val kernel = entry(
      args = List(p.Arg(input)),
      body = List(
        p.Stmt.Var(iter, None, isMutable = true),
        p.Stmt.Mut(stored, p.Expr.Alias(selectT(input))),
        p.Stmt.Var(
          advanced,
          Some(p.Expr.RefTo(stored, Some(p.Term.IntS64Const(1)), p.Type.IntS32, p.Type.Space.Global, p.Region.Opaque))
        ),
        p.Stmt.Mut(stored, p.Expr.Alias(selectT(advanced))),
        p.Stmt.Var(named("value"), Some(p.Expr.Index(stored, p.Term.IntS64Const(0), p.Type.IntS32))),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )
    val defs = List(
      p.StructDef(baseSym, Nil, List(named("ptr", globalPtr)), Nil),
      p.StructDef(iterSym, Nil, List(named(baseField, baseTpe)), Nil)
    )

    val out = SourcePointerLegalise()(program(Some(kernel), defs), NoopLog).entry.required

    assertEquals(
      out
        .collectAll[p.Stmt]
        .collect { case p.Stmt.Var(name, _, _) if name.symbol == advanced.symbol => name.tpe }
        .toSet,
      Set[p.Type](globalPtr)
    )
    assertEquals(
      out.collectAll[p.Expr].collect { case p.Expr.RefTo(_, Some(_), _, space, _) => space }.toSet,
      Set[p.Type.Space](p.Type.Space.Global)
    )
  }

  test("taking an indexed address preserves the element type") {
    val input   = named("input", globalPtr)
    val element = named("element", globalPtr)
    val kernel = entry(
      args = List(p.Arg(input)),
      body = List(
        p.Stmt.Var(
          element,
          Some(
            p.Expr.RefTo(
              selectT(input),
              Some(p.Term.IntS32Const(1)),
              p.Type.IntS32,
              p.Type.Space.Global,
              p.Region.Opaque
            )
          )
        ),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out = SourcePointerLegalise()(program(kernel), NoopLog).entry.required
    assertEquals(
      out.collectAll[p.Expr].collectFirst { case ref: p.Expr.RefTo => ref.tpe },
      Some(globalPtr)
    )
  }

  test("a pointer assigned from a private array is respaced to private") {
    val values   = named("values", p.Type.Arr(p.Type.IntS32, 4, p.Type.Space.Global))
    val assigned = named("assigned", globalPtr)
    val kernel = entry(
      body = List(
        p.Stmt.Var(values, None, isMutable = true),
        p.Stmt.Var(
          assigned,
          Some(p.Expr.Alias(p.Term.NullPtrConst(p.Type.IntS32, p.Type.Space.Global, p.Region.Opaque))),
          isMutable = true
        ),
        p.Stmt.Mut(
          selectT(assigned),
          p.Expr.RefTo(
            selectT(values),
            Some(p.Term.IntS64Const(0)),
            p.Type.IntS32,
            p.Type.Space.Global,
            p.Region.Opaque
          )
        ),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out = SourcePointerLegalise()(program(kernel), NoopLog).entry.required

    assertEquals(
      out.collectAll[p.Stmt].collectFirst {
        case p.Stmt.Var(name, _, _) if name.symbol == assigned.symbol => name.tpe
      },
      Some(p.Type.Ptr(p.Type.IntS32, p.Type.Space.Private))
    )
  }

  test("a pointer assigned from an explicitly local array remains local") {
    val localPtr = p.Type.Ptr(p.Type.IntS32, p.Type.Space.Local)
    val values   = named("values", p.Type.Arr(p.Type.IntS32, 4, p.Type.Space.Local))
    val assigned = named("assigned", localPtr)
    val kernel = entry(
      body = List(
        p.Stmt.Var(values, None, isMutable = true),
        p.Stmt.Var(
          assigned,
          Some(
            p.Expr.RefTo(
              selectT(values),
              Some(p.Term.IntS64Const(0)),
              p.Type.IntS32,
              p.Type.Space.Local,
              p.Region.Opaque
            )
          )
        ),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out = SourcePointerLegalise()(program(kernel), NoopLog).entry.required

    assertEquals(
      out.collectAll[p.Stmt].collectFirst {
        case p.Stmt.Var(name, _, _) if name.symbol == assigned.symbol => name.tpe
      },
      Some[p.Type](localPtr)
    )
  }

  test("pointer casts retain the refined source address space") {
    val value  = named("value")
    val source = named("source", p.Type.Ptr(p.Type.IntS32, p.Type.Space.Private))
    val casted = named("casted", globalPtr)
    val result = named("result")
    val kernel = entry(
      body = List(
        p.Stmt.Var(value, None, isMutable = true),
        p.Stmt.Var(
          source,
          Some(p.Expr.RefTo(selectT(value), None, p.Type.IntS32, p.Type.Space.Private, p.Region.Opaque))
        ),
        p.Stmt.Var(casted, Some(p.Expr.Cast(selectT(source), globalPtr))),
        p.Stmt.Var(result, Some(p.Expr.Index(selectT(casted), p.Term.IntS32Const(0), p.Type.IntS32))),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out      = SourcePointerLegalise()(program(kernel), NoopLog).entry.required
    val localPtr = p.Type.Ptr(p.Type.IntS32, p.Type.Space.Private)
    assertEquals(
      out.collectAll[p.Stmt].collectFirst { case p.Stmt.Var(name, _, _) if name.symbol == casted.symbol => name.tpe },
      Some(localPtr)
    )
    assertEquals(
      out.collectAll[p.Expr].collectFirst { case p.Expr.Cast(_, as) => as },
      Some(localPtr)
    )
  }

  test("pointer refinement crosses erased casts and delayed assignment") {
    val privatePtr = p.Type.Ptr(p.Type.IntS32, p.Type.Space.Private)
    val erasedPtr  = p.Type.Ptr(p.Type.Nothing, p.Type.Space.Global)
    val value      = named("value")
    val source     = named("source", privatePtr)
    val erased     = named("erased", erasedPtr)
    val casted     = named("casted", globalPtr)
    val alias      = named("alias", globalPtr)
    val result     = named("result")
    val kernel = entry(
      body = List(
        p.Stmt.Var(value, None, isMutable = true),
        p.Stmt.Var(
          source,
          Some(p.Expr.RefTo(selectT(value), None, p.Type.IntS32, p.Type.Space.Private, p.Region.Opaque))
        ),
        p.Stmt.Var(casted, None, isMutable = true),
        p.Stmt.Var(erased, Some(p.Expr.Cast(selectT(source), erasedPtr))),
        p.Stmt.Mut(selectT(casted), p.Expr.Cast(selectT(erased), globalPtr)),
        p.Stmt.Var(alias, Some(p.Expr.Alias(selectT(casted)))),
        p.Stmt.Var(result, Some(p.Expr.Index(selectT(alias), p.Term.IntS32Const(0), p.Type.IntS32))),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out = SourcePointerLegalise()(program(kernel), NoopLog).entry.required
    val pointerTypes = out.collectAll[p.Stmt].collect {
      case p.Stmt.Var(name, _, _) if Set(source.symbol, erased.symbol, casted.symbol, alias.symbol)(name.symbol) =>
        AddressRefinement.spaceOf(name.tpe)
    }
    assert(pointerTypes.forall(_.contains(p.Type.Space.Private)), clues(pointerTypes))
  }

  test("a pointer field written through a private self pointer keeps the stored pointer's space") {
    val holderSym = sym("Holder")
    val holder    = p.Type.Struct(holderSym, Nil)
    val holderDef = p.StructDef(holderSym, Nil, List(named("storage", globalPtr)), Nil)
    val shared    = named("shared", p.Type.Arr(p.Type.IntS32, 4, p.Type.Space.Local))
    val local     = named("local", holder)
    val self      = named("self", p.Type.Ptr(holder, p.Type.Space.Private))
    val element   = named("element", p.Type.Ptr(p.Type.IntS32, p.Type.Space.Local))
    val loaded    = named("loaded", globalPtr)
    val value     = named("value")
    val kernel = entry(
      body = List(
        p.Stmt.Var(shared, None, isMutable = true),
        p.Stmt.Var(local, None, isMutable = true),
        p.Stmt
          .Var(self, Some(p.Expr.RefTo(selectT(local), None, holder, p.Type.Space.Private, p.Region.Rooted(local)))),
        p.Stmt.Var(
          element,
          Some(
            p.Expr.RefTo(
              selectT(shared),
              Some(p.Term.IntS64Const(0)),
              p.Type.IntS32,
              p.Type.Space.Local,
              p.Region.Rooted(shared)
            )
          )
        ),
        p.Stmt.Mut(
          p.Term.Select(self, List(p.PathStep.Field("storage")), globalPtr),
          p.Expr.Alias(selectT(element))
        ),
        p.Stmt.Var(loaded, Some(p.Expr.Alias(p.Term.Select(local, List(p.PathStep.Field("storage")), globalPtr)))),
        p.Stmt.Var(value, Some(p.Expr.Index(selectT(loaded), p.Term.IntS64Const(1), p.Type.IntS32))),
        p.Stmt.Var(
          named("through", globalPtr),
          Some(
            p.Expr.RefTo(
              p.Term.Select(local, List(p.PathStep.Field("storage")), globalPtr),
              Some(p.Term.IntS64Const(2)),
              p.Type.IntS32,
              p.Type.Space.Global,
              p.Region.Opaque
            )
          )
        ),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val localPtr = p.Type.Ptr(p.Type.IntS32, p.Type.Space.Local)
    val out      = SourcePointerLegalise()(program(kernel, Nil, List(holderDef)), NoopLog).entry.required
    assert(out.collectAll[p.Stmt].exists {
      case p.Stmt.Var(name, _, _) if name.symbol == loaded.symbol =>
        name.tpe == localPtr
      case _ => false
    })
  }

  test("an address through a stored pointer field takes the stored pointer's space") {
    val innerSym  = sym("Inner")
    val inner     = p.Type.Struct(innerSym, Nil)
    val innerDef  = p.StructDef(innerSym, Nil, List(named("value")), Nil)
    val innerPtr  = p.Type.Ptr(inner, p.Type.Space.Global)
    val holderSym = sym("Holder")
    val holder    = p.Type.Struct(holderSym, Nil)
    val holderDef = p.StructDef(holderSym, Nil, List(named("storage", innerPtr)), Nil)
    val viewSym   = sym("View")
    val view      = p.Type.Struct(viewSym, Nil)
    val viewDef   = p.StructDef(viewSym, Nil, List(named("data", globalPtr)), Nil)
    val sharedArr = named("shared", p.Type.Arr(inner, 1, p.Type.Space.Local))
    val local     = named("local", holder)
    val other     = named("other", view)
    val element   = named("element", p.Type.Ptr(inner, p.Type.Space.Local))
    val through   = named("through", globalPtr)
    val looping   = named("looping", p.Type.Bool1)
    val kernel = entry(
      body = List(
        p.Stmt.Var(sharedArr, None, isMutable = true),
        p.Stmt.Var(local, None, isMutable = true),
        p.Stmt.Var(other, None, isMutable = true),
        p.Stmt.Var(
          element,
          Some(
            p.Expr.RefTo(
              selectT(sharedArr),
              Some(p.Term.IntS64Const(0)),
              inner,
              p.Type.Space.Local,
              p.Region.Rooted(sharedArr)
            )
          )
        ),
        p.Stmt.Var(looping, Some(p.Expr.Alias(p.Term.Bool1Const(true))), isMutable = true),
        p.Stmt.While(
          selectT(looping),
          List(
            p.Stmt.Var(
              through,
              Some(
                p.Expr.RefTo(
                  p.Term.Select(local, List(p.PathStep.Field("storage"), p.PathStep.Field("value")), p.Type.IntS32),
                  None,
                  p.Type.IntS32,
                  p.Type.Space.Global,
                  p.Region.Opaque
                )
              )
            ),
            p.Stmt.Mut(
              p.Term.Select(other, List(p.PathStep.Field("data")), globalPtr),
              p.Expr.Alias(selectT(through))
            ),
            p.Stmt.Mut(
              p.Term.Select(local, List(p.PathStep.Field("storage")), innerPtr),
              p.Expr.Alias(selectT(element))
            ),
            p.Stmt.Mut(selectT(looping), p.Expr.Alias(p.Term.Bool1Const(false)))
          )
        ),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out = SourcePointerLegalise()(program(kernel, Nil, List(innerDef, holderDef, viewDef)), NoopLog).entry.required
    assertEquals(
      out.collectAll[p.Stmt].collect { case p.Stmt.Var(name, _, _) if name.symbol == through.symbol => name.tpe },
      List[p.Type](p.Type.Ptr(p.Type.IntS32, p.Type.Space.Local))
    )
  }

  test("a specialisation name does not reuse an existing qualified definition") {
    val boxSym      = sym("ns", "Box")
    val box         = p.Type.Struct(boxSym, Nil)
    val boxDef      = p.StructDef(boxSym, Nil, List(named("ptr", globalPtr)), Nil)
    val existingSym = sym("ns", "Box_asp")
    val existingDef = p.StructDef(existingSym, Nil, List(named("other")), Nil)
    val value       = named("value")
    val privateBox  = named("privateBox", box)
    val kernel = entry(
      body = List(
        p.Stmt.Var(value, None, isMutable = true),
        p.Stmt.Var(privateBox, Some(p.Expr.Alias(p.Term.Poison(box))), isMutable = true),
        p.Stmt.Mut(
          p.Term.Select(privateBox, List(p.PathStep.Field("ptr")), globalPtr),
          p.Expr.RefTo(selectT(value), None, p.Type.IntS32, p.Type.Space.Private, p.Region.Opaque)
        ),
        p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))
      )
    )

    val out = SourcePointerLegalise()(program(kernel, defs = List(boxDef, existingDef)), NoopLog)
    val privateClone = out.defs.filter(_.members.exists {
      case p.Named("ptr", p.Type.Ptr(_, p.Type.Space.Private), _) => true
      case _                                                      => false
    })
    assert(privateClone.nonEmpty, clues(out.defs))
    assert(privateClone.forall(_.name != existingSym), clues(out.defs.map(_.name)))
    assertEquals(
      out.defs.find(_.name == existingSym).map(_.members.map(_.symbol)),
      Some(List("other")),
      clues(out.defs)
    )
  }
}
