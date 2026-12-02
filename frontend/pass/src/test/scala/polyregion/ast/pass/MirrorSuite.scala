package polyregion.ast.pass

import polyregion.ast.PolyAST as p
import polyregion.ast.PolyAST.Conventions.RuntimeAbi

class MirrorSuite extends munit.FunSuite {
  import PassTest.*

  test("emits host-affinity mirror/unmirror for a scalar-only capture") {
    val in  = program(entry(args = List(arg("capture", p.Type.Ptr(p.Type.IntS8, p.Type.Space.Global)))))
    val out = Mirror()(in, PassTest.NoopLog)

    val inFunctions = in.functions.toSet
    val added       = out.functions.filterNot(inFunctions)
    assertEquals(added.map(_.name.fqn.last).toSet, Set(Mirror.PreludeName, Mirror.PostludeName))

    val mirror     = out.functions.find(_.name.fqn.last == Mirror.PreludeName).get
    val unmirror   = out.functions.find(_.name.fqn.last == Mirror.PostludeName).get
    val captureTpe = p.Type.Ptr(p.Type.IntS8, p.Type.Space.Global)

    val expectedArgs = List(captureTpe, p.Type.IntU64)
    for (f <- List(mirror, unmirror)) {
      assertEquals(f.affinity, p.Function.Affinity.Host)
      assertEquals(f.visibility, p.Function.Visibility.Exported)
      assertEquals(f.args.map(_.named.tpe), expectedArgs)
    }
    assertEquals(mirror.rtn, p.Type.IntU64)
    assertEquals(unmirror.rtn, p.Type.Unit0)

    assertEquals(out.entry, in.entry)
    assertEquals(out.offloadFunctions.map(_.name), in.functions.map(_.name))

    def foreignNames(f: p.Function): Set[String] =
      f.body.flatMap {
        case p.Stmt.Var(_, Some(p.Expr.ForeignCall(n, _, _)), _) => List(n)
        case _                                                   => Nil
      }.toSet
    assertEquals(foreignNames(mirror), Set(RuntimeAbi.SmaAlloc))
    assertEquals(foreignNames(unmirror), Set(RuntimeAbi.SmaReadAlloc))
  }

  test("mirrors pointers nested inside by-value structs") {
    val g       = p.Type.Space.Global
    val i32p    = p.Type.Ptr(p.Type.IntS32, g)
    val vecImpl = p.StructDef(sym("vec_impl"), Nil, List(named("begin", i32p), named("end", i32p)), Nil)
    val vec     = p.StructDef(sym("vec"), Nil, List(named("impl", p.Type.Struct(sym("vec_impl"), Nil))), Nil)
    val capture = p.StructDef(sym("Capture"), Nil, List(named("value", p.Type.Struct(sym("vec"), Nil))), Nil)

    val in = program(
      entry(args = List(arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(sym("Capture"), Nil), g)))),
      defs = List(capture, vec, vecImpl)
    )
    val out = Mirror()(in, PassTest.NoopLog)

    def foreignCalls(f: p.Function): List[String] = {
      def go(ss: List[p.Stmt]): List[String] = ss.flatMap {
        case p.Stmt.Var(_, Some(p.Expr.ForeignCall(n, _, _)), _) => List(n)
        case p.Stmt.Cond(_, t, e)                                => go(t) ++ go(e)
        case _                                                   => Nil
      }
      go(f.body)
    }
    val mirror   = out.functions.find(_.name.fqn.last == Mirror.PreludeName).get
    val unmirror = out.functions.find(_.name.fqn.last == Mirror.PostludeName).get
    val m        = foreignCalls(mirror)
    val u        = foreignCalls(unmirror)

    assertEquals(m.count(_ == RuntimeAbi.SmaAlloc), 1)
    assertEquals(m.count(_.startsWith(RuntimeAbi.SmaEnsure)), 2)
    assertEquals(m.count(_ == RuntimeAbi.SmaPatch), 2)
    assertEquals(u.count(_ == RuntimeAbi.SmaReadAlloc), 2)
    assertEquals(u.count(_ == RuntimeAbi.SmaReadSlot), 2)
    assertEquals(u.count(_ == RuntimeAbi.SmaVisitClear), 1)
  }

  test("uses ensure_deep for multi-indirection (array-of-pointers) capture fields") {
    val g     = p.Type.Space.Global
    val i32   = p.Type.IntS32
    val pp    = p.Type.Ptr(p.Type.Ptr(i32, g), g)
    val ppp   = p.Type.Ptr(p.Type.Ptr(p.Type.Ptr(i32, g), g), g)
    val cap   = p.StructDef(sym("Capture"), Nil, List(named("pp", pp), named("ppp", ppp)), Nil)
    val thisN = named(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(sym("Capture"), Nil), g))
    val in    = program(entry(args = List(p.Arg(thisN))), defs = List(cap))
    val out   = Mirror()(in, PassTest.NoopLog)

    def calls(f: p.Function): List[(String, Long)] = {
      def go(ss: List[p.Stmt]): List[(String, Long)] = ss.flatMap {
        case p.Stmt.Var(_, Some(p.Expr.ForeignCall(n, args, _)), _) =>
          val depth = args.collectFirst { case p.Term.IntU64Const(d) => d }.getOrElse(-1L)
          List(n -> depth)
        case p.Stmt.Cond(_, t, e) => go(t) ++ go(e)
        case _                    => Nil
      }
      go(f.body)
    }
    val m    = calls(out.functions.find(_.name.fqn.last == Mirror.PreludeName).get)
    val deep = m.filter(_._1 == RuntimeAbi.SmaEnsureDeep).map(_._2).sorted
    assertEquals(deep, List(1L, 2L))
  }

  test("reads back a pointee struct's pointers only when the pointee has bytes") {
    val g    = p.Type.Space.Global
    val i32p = p.Type.Ptr(p.Type.IntS32, g)
    val node = p.StructDef(sym("Node"), Nil, List(named("q", i32p)), Nil)
    val capture =
      p.StructDef(sym("Capture"), Nil, List(named("items", p.Type.Ptr(p.Type.Struct(sym("Node"), Nil), g))), Nil)
    val in = program(
      entry(args = List(arg(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(sym("Capture"), Nil), g)))),
      defs = List(capture, node)
    )
    val out      = Mirror()(in, PassTest.NoopLog)
    val unmirror = out.functions.find(_.name.fqn.last == Mirror.PostludeName).get

    def calls(ss: List[p.Stmt], underCond: Boolean): List[(String, Boolean)] = ss.flatMap {
      case p.Stmt.Var(_, Some(p.Expr.ForeignCall(n, _, _)), _) => List(n -> underCond)
      case p.Stmt.Cond(_, t, e)                                => calls(t, true) ++ calls(e, true)
      case _                                                   => Nil
    }
    def guarded(name: String, c: List[(String, Boolean)]) = c.filter(_._1 == name).map(_._2)

    val u = calls(unmirror.body, underCond = false)
    assertEquals(u.count(_._1 == RuntimeAbi.SmaPointeeSize), 1)
    assertEquals(guarded(RuntimeAbi.SmaReadAlloc, u), List(true))
  }

  test("walks a tagged union's pointer arm only while its discriminant selects it") {
    val g       = p.Type.Space.Global
    val i32p    = p.Type.Ptr(p.Type.IntS32, g)
    val thisN   = named(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(sym("Capture"), Nil), g))
    val members = List(named("data", i32p), named("inl", p.Type.Arr(p.Type.IntS8, 24, g)))

    def prelude(tag: Option[p.UnionTag]): p.Function = {
      val rep = p.StructDef(sym("Rep"), Nil, members, Nil, isUnion = true, unionTag = tag)
      val cap = p.StructDef(sym("Capture"), Nil, List(named("rep", p.Type.Struct(sym("Rep"), Nil))), Nil)
      val in  = program(entry(args = List(p.Arg(thisN))), defs = List(cap, rep))
      Mirror()(in, PassTest.NoopLog).functions.find(_.name.fqn.last == Mirror.PreludeName).get
    }
    def ensures(ss: List[p.Stmt]): Int = ss.map {
      case p.Stmt.Var(_, Some(p.Expr.ForeignCall(n, _, _)), _) if n.startsWith(RuntimeAbi.SmaEnsure) => 1
      case p.Stmt.Cond(_, t, e) => ensures(t) + ensures(e)
      case _                    => 0
    }.sum
    def guarded(ss: List[p.Stmt]): Int = ss.map {
      case p.Stmt.Cond(p.Term.Select(n, _, _), t, _) if n.symbol.endsWith("#tag_live") => ensures(t)
      case _                                                                           => 0
    }.sum

    val untagged = prelude(None)
    assertEquals(ensures(untagged.body), 1)
    assertEquals(guarded(untagged.body), 0)

    for (test <- List(p.UnionTag.Test.Eq, p.UnionTag.Test.Ne, p.UnionTag.Test.Lt, p.UnionTag.Test.Ge)) {
      val tagged = prelude(Some(p.UnionTag(24, 8, -1L, 16L, test)))
      assertEquals(ensures(tagged.body), 1)
      assertEquals(guarded(tagged.body), 1)
    }
  }

  test("walks every element of an inline array of pointer-bearing structs") {
    val g    = p.Type.Space.Global
    val i32p = p.Type.Ptr(p.Type.IntS32, g)
    val slot = p.StructDef(sym("Slot"), Nil, List(named("data", i32p)), Nil)
    val cap =
      p.StructDef(sym("Capture"), Nil, List(named("slot", p.Type.Arr(p.Type.Struct(sym("Slot"), Nil), 3, g))), Nil)
    val thisN = named(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(sym("Capture"), Nil), g))
    val in    = program(entry(args = List(p.Arg(thisN))), defs = List(cap, slot))
    val out   = Mirror()(in, PassTest.NoopLog)

    def calls(f: p.Function): List[(String, List[p.Term])] = {
      def go(ss: List[p.Stmt]): List[(String, List[p.Term])] = ss.flatMap {
        case p.Stmt.Var(_, Some(p.Expr.ForeignCall(n, args, _)), _) => List(n -> args)
        case p.Stmt.Cond(_, t, e)                                   => go(t) ++ go(e)
        case p.Stmt.ForRange(_, _, _, _, body)                      => go(body)
        case _                                                      => Nil
      }
      go(f.body)
    }
    def ranges(ss: List[p.Stmt]): List[p.Stmt.ForRange] = ss.flatMap {
      case f: p.Stmt.ForRange   => f :: ranges(f.body)
      case p.Stmt.Cond(_, t, e) => ranges(t) ++ ranges(e)
      case _                    => Nil
    }
    val prelude  = out.functions.find(_.name.fqn.last == Mirror.PreludeName).get
    val postlude = out.functions.find(_.name.fqn.last == Mirror.PostludeName).get
    val m        = calls(prelude)
    val u        = calls(postlude)

    assertEquals(m.count(_._1.startsWith(RuntimeAbi.SmaEnsure)), 1)
    assertEquals(m.count(_._1 == RuntimeAbi.SmaPatch), 1)
    assertEquals(u.count(_._1 == RuntimeAbi.SmaReadAlloc), 1)

    val loops = ranges(prelude.body)
    assertEquals(loops.size, 1)
    val loop = loops.head
    assertEquals(loop.ubExcl, p.Term.IntU64Const(3L))
    assertEquals(loop.step, p.Term.IntU64Const(1L))

    def allStmts(ss: List[p.Stmt]): List[p.Stmt] = ss.flatMap {
      case s @ p.Stmt.Cond(_, t, e)              => s :: (allStmts(t) ++ allStmts(e))
      case s @ p.Stmt.ForRange(_, _, _, _, body) => s :: allStmts(body)
      case s                                     => List(s)
    }
    def termNames(term: p.Term): Set[p.Named] = term match {
      case p.Term.Select(n, _, _) => Set(n)
      case _                      => Set.empty
    }
    def exprNames(expr: p.Expr): Set[p.Named] = expr match {
      case p.Expr.IntrOp(p.Intr.Add(a, b, _)) => termNames(a) ++ termNames(b)
      case p.Expr.IntrOp(p.Intr.Mul(a, b, _)) => termNames(a) ++ termNames(b)
      case p.Expr.Alias(t)                    => termNames(t)
      case p.Expr.Cast(t, _)                  => termNames(t)
      case p.Expr.RefTo(lhs, idx, _, _, _)    => termNames(lhs) ++ idx.toSet.flatMap(termNames)
      case _                                  => Set.empty
    }
    val defs = allStmts(prelude.body).collect { case p.Stmt.Var(n, Some(e), _) => n -> e }.toMap
    def closure(names: Set[p.Named]): Set[p.Named] = {
      var seen     = names
      var frontier = names
      while (frontier.nonEmpty) {
        val next = frontier.flatMap(n => defs.get(n).toList.flatMap(exprNames)) -- seen
        seen ++= next
        frontier = next
      }
      seen
    }

    val patchOffset = m.collectFirst { case (RuntimeAbi.SmaPatch, args) => args(1) }.get
    val stride = allStmts(prelude.body).collectFirst {
      case p.Stmt.Var(n, Some(p.Expr.IntrOp(p.Intr.Mul(a, p.Term.IntU64Const(v), _))), _)
          if termNames(a).contains(loop.induction) =>
        n -> v
    }.get
    assertEquals(stride._2, 8L)
    val offsetNames = closure(termNames(patchOffset))
    assert(offsetNames.contains(stride._1))
    assert(offsetNames.contains(loop.induction))

    val elementIndexed = allStmts(prelude.body).collect {
      case p.Stmt.Var(_, Some(p.Expr.RefTo(_, Some(idx), _, _, _)), _) => termNames(idx).contains(loop.induction)
    }
    assertEquals(elementIndexed, List(true))
  }

  test("walks every element of an inline array of pointers") {
    val g     = p.Type.Space.Global
    val i32p  = p.Type.Ptr(p.Type.IntS32, g)
    val cap   = p.StructDef(sym("Capture"), Nil, List(named("slot", p.Type.Arr(i32p, 3, g))), Nil)
    val thisN = named(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(sym("Capture"), Nil), g))
    val in    = program(entry(args = List(p.Arg(thisN))), defs = List(cap))
    val out   = Mirror()(in, PassTest.NoopLog)

    def calls(f: p.Function): List[String] = {
      def go(ss: List[p.Stmt]): List[String] = ss.flatMap {
        case p.Stmt.Var(_, Some(p.Expr.ForeignCall(n, _, _)), _) => List(n)
        case p.Stmt.Cond(_, t, e)                                => go(t) ++ go(e)
        case p.Stmt.ForRange(_, _, ub, _, body) =>
          go(body) ::: (ub match {
            case p.Term.IntU64Const(v) => List(s"ub=$v")
            case _                     => Nil
          })
        case _ => Nil
      }
      go(f.body)
    }
    val m = calls(out.functions.find(_.name.fqn.last == Mirror.PreludeName).get)
    val u = calls(out.functions.find(_.name.fqn.last == Mirror.PostludeName).get)

    assertEquals(m.count(_.startsWith(RuntimeAbi.SmaEnsure)), 1)
    assertEquals(m.count(_ == RuntimeAbi.SmaPatch), 1)
    assertEquals(u.count(_ == RuntimeAbi.SmaReadAlloc), 1)
    assertEquals(u.count(_ == RuntimeAbi.SmaReadSlot), 1)
    assertEquals(m.filter(_.startsWith("ub=")), List("ub=3"))

    def derefLoads(ss: List[p.Stmt]): List[p.Stmt] = ss.flatMap {
      case s @ p.Stmt.Var(_, Some(p.Expr.Alias(p.Term.Select(_, List(p.PathStep.Deref), _))), _) => List(s)
      case p.Stmt.Cond(_, t, e)              => derefLoads(t) ++ derefLoads(e)
      case p.Stmt.ForRange(_, _, _, _, body) => derefLoads(body)
      case _                                 => Nil
    }
    assertEquals(derefLoads(out.functions.find(_.name.fqn.last == Mirror.PreludeName).get.body).size, 1)
  }

  test("emits no read-back for a read-only inline array member") {
    val g = p.Type.Space.Global
    val cap =
      p.StructDef(
        sym("Capture"),
        Nil,
        List(named("slot", p.Type.Arr(p.Type.Ptr(p.Type.IntS32, g), 3, g))),
        Nil,
        readOnlyMembers = List("slot")
      )
    val thisN = named(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(sym("Capture"), Nil), g))
    val in    = program(entry(args = List(p.Arg(thisN))), defs = List(cap))
    val out   = Mirror()(in, PassTest.NoopLog)

    def calls(f: p.Function): List[String] = {
      def go(ss: List[p.Stmt]): List[String] = ss.flatMap {
        case p.Stmt.Var(_, Some(p.Expr.ForeignCall(n, _, _)), _) => List(n)
        case p.Stmt.Cond(_, t, e)                                => go(t) ++ go(e)
        case p.Stmt.ForRange(_, _, _, _, body)                   => go(body)
        case _                                                   => Nil
      }
      go(f.body)
    }
    val m = calls(out.functions.find(_.name.fqn.last == Mirror.PreludeName).get)
    val u = calls(out.functions.find(_.name.fqn.last == Mirror.PostludeName).get)

    assertEquals(m.filter(_.startsWith(RuntimeAbi.SmaEnsure)), List(RuntimeAbi.SmaEnsureMinRO))
    assertEquals(m.count(_ == RuntimeAbi.SmaPatch), 1)
    assertEquals(u.count(_.startsWith("polyrt_sma_read")), 0)
  }

  test("emits one loop instead of straight-line calls for a large inline pointer array") {
    val g = p.Type.Space.Global
    val cap =
      p.StructDef(sym("Capture"), Nil, List(named("slot", p.Type.Arr(p.Type.Ptr(p.Type.IntS32, g), 65536, g))), Nil)
    val thisN = named(p.Conventions.ThisReceiver, p.Type.Ptr(p.Type.Struct(sym("Capture"), Nil), g))
    val in    = program(entry(args = List(p.Arg(thisN))), defs = List(cap))
    val out   = Mirror()(in, PassTest.NoopLog)

    def calls(f: p.Function): List[String] = {
      def go(ss: List[p.Stmt]): List[String] = ss.flatMap {
        case p.Stmt.Var(_, Some(p.Expr.ForeignCall(n, _, _)), _) => List(n)
        case p.Stmt.Cond(_, t, e)                                => go(t) ++ go(e)
        case p.Stmt.ForRange(_, _, _, _, body)                   => go(body)
        case _                                                   => Nil
      }
      go(f.body)
    }
    val m = calls(out.functions.find(_.name.fqn.last == Mirror.PreludeName).get)
    val u = calls(out.functions.find(_.name.fqn.last == Mirror.PostludeName).get)

    assertEquals(m.count(_.startsWith(RuntimeAbi.SmaEnsure)), 1)
    assertEquals(m.count(_ == RuntimeAbi.SmaPatch), 1)
    assertEquals(u.count(_ == RuntimeAbi.SmaReadAlloc), 1)
  }
}
