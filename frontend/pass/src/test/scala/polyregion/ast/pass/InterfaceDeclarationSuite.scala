package polyregion.ast.pass

import polyregion.ast.{
  MsgPack,
  PolyAST as p,
  ProgramLinker,
  modifyDecl,
  remapArgs,
  signature,
  validate,
  validateInterfaceDeclaration
}
import polyregion.ast.Traversal.*

@SuppressWarnings(Array("bonsai:repeated-expression"))
class InterfaceDeclarationSuite extends munit.FunSuite {

  extension (decl: p.FunctionDecl) {
    private def matches(signature: ProgramLinker.CallSignature, callerDecls: List[p.FunctionDecl]) =
      ProgramLinker.matchCall(decl, signature, callerDecls)
    private def conformsTo(publicDecl: p.FunctionDecl) = ProgramLinker.matchImplementation(decl, publicDecl)
  }

  extension (pkg: p.Package) {
    private def resolve(
        signature: ProgramLinker.CallSignature,
        callerDecls: List[p.FunctionDecl],
        capabilities: Set[String],
        typeSizes: Map[p.Type, Int]
    ) = ProgramLinker.resolve(pkg, signature, callerDecls, capabilities, typeSizes)
    private def unfit(
        signature: ProgramLinker.CallSignature,
        callerDecls: List[p.FunctionDecl],
        capabilities: Set[String],
        typeSizes: Map[p.Type, Int]
    ) = ProgramLinker.resolution(pkg, signature, callerDecls, capabilities, typeSizes).left.map(_.unfit)
  }

  private def transformDecl = {
    val t = p.Type.Var("T")
    val n = p.Arg(p.Named("n", p.Type.IntS32))
    val in = p.Arg(
      p.Named("in", p.Type.Ptr(t, p.Type.Space.Global)),
      boundary = Some(
        p.Arg.Boundary(
          p.Arg.Access.Read,
          p.Arg.Extent.Elements(p.Arg.SizeExpr.Param(2))
        )
      )
    )
    val out = p.Arg(
      p.Named("out", p.Type.Ptr(t, p.Type.Space.Global)),
      boundary = Some(
        p.Arg.Boundary(
          p.Arg.Access.Write,
          p.Arg.Extent.Elements(p.Arg.SizeExpr.Param(2))
        )
      )
    )
    val op = p.Arg(p.Named("op", p.Type.Exec(Nil, List(t), t)))
    p.FunctionDecl(
      p.Sym(List("foo", "transform")),
      List(p.Type.Var("T")),
      None,
      List(in, out, n, op),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )
  }

  test("a generic callable boundary round-trips as a bodyless declaration") {
    import p.repr

    val decl = transformDecl

    assertEquals(MsgPack.decode[p.FunctionDecl](MsgPack.encode(decl)), Right(decl))

    val library = p.Interface(p.Sym(List("foo")), List(decl))
    assertEquals(MsgPack.decode[p.Interface](MsgPack.encode(library)), Right(library))
    assertEquals(library.declarations, List(decl))
    assertNotEquals(
      decl.args.head.repr,
      decl.args.head.copy(boundary = decl.args.head.boundary.map(_.copy(access = p.Arg.Access.Write))).repr
    )
    assert(decl.repr.contains("affinity=Host"))
    assert(library.repr.contains("read elements(arg[2])"))
  }

  test("a function composes its callable declaration") {
    val decl = transformDecl
    val fn = p.Function(
      decl,
      List(p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))),
      p.Function.Visibility.Internal,
      p.Function.FpMode.Relaxed,
      p.CallConvention.RegularCall
    )
    val renamed = fn.modifyDecl(_.copy(name = p.Sym(List("foo", "renamed"))))
    val call = ProgramLinker.CallSignature(
      decl.name,
      List(p.Type.Float32),
      None,
      List(p.Type.IntS32),
      p.Type.Unit0
    )

    assertEquals(fn.decl, decl)
    assertEquals(fn.signature, decl.signature)
    assertEquals(renamed.name, p.Sym(List("foo", "renamed")))
    assertEquals(renamed.decl.args, decl.args)
    assertEquals(call.tpeArgs, List(p.Type.Float32))
    assertEquals(MsgPack.decode[p.Function](MsgPack.encode(fn)), Right(fn))
  }

  test("an interface-backed package round-trips implementation metadata and an entryless program") {
    val declaration = transformDecl
    val implementation = p.Function(
      declaration.copy(
        name = p.Sym("foo.implementation.transform"),
        tpeVars = List(p.Type.Var("Element", Some(4)))
      ),
      List(p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))),
      p.Function.Visibility.Exported,
      p.Function.FpMode.Relaxed,
      convention = p.CallConvention.OffloadEntry,
      implements = Some(declaration.name),
      requiredCapabilities = List("subgroup.shuffle")
    )
    val pkg = p.Package(
      p.Interface(p.Sym("foo"), List(declaration), List(p.MetaEntry("source", "vendor-neutral"))),
      p.Program(None, List(implementation), Nil)
    )

    assertEquals(MsgPack.decode[p.Package](MsgPack.encode(pkg)), Right(pkg))
    assertEquals(pkg.program.entry, None)
    assertEquals(implementation.convention, p.CallConvention.OffloadEntry)
    assertEquals(implementation.implements, Some(declaration.name))
    assertEquals(implementation.requiredCapabilities, List("subgroup.shuffle"))
    assertEquals(implementation.tpeVars.head.exactSizeInBytes, Some(4))
  }

  test("constrained binders and minimum extents validate and round-trip") {
    val constrainedBinder: p.Type.Var = p.Type.Var("T", Some(4))
    val constrainedBase = transformDecl
      .modifyAll[p.Type] {
        case p.Type.Var("T", _) => constrainedBinder
        case other              => other
      }
      .copy(tpeVars = List(constrainedBinder))
    val constrained = constrainedBase.copy(
      args = constrainedBase.args.updated(
        0,
        constrainedBase.args.head.copy(boundary =
          Some(
            p.Arg.Boundary(
              p.Arg.Access.Read,
              p.Arg.Extent.Elements(p.Arg.SizeExpr.Min(p.Arg.SizeExpr.Param(2), p.Arg.SizeExpr.Const(64)))
            )
          )
        )
      )
    )
    val invalidCallable = constrained.copy(args =
      constrained.args :+ p.Arg(
        p.Named("bad", p.Type.Exec(List(p.Type.Var("E", Some(4))), List(p.Type.Var("E")), p.Type.Unit0))
      )
    )
    val mismatchedCallable = constrained.copy(args =
      constrained.args :+ p.Arg(
        p.Named("bad", p.Type.Exec(List(p.Type.Var("E")), List(p.Type.Var("E", Some(4))), p.Type.Unit0))
      )
    )
    val shadowedCallable = constrained.copy(args =
      constrained.args :+ p.Arg(
        p.Named("shadowed", p.Type.Exec(List(p.Type.Var("T")), List(p.Type.Var("T")), p.Type.Unit0))
      )
    )

    assertEquals(constrained.validate, Nil)
    assertEquals(MsgPack.decode[p.FunctionDecl](MsgPack.encode(constrained)), Right(constrained))
    assert(invalidCallable.validate.exists(_.contains("cannot have an exact-size constraint")))
    assert(invalidCallable.validate.exists(_.contains("differs from its binder")))
    assert(mismatchedCallable.validate.exists(_.contains("differs from its binder")))
    assertEquals(shadowedCallable.validate, Nil)
  }

  test("function traversal includes declaration types") {
    val decl = transformDecl
    val fn = p.Function(
      decl,
      List(p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))),
      p.Function.Visibility.Internal,
      p.Function.FpMode.Relaxed,
      p.CallConvention.RegularCall
    )
    val rewritten = fn.modifyAll[p.Type] {
      case p.Type.Var("T", _) => p.Type.Float64
      case other              => other
    }

    assert(fn.collectAll[p.Type].contains(p.Type.Var("T")))
    assertEquals(rewritten.args.head.named.tpe, p.Type.Ptr(p.Type.Float64, p.Type.Space.Global))
  }

  test("argument rewrites preserve positional extents") {
    val decl    = transformDecl
    val error   = p.Arg(p.Named("#error", p.Type.Ptr(p.Type.IntS8, p.Type.Space.Global)))
    val shifted = decl.remapArgs(error :: decl.args)

    assertEquals(
      shifted.args(1).boundary.map(_.extent),
      Some(p.Arg.Extent.Elements(p.Arg.SizeExpr.Param(3)))
    )
    intercept[IllegalArgumentException](decl.remapArgs(decl.args.patch(2, Nil, 1)))
  }

  test("wire-shape changes advance plugin ABI versions") {
    assertEquals(p.PolyPassAbi.Version, 2)
    assertEquals(p.PolyJitAbi.Version, 3)
  }

  test("extent expressions represent a combined output capacity") {
    val extent = p.Arg.Extent.Elements(
      p.Arg.SizeExpr.Add(p.Arg.SizeExpr.Param(1), p.Arg.SizeExpr.Param(3))
    )

    assertEquals(
      extent,
      p.Arg.Extent.Elements(p.Arg.SizeExpr.Add(p.Arg.SizeExpr.Param(1), p.Arg.SizeExpr.Param(3)))
    )
  }

  test("result-bounded extents validate against access, return type, and position") {
    val pointer = p.Type.Ptr(p.Type.IntS32, p.Type.Space.Global)
    def declaration(access: p.Arg.Access, size: p.Arg.SizeExpr, rtn: p.Type) = p.FunctionDecl(
      p.Sym("library.filter"),
      Nil,
      None,
      List(
        p.Arg(
          p.Named("out", pointer),
          boundary = Some(p.Arg.Boundary(access, p.Arg.Extent.Elements(size)))
        ),
        p.Arg(p.Named("n", p.Type.IntS32))
      ),
      Nil,
      Nil,
      rtn,
      p.Function.Affinity.Host
    )
    val result = p.Arg.SizeExpr.Result(p.Arg.SizeExpr.Param(1))

    assertEquals(declaration(p.Arg.Access.Write, result, p.Type.IntS32).validate, Nil)
    assert(declaration(p.Arg.Access.ReadWrite, result, p.Type.IntS32).validate.exists(_.contains("not write-only")))
    assert(declaration(p.Arg.Access.Read, result, p.Type.IntS32).validate.exists(_.contains("not write-only")))
    assert(declaration(p.Arg.Access.Write, result, p.Type.Unit0).validate.exists(_.contains("integral return type")))
    assert(declaration(p.Arg.Access.Write, result, p.Type.Bool1).validate.exists(_.contains("integral return type")))
    assert(
      declaration(p.Arg.Access.Write, p.Arg.SizeExpr.Min(result, p.Arg.SizeExpr.Const(8)), p.Type.IntS32).validate
        .exists(_.contains("not the outermost"))
    )
    assert(
      declaration(p.Arg.Access.Write, p.Arg.SizeExpr.Result(result), p.Type.IntS32).validate
        .exists(_.contains("not the outermost"))
    )
    assert(
      declaration(p.Arg.Access.Write, p.Arg.SizeExpr.Result(p.Arg.SizeExpr.Param(7)), p.Type.IntS32).validate
        .exists(_.contains("out of range"))
    )
  }

  test("remapping arguments rewrites the bound of a result-bounded extent") {
    val pointer = p.Type.Ptr(p.Type.IntS32, p.Type.Space.Global)
    val dropped = p.Arg(p.Named("unused", p.Type.IntS32))
    val count   = p.Arg(p.Named("n", p.Type.IntS32))
    val out = p.Arg(
      p.Named("out", pointer),
      boundary = Some(
        p.Arg.Boundary(
          p.Arg.Access.Write,
          p.Arg.Extent.Elements(p.Arg.SizeExpr.Result(p.Arg.SizeExpr.Param(2)))
        )
      )
    )
    val decl = p.FunctionDecl(
      p.Sym("library.filter"),
      Nil,
      None,
      List(dropped, out, count),
      Nil,
      Nil,
      p.Type.IntS32,
      p.Function.Affinity.Host
    )
    val remapped = decl.remapArgs(List(out, count))
    assertEquals(
      remapped.args.head.boundary.map(_.extent),
      Some(p.Arg.Extent.Elements(p.Arg.SizeExpr.Result(p.Arg.SizeExpr.Param(1))))
    )
  }

  test("declaration validation rejects non-pointer boundaries and invalid extents") {
    val decl            = transformDecl
    val invalidBoundary = decl.copy(args = decl.args.updated(2, decl.args(2).copy(boundary = decl.args.head.boundary)))
    val invalidExtent = decl.copy(args =
      decl.args.updated(
        0,
        decl.args.head.copy(boundary =
          Some(
            p.Arg.Boundary(p.Arg.Access.Read, p.Arg.Extent.Elements(p.Arg.SizeExpr.Param(9)))
          )
        )
      )
    )
    val callableExtent = decl.copy(args =
      decl.args.updated(
        0,
        decl.args.head.copy(boundary =
          Some(
            p.Arg.Boundary(p.Arg.Access.Read, p.Arg.Extent.Elements(p.Arg.SizeExpr.Param(3)))
          )
        )
      )
    )

    assert(invalidBoundary.validate.exists(_.contains("not a pointer")))
    assert(invalidExtent.validate.exists(_.contains("out of range")))
    assert(callableExtent.validate.exists(_.contains("integral scalar")))
  }

  test("declaration validation rejects duplicate parameter symbols across parameter kinds") {
    val receiver = p.Arg(p.Named("x", p.Type.IntS32))
    val decl = p.FunctionDecl(
      p.Sym("foo.duplicate"),
      Nil,
      Some(receiver),
      List(p.Arg(p.Named("x", p.Type.IntS32))),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )

    assert(decl.validate.exists(_.contains("duplicate parameter `x`")))
  }

  test("a concrete call binds type variables and a callable by structure") {
    val decl   = transformDecl
    val f32Ptr = p.Type.Ptr(p.Type.Float32, p.Type.Space.Global)
    val lambda = p.FunctionDecl(
      p.Sym(List("caller", "lambda")),
      Nil,
      None,
      List(p.Arg(p.Named("x", p.Type.Float32))),
      Nil,
      Nil,
      p.Type.Float32,
      p.Function.Affinity.Host
    )
    val call = ProgramLinker.CallSignature(
      decl.name,
      List(p.Type.Float32),
      None,
      List(f32Ptr, f32Ptr, p.Type.IntS32, p.Type.FnRef(lambda.name)),
      p.Type.Unit0
    )

    assertEquals(
      decl.matches(call, List(lambda)),
      Right(ProgramLinker.CallMatch(Map("T" -> p.Type.Float32), Map(3 -> lambda.name)))
    )
  }

  test("a concrete call binds a closure by its call operator and keeps its environment") {
    val decl    = transformDecl
    val f32Ptr  = p.Type.Ptr(p.Type.Float32, p.Type.Space.Global)
    val closure = p.Type.Struct(p.Sym(List("caller", "Scale")), Nil)
    val call = p.FunctionDecl(
      p.Sym(List("caller", "Scale", "operator()")),
      Nil,
      Some(p.Arg(p.Named("#this", p.Type.Ptr(closure, p.Type.Space.Private)))),
      List(p.Arg(p.Named("x", p.Type.Float32))),
      Nil,
      Nil,
      p.Type.Float32,
      p.Function.Affinity.Host
    )
    val signature = ProgramLinker.CallSignature(
      decl.name,
      List(p.Type.Float32),
      None,
      List(f32Ptr, f32Ptr, p.Type.IntS32, closure),
      p.Type.Unit0
    )

    assertEquals(
      decl.matches(signature, List(call)),
      Right(ProgramLinker.CallMatch(Map("T" -> p.Type.Float32), Map(3 -> call.name), Map(3 -> closure)))
    )
  }

  test("call matching selects a callable overload by structure") {
    val decl   = transformDecl
    val f32Ptr = p.Type.Ptr(p.Type.Float32, p.Type.Space.Global)
    val name   = p.Sym(List("caller", "overloaded"))
    def callable(tpe: p.Type) = p.FunctionDecl(
      name,
      Nil,
      None,
      List(p.Arg(p.Named("x", tpe))),
      Nil,
      Nil,
      tpe,
      p.Function.Affinity.Host
    )
    val f32 = callable(p.Type.Float32)
    val call = ProgramLinker.CallSignature(
      decl.name,
      List(p.Type.Float32),
      None,
      List(f32Ptr, f32Ptr, p.Type.IntS32, p.Type.FnRef(name)),
      p.Type.Unit0
    )

    assert(decl.matches(call, List(callable(p.Type.IntS32), f32)).isRight)
    assert(
      decl
        .matches(call, List(f32, f32))
        .left
        .exists(_.exists(_.contains("2 matching declarations")))
    )
  }

  test("callback overload resolution incorporates later argument inference") {
    val t    = p.Type.Var("T")
    val name = p.Sym(List("caller", "overloaded"))
    val decl = p.FunctionDecl(
      p.Sym(List("foo", "apply")),
      List(p.Type.Var("T")),
      None,
      List(
        p.Arg(p.Named("op", p.Type.Exec(Nil, List(t), t))),
        p.Arg(p.Named("x", t))
      ),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )
    def callable(tpe: p.Type) = p.FunctionDecl(
      name,
      Nil,
      None,
      List(p.Arg(p.Named("x", tpe))),
      Nil,
      Nil,
      tpe,
      p.Function.Affinity.Host
    )
    val call = ProgramLinker.CallSignature(
      decl.name,
      Nil,
      None,
      List(p.Type.FnRef(name), p.Type.Float32),
      p.Type.Unit0
    )

    assertEquals(
      decl.matches(call, List(callable(p.Type.IntS32), callable(p.Type.Float32))),
      Right(ProgramLinker.CallMatch(Map("T" -> p.Type.Float32), Map(0 -> name)))
    )
  }

  test("ambiguous callable overloads are rejected independently") {
    val t     = p.Type.Var("T")
    val first = p.Sym(List("caller", "first"))
    val last  = p.Sym(List("caller", "last"))
    val decl = p.FunctionDecl(
      p.Sym(List("foo", "zip")),
      List(p.Type.Var("T")),
      None,
      List(
        p.Arg(p.Named("first", p.Type.Exec(Nil, List(t), t))),
        p.Arg(p.Named("last", p.Type.Exec(Nil, List(t), t)))
      ),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )
    def callable(name: p.Sym, tpe: p.Type) = p.FunctionDecl(
      name,
      Nil,
      None,
      List(p.Arg(p.Named("x", tpe))),
      Nil,
      Nil,
      tpe,
      p.Function.Affinity.Host
    )
    val call = ProgramLinker.CallSignature(
      decl.name,
      Nil,
      None,
      List(p.Type.FnRef(first), p.Type.FnRef(last)),
      p.Type.Unit0
    )

    val result = decl.matches(
      call,
      List(
        callable(first, p.Type.IntS32),
        callable(first, p.Type.Float32),
        callable(last, p.Type.Float32)
      )
    )
    assert(result.left.exists(_.exists(_.contains("has 2 matching declarations for callable `caller.first`"))), result)
  }

  test("explicit public types make callable overload checks independent") {
    val t     = p.Type.Var("T")
    val first = p.Sym(List("caller", "first"))
    val last  = p.Sym(List("caller", "last"))
    val decl = p.FunctionDecl(
      p.Sym(List("foo", "zip")),
      List(p.Type.Var("T")),
      None,
      List(
        p.Arg(p.Named("first", p.Type.Exec(Nil, List(t), t))),
        p.Arg(p.Named("last", p.Type.Exec(Nil, List(t), t)))
      ),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )
    def callable(name: p.Sym, tpe: p.Type) = p.FunctionDecl(
      name,
      Nil,
      None,
      List(p.Arg(p.Named("x", tpe))),
      Nil,
      Nil,
      tpe,
      p.Function.Affinity.Host
    )
    val call = ProgramLinker.CallSignature(
      decl.name,
      List(p.Type.Float32),
      None,
      List(p.Type.FnRef(first), p.Type.FnRef(last)),
      p.Type.Unit0
    )

    assertEquals(
      decl.matches(
        call,
        List(
          callable(first, p.Type.IntS32),
          callable(first, p.Type.Float32),
          callable(last, p.Type.Float32)
        )
      ),
      Right(ProgramLinker.CallMatch(Map("T" -> p.Type.Float32), Map(0 -> first, 1 -> last)))
    )
  }

  test("direct calls reject declarations with explicit captures") {
    val decl = transformDecl.copy(moduleCaptures = List(p.Arg(p.Named("state", p.Type.IntS32))))
    val call = ProgramLinker.CallSignature(
      decl.name,
      List(p.Type.Float32),
      None,
      List(
        p.Type.Ptr(p.Type.Float32, p.Type.Space.Global),
        p.Type.Ptr(p.Type.Float32, p.Type.Space.Global),
        p.Type.IntS32,
        p.Type.Exec(Nil, List(p.Type.Float32), p.Type.Float32)
      ),
      p.Type.Unit0
    )

    assert(
      decl
        .matches(call, Nil)
        .left
        .exists(_.contains("public declarations with explicit captures cannot be called directly"))
    )
  }

  test("an interface declaration requires pointer boundaries") {
    assertEquals(transformDecl.validateInterfaceDeclaration, Nil)

    val missingBoundary =
      transformDecl.copy(args = transformDecl.args.updated(0, transformDecl.args.head.copy(boundary = None)))
    assert(missingBoundary.validateInterfaceDeclaration.exists(_.contains("has no boundary")))
  }

  test("matching rejects a conflicting element type and callable signature") {
    val decl   = transformDecl
    val f32Ptr = p.Type.Ptr(p.Type.Float32, p.Type.Space.Global)
    val i32Ptr = p.Type.Ptr(p.Type.IntS32, p.Type.Space.Global)
    val wrongLambda = p.FunctionDecl(
      p.Sym(List("caller", "wrong")),
      Nil,
      None,
      List(p.Arg(p.Named("x", p.Type.Float32))),
      Nil,
      Nil,
      p.Type.Bool1,
      p.Function.Affinity.Host
    )
    val wrongElement = ProgramLinker.CallSignature(
      decl.name,
      List(p.Type.Float32),
      None,
      List(i32Ptr, f32Ptr, p.Type.IntS32, p.Type.FnRef(wrongLambda.name)),
      p.Type.Unit0
    )
    val wrongCallable = wrongElement.copy(args = List(f32Ptr, f32Ptr, p.Type.IntS32, p.Type.FnRef(wrongLambda.name)))

    assert(decl.matches(wrongElement, List(wrongLambda)).isLeft)
    assert(decl.matches(wrongCallable, List(wrongLambda)).isLeft)
  }

  test("matching respects callable type-variable scope and alpha-renaming") {
    val decl = transformDecl.copy(args =
      transformDecl.args.updated(
        3,
        p.Arg(p.Named("op", p.Type.Exec(List(p.Type.Var("T")), List(p.Type.Var("T")), p.Type.Var("T"))))
      )
    )
    val f32Ptr = p.Type.Ptr(p.Type.Float32, p.Type.Space.Global)
    val call = ProgramLinker.CallSignature(
      decl.name,
      List(p.Type.Float32),
      None,
      List(
        f32Ptr,
        f32Ptr,
        p.Type.IntS32,
        p.Type.Exec(List(p.Type.Var("Element")), List(p.Type.Var("Element")), p.Type.Var("Element"))
      ),
      p.Type.Unit0
    )

    assertEquals(
      decl.matches(call, Nil),
      Right(ProgramLinker.CallMatch(Map("T" -> p.Type.Float32), Map.empty))
    )
  }

  test("matching rejects declaration type variables that cannot be inferred") {
    val decl   = transformDecl.copy(tpeVars = List(p.Type.Var("T"), p.Type.Var("Unused")))
    val f32Ptr = p.Type.Ptr(p.Type.Float32, p.Type.Space.Global)
    val call = ProgramLinker.CallSignature(
      decl.name,
      Nil,
      None,
      List(
        f32Ptr,
        f32Ptr,
        p.Type.IntS32,
        p.Type.Exec(Nil, List(p.Type.Float32), p.Type.Float32)
      ),
      p.Type.Unit0
    )

    assert(
      decl
        .matches(call, Nil)
        .left
        .exists(_.contains("declaration type variable `Unused` is not bound by the signature"))
    )
  }

  test("matching resolves consistent chained type substitutions") {
    val decl = p.FunctionDecl(
      p.Sym("foo.chain"),
      List(p.Type.Var("T"), p.Type.Var("U")),
      None,
      List(p.Arg(p.Named("x", p.Type.Var("T")))),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )
    val call = ProgramLinker.CallSignature(
      decl.name,
      List(p.Type.Var("U"), p.Type.Float32),
      None,
      List(p.Type.Float32),
      p.Type.Unit0
    )

    assertEquals(
      decl.matches(call, Nil),
      Right(ProgramLinker.CallMatch(Map("T" -> p.Type.Float32, "U" -> p.Type.Float32), Map.empty))
    )
  }

  test("matching resolves a callable returned by reference") {
    val callable = p.FunctionDecl(
      p.Sym("caller.callback"),
      Nil,
      None,
      List(p.Arg(p.Named("x", p.Type.Float32))),
      Nil,
      Nil,
      p.Type.Float32,
      p.Function.Affinity.Host
    )
    val decl = p.FunctionDecl(
      p.Sym("foo.factory"),
      Nil,
      None,
      Nil,
      Nil,
      Nil,
      p.Type.Exec(Nil, List(p.Type.Float32), p.Type.Float32),
      p.Function.Affinity.Host
    )
    val call = ProgramLinker.CallSignature(decl.name, Nil, None, Nil, p.Type.FnRef(callable.name))

    assertEquals(decl.matches(call, List(callable)), Right(ProgramLinker.CallMatch(Map.empty, Map.empty)))
  }

  test("matching rejects duplicate binders in an actual callable type") {
    val expected = p.Type.Exec(
      List(p.Type.Var("A"), p.Type.Var("B")),
      List(p.Type.Var("A"), p.Type.Var("B")),
      p.Type.Unit0
    )
    val malformed = p.Type.Exec(
      List(p.Type.Var("Element"), p.Type.Var("Element")),
      List(p.Type.Var("Element"), p.Type.Var("Element")),
      p.Type.Unit0
    )
    val decl = p.FunctionDecl(
      p.Sym("foo.callable"),
      Nil,
      None,
      List(p.Arg(p.Named("op", expected))),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )
    val call = ProgramLinker.CallSignature(decl.name, Nil, None, List(malformed), p.Type.Unit0)

    assert(decl.matches(call, Nil).isLeft)
  }

  test("validation rejects malformed callable type-variable binders") {
    val duplicate = transformDecl.copy(args =
      transformDecl.args.updated(
        3,
        p.Arg(
          p.Named(
            "op",
            p.Type.Exec(
              List(p.Type.Var("Element"), p.Type.Var("Element")),
              List(p.Type.Var("Element")),
              p.Type.Var("Element")
            )
          )
        )
      )
    )
    val empty = transformDecl.copy(args =
      transformDecl.args.updated(
        3,
        p.Arg(p.Named("op", p.Type.Exec(List(p.Type.Var(" ")), List(p.Type.Var(" ")), p.Type.Var(" "))))
      )
    )

    assert(duplicate.validate.exists(_.contains("duplicate callable type variable `Element`")))
    assert(empty.validate.exists(_.contains("callable type variable 0 is empty")))
  }

  test("receiver extents validate referenced arguments") {
    val receiver = p.Arg(
      p.Named("self", p.Type.Ptr(p.Type.Float32, p.Type.Space.Global)),
      boundary = Some(
        p.Arg.Boundary(
          p.Arg.Access.Read,
          p.Arg.Extent.Elements(p.Arg.SizeExpr.Param(0))
        )
      )
    )
    val decl = p.FunctionDecl(
      p.Sym("foo.member"),
      Nil,
      Some(receiver),
      List(p.Arg(p.Named("n", p.Type.IntS32))),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )

    assertEquals(decl.validateInterfaceDeclaration, Nil)
  }

  test("implementation conformance accepts alpha-renamed direct declarations") {
    val public = transformDecl
    val impl = public.copy(
      name = p.Sym(List("implementation", "transform")),
      tpeVars = List(p.Type.Var("Element")),
      args = public.args.map(_.modifyAll[p.Type] {
        case p.Type.Var("T", _) => p.Type.Var("Element")
        case other              => other
      })
    )

    assertEquals(
      impl.conformsTo(public),
      Right(
        ProgramLinker.ImplementationMatch(
          Map("Element" -> p.Type.Var("T")),
          Map.empty,
          ProgramLinker.ImplementationResult.Direct,
          0
        )
      )
    )
  }

  test("implementation conformance keeps public type variables rigid") {
    val public = p.FunctionDecl(
      p.Sym("foo.rigid"),
      List(p.Type.Var("T")),
      None,
      List(
        p.Arg(p.Named("x", p.Type.Var("T"))),
        p.Arg(p.Named("y", p.Type.Float32))
      ),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )
    val implementation = public.copy(
      name = p.Sym("implementation.rigid"),
      args = List(
        p.Arg(p.Named("x", p.Type.Float32)),
        p.Arg(p.Named("y", p.Type.Var("T")))
      )
    )

    assert(implementation.conformsTo(public).isLeft)
  }

  test("implementation conformance does not capture public callable binders") {
    val public = p.FunctionDecl(
      p.Sym("foo.poly"),
      Nil,
      None,
      List(
        p.Arg(
          p.Named(
            "op",
            p.Type.Exec(
              List(p.Type.Var("B")),
              List(p.Type.Ptr(p.Type.Var("B"), p.Type.Space.Global)),
              p.Type.Unit0
            )
          )
        )
      ),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )
    val implementation = public.copy(
      name = p.Sym("implementation.poly"),
      tpeVars = List(p.Type.Var("E")),
      args = List(
        p.Arg(
          p.Named(
            "op",
            p.Type.Exec(List(p.Type.Var("A")), List(p.Type.Var("E")), p.Type.Unit0)
          )
        )
      )
    )

    assert(implementation.conformsTo(public).isLeft)
  }

  test("implementation conformance keeps stored public variables rigid") {
    val public = p.FunctionDecl(
      p.Sym("foo.namespaces"),
      List(p.Type.Var("B")),
      None,
      List(
        p.Arg(p.Named("x", p.Type.Var("B"))),
        p.Arg(p.Named("y", p.Type.Float32)),
        p.Arg(p.Named("z", p.Type.Float32))
      ),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )
    val implementation = public.copy(
      name = p.Sym("implementation.namespaces"),
      tpeVars = List(p.Type.Var("A"), p.Type.Var("B")),
      args = List(
        p.Arg(p.Named("x", p.Type.Var("A"))),
        p.Arg(p.Named("y", p.Type.Var("A"))),
        p.Arg(p.Named("z", p.Type.Var("B")))
      )
    )

    assert(implementation.conformsTo(public).isLeft)
  }

  test("implementation conformance makes a trailing result slot explicit") {
    val input = transformDecl.args.head.copy(boundary =
      transformDecl.args.head.boundary.map(
        _.copy(extent = p.Arg.Extent.Elements(p.Arg.SizeExpr.Param(1)))
      )
    )
    val public = transformDecl.copy(
      name = p.Sym(List("foo", "reduce")),
      args = List(input, p.Arg(p.Named("n", p.Type.IntS32))),
      rtn = p.Type.Var("T")
    )
    val result = p.Arg(
      p.Named("result", p.Type.Ptr(p.Type.Var("Element"), p.Type.Space.Global)),
      boundary = Some(
        p.Arg.Boundary(
          p.Arg.Access.Write,
          p.Arg.Extent.Elements(p.Arg.SizeExpr.Const(1))
        )
      )
    )
    val implementation = p.FunctionDecl(
      p.Sym(List("implementation", "reduce")),
      List(p.Type.Var("Element")),
      None,
      List(
        public.args.head.modifyAll[p.Type] {
          case p.Type.Var("T", _) => p.Type.Var("Element")
          case other              => other
        },
        public.args(1),
        result
      ),
      Nil,
      Nil,
      p.Type.Unit0,
      p.Function.Affinity.Host
    )

    assertEquals(
      implementation.conformsTo(public),
      Right(
        ProgramLinker.ImplementationMatch(
          Map("Element" -> p.Type.Var("T")),
          Map.empty,
          ProgramLinker.ImplementationResult.TrailingOutput(2),
          0
        )
      )
    )

    val readableResult = implementation.copy(args =
      implementation.args.updated(
        2,
        result.copy(boundary =
          result.boundary.map(
            _.copy(access = p.Arg.Access.ReadWrite)
          )
        )
      )
    )
    assert(readableResult.conformsTo(public).isLeft)
  }

  test("implementation conformance rejects a non-global trailing result") {
    val public = p.FunctionDecl(
      p.Sym("foo.value"),
      Nil,
      None,
      Nil,
      Nil,
      Nil,
      p.Type.Float32,
      p.Function.Affinity.Host
    )
    val output = p.Arg(
      p.Named("result", p.Type.Ptr(p.Type.Float32, p.Type.Space.Constant)),
      boundary = Some(
        p.Arg.Boundary(
          p.Arg.Access.Write,
          p.Arg.Extent.Elements(p.Arg.SizeExpr.Const(1))
        )
      )
    )
    val implementation = public.copy(
      name = p.Sym("implementation.value"),
      args = List(output),
      rtn = p.Type.Unit0
    )

    assert(implementation.conformsTo(public).isLeft)
  }

  test("package resolution selects an exact conforming implementation by capabilities and layout") {
    val public = transformDecl
    val f32Ptr = p.Type.Ptr(p.Type.Float32, p.Type.Space.Global)
    val lambda = p.FunctionDecl(
      p.Sym(List("caller", "lambda")),
      Nil,
      None,
      List(p.Arg(p.Named("x", p.Type.Float32))),
      Nil,
      Nil,
      p.Type.Float32,
      p.Function.Affinity.Host
    )
    val call = ProgramLinker.CallSignature(
      public.name,
      List(p.Type.Float32),
      None,
      List(f32Ptr, f32Ptr, p.Type.IntS32, p.Type.FnRef(lambda.name)),
      p.Type.Unit0
    )
    def implementation(name: String, size: Option[Int]) = {
      val element: p.Type.Var = p.Type.Var("Element", size)
      public.copy(
        name = p.Sym(List("implementation", name)),
        tpeVars = List(element),
        args = public.args.map(_.modifyAll[p.Type] {
          case p.Type.Var("T", _) => element
          case other              => other
        })
      )
    }
    def variant(decl: p.FunctionDecl, capabilities: List[String] = List("gpu")) = p.Function(
      decl,
      Nil,
      p.Function.Visibility.Exported,
      p.Function.FpMode.Relaxed,
      p.CallConvention.RegularCall,
      Some(public.name),
      capabilities
    )
    def pkgOf(implementations: List[p.Function]) = p.Package(
      p.Interface(p.Sym("foo"), List(public)),
      p.Program(None, implementations, Nil)
    )
    val w4  = variant(implementation("transform_w4", Some(4)))
    val w8  = variant(implementation("transform_w8", Some(8)))
    val pkg = pkgOf(List(w8, w4))
    assertEquals(
      MsgPack.decode[p.Package](MsgPack.encode(pkg)),
      Right(pkg)
    )

    val available = Set("gpu")
    val resolved = pkg.resolve(
      call,
      List(lambda),
      available,
      Map(p.Type.Float32 -> 4, p.Type.Float64 -> 8)
    )
    assertEquals(resolved.map(_.implementation), Right(w4))

    val fallback = variant(implementation("transform_fallback", None))
    assertEquals(
      pkgOf(List(fallback, w4))
        .resolve(call, List(lambda), available, Map(p.Type.Float32 -> 4))
        .map(_.implementation),
      Right(w4)
    )
    assertEquals(
      pkgOf(List(w4, fallback))
        .resolve(call, List(lambda), available, Map(p.Type.Float32 -> 2))
        .map(_.implementation),
      Right(fallback)
    )
    assert(
      pkgOf(List(w4))
        .resolve(call, List(lambda), available, Map(p.Type.Float32 -> 2))
        .isLeft
    )
    assertEquals(
      pkgOf(List(w4, w8)).unfit(call, List(lambda), available, Map(p.Type.Float32 -> 2)),
      Left(Some("no implementation fits `F32` of 2 bytes (sizes: 4, 8)"))
    )
    assertEquals(
      pkgOf(List(w4, variant(implementation("transform_w2", Some(2)), List("cpu"))))
        .unfit(call, List(lambda), available, Map(p.Type.Float32 -> 8)),
      Left(Some("no implementation fits `F32` of 8 bytes (sizes: 4)"))
    )
    assertEquals(
      pkg.unfit(call, List(lambda), Set.empty, Map(p.Type.Float32 -> 4)),
      Left(Some("capability not satisfied"))
    )
    assertEquals(pkgOf(List(w4)).unfit(call, List(lambda), available, Map.empty), Left(None))
    assertEquals(
      pkgOf(List(variant(implementation("transform_w0", Some(0)))))
        .unfit(call, List(lambda), available, Map(p.Type.Float32 -> 0)),
      Left(None)
    )
    assert(
      pkgOf(List(fallback, variant(implementation("transform_fallback_alt", None))))
        .resolve(call, List(lambda), available, Map(p.Type.Float32 -> 2))
        .left
        .exists(_.exists(_.contains("ambiguous")))
    )
    val nonPositive = variant(implementation("transform_w4", Some(0)))
    assertEquals(
      pkgOf(List(nonPositive, fallback))
        .resolve(call, List(lambda), available, Map(p.Type.Float32 -> 0))
        .map(_.implementation),
      Right(fallback)
    )

    val unavailable = pkg.resolve(
      call,
      List(lambda),
      Set.empty,
      Map(p.Type.Float32 -> 4)
    )
    assert(unavailable.left.exists(_.exists(_.contains("requires capability `gpu`"))))

    val ambiguous = pkgOf(List(w4, variant(implementation("transform_w4_alt", Some(4)))))
      .resolve(
        call,
        List(lambda),
        available,
        Map(p.Type.Float32 -> 4)
      )
    assert(ambiguous.left.exists(_.exists(_.contains("ambiguous"))))

    val ambiguousReversed = pkgOf(List(variant(implementation("transform_w4_alt", Some(4))), w4))
      .resolve(
        call,
        List(lambda),
        available,
        Map(p.Type.Float32 -> 4)
      )
    assertEquals(ambiguousReversed, ambiguous)

    val wrongSymbol = pkg.resolve(
      call.copy(name = p.Sym("foo.other")),
      List(lambda),
      available,
      Map(p.Type.Float32 -> 4)
    )
    assert(wrongSymbol.left.exists(_.exists(_.contains("no public declaration"))))
  }

  test("package resolution selects a public overload by call structure") {
    val name = p.Sym(List("foo", "overloaded"))
    def declaration(tpe: p.Type) = p.FunctionDecl(
      name,
      Nil,
      None,
      List(p.Arg(p.Named("x", tpe))),
      Nil,
      Nil,
      tpe,
      p.Function.Affinity.Host
    )
    val f32            = declaration(p.Type.Float32)
    val f64            = declaration(p.Type.Float64)
    val implementation = f32.copy(name = p.Sym(List("implementation", "overloaded_f32")))
    val variant =
      p.Function(
        implementation,
        Nil,
        p.Function.Visibility.Exported,
        p.Function.FpMode.Relaxed,
        p.CallConvention.RegularCall,
        Some(name)
      )
    val pkg  = p.Package(p.Interface(p.Sym("foo"), List(f64, f32)), p.Program(None, List(variant), Nil))
    val call = ProgramLinker.CallSignature(name, Nil, None, List(p.Type.Float32), p.Type.Float32)

    assertEquals(
      pkg.resolve(call, Nil, Set.empty, Map.empty).map(_.publicDeclaration),
      Right(f32)
    )
    assert(
      pkg
        .copy(interface = pkg.interface.copy(declarations = List(f32, f32)))
        .resolve(
          call,
          Nil,
          Set.empty,
          Map.empty
        )
        .left
        .exists(_.exists(_.contains("ambiguous public declaration")))
    )
  }

  test("package resolution rejects cyclic call substitutions") {
    val public   = transformDecl
    val variable = p.Type.Var("T")
    val ptr      = p.Type.Ptr(variable, p.Type.Space.Global)
    val call = ProgramLinker.CallSignature(
      public.name,
      List(variable),
      None,
      List(ptr, ptr, p.Type.IntS32, p.Type.Exec(Nil, List(variable), variable)),
      p.Type.Unit0
    )
    val implementation = public.copy(
      name = p.Sym("implementation.transform"),
      tpeVars = List(p.Type.Var("Element", Some(4))),
      args = public.args.map(_.modifyAll[p.Type] {
        case p.Type.Var("T", _) => p.Type.Var("Element", Some(4))
        case other              => other
      })
    )
    val candidate = p.Function(
      implementation,
      Nil,
      p.Function.Visibility.Exported,
      p.Function.FpMode.Relaxed,
      p.CallConvention.RegularCall,
      Some(public.name)
    )
    val result = p
      .Package(p.Interface(p.Sym("foo"), List(public)), p.Program(None, List(candidate), Nil))
      .resolve(call, Nil, Set.empty, Map.empty)

    assert(result.left.exists(_.exists(_.contains("not concrete"))))
  }
}
