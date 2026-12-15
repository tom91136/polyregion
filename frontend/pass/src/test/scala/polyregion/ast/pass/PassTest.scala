package polyregion.ast.pass

import java.nio.charset.StandardCharsets

import polyregion.ast.{PolyAST as p, *}

object PassTest {

  def errorMessage(vm: Interpreter.Vm, err: Long, limit: Int = Int.MaxValue): String = String(
    Iterator
      .from(4)
      .take(limit)
      .map(o => vm.load(err + o, p.Type.IntU8) match { case Interpreter.V.I(v) => v.toInt; case _ => 0 })
      .takeWhile(_ != 0)
      .map(_.toByte)
      .toArray,
    StandardCharsets.UTF_8
  )

  def sym(parts: String*): p.Sym                                = p.Sym(parts.toList)
  def named(name: String, tpe: p.Type = p.Type.IntS32): p.Named = p.Named(name, tpe)
  def arg(name: String, tpe: p.Type = p.Type.IntS32): p.Arg     = p.Arg(named(name, tpe))

  def raise(value: p.Term, sourceName: String, cleanup: List[p.Stmt] = Nil): p.Stmt.Raise =
    p.Stmt.Raise(value, p.ExceptionKind(value.tpe, sourceName), cleanup)

  def remoteLaunch(
      kernel: p.Term,
      args: List[p.Term] = Nil,
      tpeArgs: List[p.Type] = Nil,
      context: p.Term = p.Term.NullPtrConst(p.Type.IntU8, p.Type.Space.Global, p.Region.Opaque),
      shmem: p.Term = p.Term.IntU32Const(0)
  ): p.Spec.RemoteLaunch = {
    val dim = p.Term.IntU32Const(1)
    p.Spec.RemoteLaunch(
      context,
      kernel,
      tpeArgs,
      gridX = dim,
      gridY = dim,
      gridZ = dim,
      blockX = dim,
      blockY = dim,
      blockZ = dim,
      shmem,
      args
    )
  }

  def handler(
      caught: Option[p.Type],
      binder: Option[p.Named],
      body: List[p.Stmt],
      sourceName: Option[String]
  ): p.Handler =
    p.Handler(caught.zip(sourceName).map(p.ExceptionKind.apply), binder, body)

  def intHandler(binder: Option[p.Named], body: List[p.Stmt]): p.Handler =
    handler(Some(p.Type.IntS32), binder, body, Some("int"))

  def longHandler(body: List[p.Stmt]): p.Handler =
    handler(Some(p.Type.IntS64), None, body, Some("long"))

  def selectT(n: p.Named): p.Term.Select                                = p.Term.Select(n, Nil, n.tpe)
  def selectT(name: String, tpe: p.Type = p.Type.IntS32): p.Term.Select = selectT(named(name, tpe))
  def select(n: p.Named): p.Expr                                        = p.Expr.Alias(selectT(n))
  def select(name: String, tpe: p.Type = p.Type.IntS32): p.Expr         = select(named(name, tpe))

  def fieldOf(root: p.Named)(name: String, t: p.Type): p.Term.Select =
    p.Term.Select(root, List(p.PathStep.Field(name)), t)

  def fn(
      name: String,
      args: List[p.Arg] = Nil,
      rtn: p.Type = p.Type.Unit0,
      body: List[p.Stmt] = List(p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))),
      tpeVars: List[String] = Nil,
      moduleCaptures: List[p.Arg] = Nil,
      termCaptures: List[p.Arg] = Nil,
      visibility: p.Function.Visibility = p.Function.Visibility.Exported,
      convention: p.CallConvention = p.CallConvention.RegularCall
  ): p.Function =
    p.Function(
      p.FunctionDecl(
        sym(name),
        tpeVars.map(p.Type.Var(_)),
        None,
        args,
        moduleCaptures,
        termCaptures,
        rtn,
        p.Function.Affinity.Offload
      ),
      body,
      visibility,
      p.Function.FpMode.Relaxed,
      convention
    )

  def entry(
      args: List[p.Arg] = Nil,
      body: List[p.Stmt] = List(p.Stmt.Return(p.Expr.Alias(p.Term.Unit0Const))),
      moduleCaptures: List[p.Arg] = Nil,
      termCaptures: List[p.Arg] = Nil
  ): p.Function =
    fn(
      p.Conventions.EntryName,
      args,
      p.Type.Unit0,
      body,
      Nil,
      moduleCaptures,
      termCaptures,
      convention = p.CallConvention.OffloadEntry
    )

  def program(
      entry: p.Function,
      functions: List[p.Function] = Nil,
      defs: List[p.StructDef] = Nil
  ): p.Program = p.Program(Some(entry), functions, defs)

  def program(entry: Option[p.Function], functions: List[p.Function], defs: List[p.StructDef]): p.Program =
    p.Program(entry, functions, defs)
  def program(entry: Option[p.Function], defs: List[p.StructDef]): p.Program = p.Program(entry, Nil, defs)

  extension (entry: Option[p.Function]) {
    def required: p.Function        = entry.getOrElse(throw AssertionError("expected program entry"))
    def args: List[p.Arg]           = required.args
    def moduleCaptures: List[p.Arg] = required.moduleCaptures
    def body: List[p.Stmt]          = required.body
  }
}
