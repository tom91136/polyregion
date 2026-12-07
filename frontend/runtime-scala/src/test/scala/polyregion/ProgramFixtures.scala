package polyregion

import polyregion.ast.PolyAST as p
import polyregion.jvm.compiler as ct
import polyregion.jvm.runtime as rt

@SuppressWarnings(Array("scalafix:FilenameConventions.top-level-filename"))
object DeviceRow {

  def all: List[DeviceRow] = {
    val devices = rt.Context.platforms().flatMap(_.devices)
    val host = DeviceRow(
      "host",
      devices.find(d => d.platformKind == 1 && d.moduleFormat == 2),
      ct.Target.LLVM_HOST,
      "native"
    )
    val nvidia = devices.find(d => d.platformKind == 2 && d.cudaArchitectureMajor > 0)
    val arch   = nvidia.fold("sm_80")(d => s"sm_${d.cudaArchitectureMajor}${d.cudaArchitectureMinor}")
    List(host, DeviceRow("nvidia", nvidia, ct.Target.LLVM_NVPTX64, arch))
  }
}

case class DeviceRow(label: String, device: Option[rt.DeviceInfo], target: ct.Target, arch: String)

object ProgramFixtures {

  @SuppressWarnings(Array("scalafix:PublicSignatures.tuple-type"))
  def select(tpe: p.Type, n: String): (p.Named, p.Term.Select) = {
    val named = p.Named(n, tpe)
    named -> p.Term.Select(named, Nil, tpe)
  }

  def entry(
      name: String,
      args: List[p.Named],
      body: List[p.Stmt],
      affinity: p.Function.Affinity,
      convention: p.CallConvention
  ): p.Program =
    p.Program(
      Some(
        p.Function(
          p.FunctionDecl(p.Sym(name), Nil, None, args.map(p.Arg(_)), Nil, Nil, p.Type.Unit0, affinity),
          body,
          p.Function.Visibility.Exported,
          p.Function.FpMode.Relaxed,
          convention
        )
      ),
      Nil,
      Nil
    )

  def offloadEntry(name: String, args: List[p.Named], body: List[p.Stmt]): p.Program =
    entry(name, args, body, p.Function.Affinity.Offload, p.CallConvention.OffloadEntry)
}
