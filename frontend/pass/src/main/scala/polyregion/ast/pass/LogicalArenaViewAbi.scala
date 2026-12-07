package polyregion.ast.pass

import polyregion.ast.{PolyAST as p, *}

private object LogicalArenaViewAbi {
  private val Global = p.Type.Space.Global

  val bindings: List[p.Named] =
    List(
      p.Type.IntS8,
      p.Type.IntS16,
      p.Type.IntS32,
      p.Type.IntS64,
      p.Type.Float32,
      p.Type.Float64,
      p.Type.Float16
    ).zipWithIndex
      .map((tpe, index) => p.Named(s"#av$index", p.Type.Ptr(tpe, Global)))

  val addressBinding: p.Named = bindings
    .collectFirst { case binding @ p.Named(_, p.Type.Ptr(p.Type.IntS64, p.Type.Space.Global), _) =>
      binding
    }
    .getOrElse(throw IllegalStateException("logical arena-view ABI lacks its address view"))

  def arenaAddressBindings(bound: Iterable[p.Named]): Set[String] = {
    val actual = bound.view.map(binding => binding.symbol -> binding.tpe).toMap
    Option
      .when(bindings.forall(binding => actual.get(binding.symbol).contains(binding.tpe)))(Set(addressBinding.symbol))
      .getOrElse(Set.empty)
  }
}
