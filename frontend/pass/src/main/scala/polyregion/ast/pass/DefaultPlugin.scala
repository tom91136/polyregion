package polyregion.ast.pass

object DefaultPlugin extends PluginEntry {
  val passNames: Vector[String] = PassRegistry.definitions.map(_.name)
}
