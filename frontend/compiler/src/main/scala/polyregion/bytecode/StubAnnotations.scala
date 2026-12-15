package polyregion.bytecode

object StubAnnotations {

  final val Interface  = "polyregion.javalang.Interface"
  final val Linearised = "polyregion.javalang.LinearisedLaunch"

  final val InterfaceDescriptor: String  = s"L${Interface.replace('.', '/')};"
  final val LinearisedDescriptor: String = s"L${Linearised.replace('.', '/')};"

  def refusal(callee: String, identity: String): String =
    s"`$callee` launches `$identity` and cannot be called inside an offload region"
}
