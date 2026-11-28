package polyregion.javalang

import java.lang.invoke.SerializedLambda

import polyregion.jvm.runtime.PolyregionRuntimeException

class RuntimeStreamLowering extends RuntimeJit {

  override def lowerChain(
      shape: String,
      steps: Array[SerializedLambda],
      loader: ClassLoader
  ): RuntimeLowering.ChainCompiled =
    RuntimeStreams
      .compile(shape, steps.toList, loader)
      .fold(
        e => throw PolyregionRuntimeException(e.getMessage),
        compiled =>
          RuntimeLowering.ChainCompiled(
            compiled.map(_.role).toArray,
            compiled.map(_.descriptor).toArray,
            compiled.map(_.binary).toArray
          )
      )
}
