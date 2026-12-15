package polyregion.javalang;

import java.lang.invoke.SerializedLambda;
import java.util.Map;

public interface RuntimeLowering {

  final class Compiled {
    public final LaunchDescriptor descriptor;
    public final byte[] binary;

    public Compiled(LaunchDescriptor descriptor, byte[] binary) {
      this.descriptor = descriptor;
      this.binary = binary;
    }
  }

  String configuration();

  Compiled lower(SerializedLambda lambda, ClassLoader loader);

  Map<String, Compiled> lowerChain(String shape, SerializedLambda[] steps, ClassLoader loader);
}
