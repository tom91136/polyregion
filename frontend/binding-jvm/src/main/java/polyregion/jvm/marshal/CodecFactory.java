package polyregion.jvm.marshal;

import java.nio.ByteBuffer;

@FunctionalInterface
public interface CodecFactory {
  Object create(Marshal m, ByteBuffer src, int at);
}
