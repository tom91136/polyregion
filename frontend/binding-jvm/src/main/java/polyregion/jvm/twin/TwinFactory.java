package polyregion.jvm.twin;

import java.nio.ByteBuffer;

/** Builds one host object from its device image. Frontends emit these at compile time. */
@FunctionalInterface
public interface TwinFactory {
  Object create(Marshal m, ByteBuffer src, int at);
}
