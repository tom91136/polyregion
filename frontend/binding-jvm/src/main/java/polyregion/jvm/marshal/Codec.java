package polyregion.jvm.marshal;

import java.nio.ByteBuffer;

public abstract class Codec {

  public abstract TypeLayout layout();

  public abstract void write(Marshal m, Object root, ByteBuffer dst, int at);

  public abstract void read(Marshal m, Object root, ByteBuffer src, int at);

  public Object construct(Marshal m, ByteBuffer src, int at) {
    return Codecs.fallbackConstruct(m, layout(), src, at);
  }
}
