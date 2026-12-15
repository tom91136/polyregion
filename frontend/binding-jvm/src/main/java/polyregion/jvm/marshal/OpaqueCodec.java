package polyregion.jvm.marshal;

import java.nio.ByteBuffer;

public final class OpaqueCodec extends Codec {

  private final TypeLayout layout;

  public OpaqueCodec(Class<?> type) {
    this(new TypeLayout(type.getName(), type.getName(), 0, 1, -1, 0, new TypeLayout.Field[0]));
  }

  public OpaqueCodec(TypeLayout layout) {
    this.layout = layout;
  }

  @Override
  public TypeLayout layout() {
    return layout;
  }

  @Override
  public void write(Marshal m, Object root, ByteBuffer dst, int at) {}

  @Override
  public void read(Marshal m, Object root, ByteBuffer src, int at) {}
}
