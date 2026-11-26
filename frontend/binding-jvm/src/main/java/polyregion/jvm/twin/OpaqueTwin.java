package polyregion.jvm.twin;

import java.nio.ByteBuffer;

/** A twin for an opaque host object the kernel never reads back into host fields. */
public final class OpaqueTwin extends Twin {

  private final Layout layout;

  public OpaqueTwin(Class<?> type) {
    this(new Layout(type.getName(), type.getName(), 0, 1, -1, 0, new Layout.Field[0]));
  }

  public OpaqueTwin(Layout layout) {
    this.layout = layout;
  }

  @Override
  public Layout layout() {
    return layout;
  }

  @Override
  public void write(Marshal m, Object root, ByteBuffer dst, int at) {}

  @Override
  public void read(Marshal m, Object root, ByteBuffer src, int at) {}
}
