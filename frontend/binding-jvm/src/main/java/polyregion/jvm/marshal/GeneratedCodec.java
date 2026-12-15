package polyregion.jvm.marshal;

import java.nio.ByteBuffer;

public abstract class GeneratedCodec extends Codec {

  private final TypeLayout layout;
  private final Codecs codecs;

  protected final int[] offsets;

  protected GeneratedCodec(TypeLayout layout, Codecs codecs) {
    this.layout = layout;
    this.codecs = codecs;
    this.offsets = new int[layout.fields.length];
    for (int i = 0; i < offsets.length; i++) offsets[i] = layout.fields[i].offset;
  }

  @Override
  public final TypeLayout layout() {
    return layout;
  }

  protected final void putArray(Marshal m, Object value, ByteBuffer dst, int at, int field) {
    TypeLayout.Field f = layout.fields[field];
    dst.putLong(
        at + f.offset, value == null ? 0L : m.array(value, layout.name + "." + f.name, f.element));
  }

  protected final void putStruct(
      Marshal m, Object root, Object value, ByteBuffer dst, int at, int field) {
    TypeLayout.Field f = layout.fields[field];
    String label = layout.name + "." + f.name;
    Codec nested = codecs.nested(layout, f, value);
    m.child(root, f.name, value);
    m.inline(value, nested, dst, at + f.offset, label);
  }

  protected final void readStruct(Marshal m, Object root, ByteBuffer src, int at, int field) {
    TypeLayout.Field f = layout.fields[field];
    Object child = m.child(root, f.name);
    codecs.nested(layout, f, child).read(m, child, src, at + f.offset);
  }

  protected final void putTag(Object root, ByteBuffer dst, int at) {
    if (layout.tagOffset >= 0)
      dst.putInt(at + layout.tagOffset, codecs.tagOf(root.getClass().getName(), layout.tag));
  }

  protected static boolean getBool(ByteBuffer src, int at) {
    return src.get(at) != 0;
  }
}
