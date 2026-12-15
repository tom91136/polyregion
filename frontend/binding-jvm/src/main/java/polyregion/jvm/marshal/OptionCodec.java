package polyregion.jvm.marshal;

import java.lang.reflect.InvocationTargetException;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.List;
import polyregion.jvm.Prim;

// the host Option has neither member as a field and `get` throws on None, so `get` runs only when
// defined; Option is immutable, so nothing is read back
public final class OptionCodec extends Codec {

  private static final List<String> HOST_CLASSES =
      Arrays.asList("scala.Option", "scala.Some", "scala.None$");

  private final TypeLayout layout;
  private final Codecs codecs;
  private final TypeLayout.Field definedField;
  private final TypeLayout.Field valueField;

  public OptionCodec(TypeLayout layout, Codecs codecs) {
    this.layout = layout;
    this.codecs = codecs;
    this.definedField = layout.field("defined");
    this.valueField = layout.field("value");
  }

  public static boolean handles(TypeLayout layout) {
    return HOST_CLASSES.contains(layout.className);
  }

  @Override
  public TypeLayout layout() {
    return layout;
  }

  private static Object call(Object root, String name) {
    try {
      return root.getClass().getMethod(name).invoke(root);
    } catch (NoSuchMethodException | IllegalAccessException | InvocationTargetException e) {
      throw new MarshalException("Cannot call " + name + " on " + root.getClass().getName(), e);
    }
  }

  @Override
  public void write(Marshal m, Object root, ByteBuffer dst, int at) {
    boolean defined = (Boolean) call(root, "isDefined");
    Prim.BOOL.put(dst, at + definedField.offset, defined);
    if (!defined) return;
    Object value = call(root, "get");
    int where = at + valueField.offset;
    String label = layout.name + ".value";
    switch (valueField.kind) {
      case PRIM:
        Prim.of(valueField.descriptor.charAt(0)).put(dst, where, value);
        break;
      case ARRAY:
        dst.putLong(where, value == null ? 0L : m.array(value, label, valueField.element));
        break;
      case STRUCT:
        m.inline(value, codecs.nested(layout, valueField, value), dst, where, label);
        break;
    }
  }

  @Override
  public void read(Marshal m, Object root, ByteBuffer src, int at) {}
}
