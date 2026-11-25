package polyregion.jvm.runtime;

/** A float array backed by a reflected host block. */
public final class FloatHostArray extends HostArray<Float> {

  FloatHostArray(Context context, int length) {
    super(context, 'F', length);
  }
}
