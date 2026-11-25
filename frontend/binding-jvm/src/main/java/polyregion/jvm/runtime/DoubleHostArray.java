package polyregion.jvm.runtime;

/** A double array backed by a reflected host block. */
public final class DoubleHostArray extends HostArray<Double> {

  DoubleHostArray(Context context, int length) {
    super(context, 'D', length);
  }
}
