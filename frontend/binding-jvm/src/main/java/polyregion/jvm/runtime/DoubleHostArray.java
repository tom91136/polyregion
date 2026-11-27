package polyregion.jvm.runtime;

/** A double array backed by a reflected host block. */
public final class DoubleHostArray extends HostArray<Double> {

  DoubleHostArray(Context context, int length) {
    super(context, 'D', length);
  }

  /** Unboxed element access; device lowering treats it as an index into the captured pointer. */
  public double getDouble(int index) {
    return get(index);
  }
}
