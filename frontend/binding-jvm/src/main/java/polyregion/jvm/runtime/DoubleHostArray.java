package polyregion.jvm.runtime;

import polyregion.jvm.Prim;

public final class DoubleHostArray extends HostArray<Double> {

  DoubleHostArray(Context context, int length) {
    super(context, Prim.DOUBLE, length);
  }

  public double getDouble(int index) {
    return get(index);
  }
}
