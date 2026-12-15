package polyregion.jvm.runtime;

import polyregion.jvm.Prim;

public final class FloatHostArray extends HostArray<Float> {

  FloatHostArray(Context context, int length) {
    super(context, Prim.FLOAT, length);
  }

  public float getFloat(int index) {
    return get(index);
  }
}
