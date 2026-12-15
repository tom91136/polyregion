package polyregion.jvm.runtime;

import polyregion.jvm.Prim;

public final class IntHostArray extends HostArray<Integer> {

  IntHostArray(Context context, int length) {
    super(context, Prim.INT, length);
  }

  public int getInt(int index) {
    return get(index);
  }
}
