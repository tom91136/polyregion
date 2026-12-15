package polyregion.jvm.runtime;

import polyregion.jvm.Prim;

public final class LongHostArray extends HostArray<Long> {

  LongHostArray(Context context, int length) {
    super(context, Prim.LONG, length);
  }

  public long getLong(int index) {
    return get(index);
  }
}
