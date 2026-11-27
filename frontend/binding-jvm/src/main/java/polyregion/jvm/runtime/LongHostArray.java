package polyregion.jvm.runtime;

/** A long array backed by a reflected host block. */
public final class LongHostArray extends HostArray<Long> {

  LongHostArray(Context context, int length) {
    super(context, 'J', length);
  }

  /** Unboxed element access; device lowering treats it as an index into the captured pointer. */
  public long getLong(int index) {
    return get(index);
  }
}
