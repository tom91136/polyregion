package polyregion.jvm.runtime;

/** An int array backed by a reflected host block. */
public final class IntHostArray extends HostArray<Integer> {

  IntHostArray(Context context, int length) {
    super(context, 'I', length);
  }

  /** Unboxed element access; device lowering treats it as an index into the captured pointer. */
  public int getInt(int index) {
    return get(index);
  }
}
