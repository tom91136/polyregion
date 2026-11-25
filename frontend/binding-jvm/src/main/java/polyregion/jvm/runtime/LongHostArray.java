package polyregion.jvm.runtime;

/** A long array backed by a reflected host block. */
public final class LongHostArray extends HostArray<Long> {

  LongHostArray(Context context, int length) {
    super(context, 'J', length);
  }
}
