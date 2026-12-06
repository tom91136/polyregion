package polyregion.jvm.runtime;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * The reflected arrays touched by one launch, keyed by host address and kept in first-seen order.
 */
public final class ReflectedSet {

  private final Context context;
  private final Map<Long, ReflectedArray> arrays = new LinkedHashMap<>();

  public ReflectedSet(Context context) {
    this.context = context;
  }

  public static long address(Context context, ReflectedArray array) {
    array.requireContext(context);
    return array.address();
  }

  /** Adds {@code value} if it is a reflected array, returning whether it is a new member. */
  public boolean add(Object value) {
    if (!(value instanceof ReflectedArray)) return false;
    ReflectedArray array = (ReflectedArray) value;
    array.requireContext(context);
    return arrays.putIfAbsent(array.address(), array) == null;
  }

  /** Adds {@code array} and prepares it for the host call unless it is already a member. */
  public long adopt(ReflectedArray array) {
    if (add(array)) context.prepareHost(array.address(), array.bytes());
    return array.address();
  }

  public void prepare() {
    for (ReflectedArray array : arrays.values())
      context.prepareHost(array.address(), array.bytes());
  }

  public void read() {
    for (ReflectedArray array : arrays.values()) context.readHost(array.address());
  }

  public void fence() {
    for (ReflectedArray array : arrays.values()) Context.reachable(array);
  }
}
