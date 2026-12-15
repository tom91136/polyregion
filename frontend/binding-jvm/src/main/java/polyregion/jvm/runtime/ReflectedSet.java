package polyregion.jvm.runtime;

import java.util.LinkedHashMap;
import java.util.Map;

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

  public boolean add(Object value) {
    if (!(value instanceof ReflectedArray)) return false;
    ReflectedArray array = (ReflectedArray) value;
    array.requireContext(context);
    return arrays.putIfAbsent(array.address(), array) == null;
  }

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
