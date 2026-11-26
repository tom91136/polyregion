package polyregion.jvm.runtime;

/** Marks an array whose host storage is registered with polyrt's reflection table. */
public interface ReflectedArray {

  long address();

  int length();

  /** Bytes of the host allocation, rounded up to whole pages. */
  long bytes();

  char elementCode();

  void requireContext(Context context);

  void requireOpen();
}
