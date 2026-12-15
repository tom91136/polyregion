package polyregion.jvm.runtime;

public interface ReflectedArray {

  long address();

  int length();

  long bytes();

  char elementCode();

  void requireContext(Context context);

  void requireOpen();
}
