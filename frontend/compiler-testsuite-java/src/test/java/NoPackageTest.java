import static polyregion.javalang.Offloads.offload;

public class NoPackageTest {

  //	class B{}

  public static void main(String[] args) {
    offload(() -> 42);
  }
}
