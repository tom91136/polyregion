package polyregion;

import static polyregion.javalang.Runtime.offload;

public class StaticInitOffloadFixture {

  static {
    offload(() -> 1);
  }

  public static final void a() {
    offload(() -> 2);
  }
}
