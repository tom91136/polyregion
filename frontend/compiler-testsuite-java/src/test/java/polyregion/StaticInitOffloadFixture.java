package polyregion;

import static polyregion.javalang.Offloads.offload;

public class StaticInitOffloadFixture {

  static {
    offload(() -> 1);
  }

  public static final void a() {
    offload(() -> 2);
  }
}
