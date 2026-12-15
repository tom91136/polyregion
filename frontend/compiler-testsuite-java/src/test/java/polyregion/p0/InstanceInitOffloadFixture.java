package polyregion.p0;

import static polyregion.javalang.Offloads.offload;

public class InstanceInitOffloadFixture {

  public void f0() {
    return;
  }

  {
    offload(() -> 43);
  }
}
