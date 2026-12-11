package polyregion.p0.p1;

import polyregion.javalang.Runtime;

public class NestedPackageOffloadFixture {
  {
    Runtime.offload(() -> 42);
  }
}
