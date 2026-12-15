package polyregion.p0.p1;

import polyregion.javalang.Offloads;

public class NestedPackageOffloadFixture {
  {
    Offloads.offload(() -> 42);
  }
}
