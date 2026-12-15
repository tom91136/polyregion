#pragma region case: mirror_wired
#pragma region offload-only
#pragma region targets: cuda
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

#include <cstdio>

#include "test_utils.h"

int main() {
  int *data = new int[4]{};
  auto kernel = [data]() { data[0] = 1; };
  const auto &bundle = __polyregion_offload__<polyregion::runtime::PlatformKind::Managed>(kernel);
  const bool wired = bundle.mirrorId[0] != '\0' && bundle.prelude != nullptr && bundle.postlude != nullptr
                     && reinterpret_cast<const void *>(bundle.prelude) != reinterpret_cast<const void *>(bundle.postlude);
  if (!wired)
    std::fprintf(stderr, "mirror id '%s' prelude %p postlude %p\n", bundle.mirrorId, reinterpret_cast<const void *>(bundle.prelude),
                 reinterpret_cast<const void *>(bundle.postlude));
  delete[] data;
  std::printf(wired ? "pass" : "fail");
  return wired ? 0 : 1;
}
