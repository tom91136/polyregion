#pragma region case: sticky_readonly
#pragma region targets: host cuda
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

#include <cstdint>
#include <cstdio>
#include <vector>

#include "test_utils.h"

int main() {
  constexpr std::int32_t n = 1 << 12;

  std::vector<int> xs(n, 1);
  int *data = xs.data();
  const int seen = __polyregion_offload_f1__([=]() {
    int acc = 0;
    for (std::int32_t i = 0; i < n; ++i)
      acc += data[i];
    return acc;
  });
  __polyregion_offload_f1__([=]() {
    for (std::int32_t i = 0; i < n; ++i)
      data[i] = 7;
    return 0;
  });

  std::vector<int> ys(n, 1);
  int *ra = ys.data();
  int *wb = ys.data();
  __polyregion_offload_f1__([=]() {
    for (std::int32_t i = 0; i < n; ++i) {
      const int v = ra[i];
      wb[i] = v + 1;
    }
    return 0;
  });

  std::vector<int> zs(n, 1);
  int *wa = zs.data();
  int *rb = zs.data();
  __polyregion_offload_f1__([=]() {
    for (std::int32_t i = 0; i < n; ++i)
      wa[i] = rb[i] + 1;
    return 0;
  });

  const bool ok = seen == n && xs[0] == 7 && xs[n - 1] == 7 && ys[0] == 2 && ys[n - 1] == 2 && zs[0] == 2 && zs[n - 1] == 2;
  std::printf(ok ? "pass" : "fail seen=%d xs=%d ys=%d zs=%d", seen, xs[0], ys[0], zs[0]);
  return ok ? 0 : 1;
}
