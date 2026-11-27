#pragma region case: capture_readonly_reduce
#pragma region targets: host cuda
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: POLYRT_RESIDENT=0 {output}
#pragma region requires: pass

#include <cstdint>
#include <cstdio>
#include <vector>

#include "test_utils.h"

namespace {
PolyrtStats stats() {
  PolyrtStats value{};
  if (!polyrt_stats(polyrt_context_current(), &value)) return {};
  return value;
}
} // namespace

int main() {
  constexpr std::int32_t n = 1 << 20;
  std::vector<int> xs(n);
  for (std::int32_t i = 0; i < n; ++i)
    xs[i] = 1;
  int *data = xs.data();

  const auto base = stats();
  const int total = __polyregion_offload_f1__([=]() {
    int acc = 0;
    for (std::int32_t i = 0; i < n; ++i)
      acc += data[i];
    return acc;
  });
  const auto after = stats();
  const auto d2h = after.d2hBytes - base.d2hBytes;

  const bool ok = total == n && d2h < (1u << 20);
  std::printf(ok ? "pass" : "fail (total=%d d2h=%llu)", total, static_cast<unsigned long long>(d2h));
  return ok ? 0 : 1;
}
