#pragma region case: loop_alias_store
#pragma region targets: host cuda
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

#include <cstdint>
#include <cstdio>

#include "test_utils.h"

namespace {
struct Node {
  std::int32_t v;
  Node *p;
};
} // namespace

int main() {
  Node c{0, nullptr};
  Node b{1, nullptr};
  b.p = &b;
  Node *slots[1] = {&c};
  Node **slot = slots;

  const std::int32_t seen = __polyregion_offload_f1__([=]() {
    for (int k = 0; k < 2; ++k) {
      (*slot)->v = 5;
      *slot = b.p;
    }
    return (*slot)->v;
  });

  const bool ok = seen == 5 && b.v == 5 && c.v == 5;
  std::printf(ok ? "pass" : "fail seen=%d b=%d c=%d", seen, b.v, c.v);
  return ok ? 0 : 1;
}
