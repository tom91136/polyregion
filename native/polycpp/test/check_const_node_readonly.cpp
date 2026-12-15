#pragma region case: const_node_readonly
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
  Node *next;
};
} // namespace

int main() {
  Node b{2, nullptr};
  Node a{1, &b};
  const Node *head = &a;

  const std::int32_t seen = __polyregion_offload_f1__([=]() {
    head->next->v = 5;
    return head->next->v;
  });

  const bool ok = seen == 5 && a.v == 1 && b.v == 5;
  std::printf(ok ? "pass" : "fail seen=%d a=%d b=%d", seen, a.v, b.v);
  return ok ? 0 : 1;
}
