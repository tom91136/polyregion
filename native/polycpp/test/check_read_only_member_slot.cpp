#pragma region case: read_only_member_slot
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: 84 84 2

#include <cstdio>

#include "test_utils.h"

namespace {
struct View {
  int *out;
  int *in;
};
} // namespace

int main() {
  int *out = new int[4]{1, 1, 1, 1};
  int *in = new int[4]{2, 2, 2, 2};
  View v{out, in};
  const int result = __polyregion_offload_f1__([&v]() {
    v.out[3] = 84;
    return v.in[3] * 42;
  });
  printf("%d %d %d", result, v.out[3], v.in[3]);
  delete[] out;
  delete[] in;
  return 0;
}
