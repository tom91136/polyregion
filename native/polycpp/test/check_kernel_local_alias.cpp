#pragma region case: kernel_local_alias
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

#include <cstdint>
#include <cstdio>

#include "test_utils.h"

struct Cell {
  int v;
};

int main() {
  int out = 0;
  int bad = 0;
  __polyregion_offload_workgroup__(1, [=, &out](uint32_t) {
    Cell c;
    c.v = 1;
    Cell &a = c;
    Cell &b = c;
    a.v += 5;
    out = b.v;
  });
  bad += out != 6;
  std::printf(bad ? "fail" : "pass");
  return bad ? 1 : 0;
}
