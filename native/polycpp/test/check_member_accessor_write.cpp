#pragma region case: member_accessor_write
#pragma region using: access=0,1,2,3
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_ACCESS={access} -o {output} {input}
#pragma region do: {output}
#pragma region requires: -42 -42

#ifndef CHECK_ACCESS
  #error "CHECK_ACCESS undefined"
#endif

#include <cstdio>

#include "test_utils.h"

namespace {
struct View {
  int *p;
#if CHECK_ACCESS == 0
  int &at(int i) { return p[i]; }
#elif CHECK_ACCESS == 1
  int &operator[](int i) { return p[i]; }
#elif CHECK_ACCESS == 2
  int *data() { return p; }
#elif CHECK_ACCESS == 3
  int *slot(int i) {
    int *q = p;
    return q + i;
  }
  int &back() { return *slot(3); }
#endif
};
} // namespace

int main() {
  int *d = new int[4]{-1, -1, -1, -1};
  View v{d};
  const int result = __polyregion_offload_f1__([&v]() {
#if CHECK_ACCESS == 0
    v.at(3) *= 42;
    return v.at(3);
#elif CHECK_ACCESS == 1
    v[3] *= 42;
    return v[3];
#elif CHECK_ACCESS == 2
    v.data()[3] *= 42;
    return v.data()[3];
#elif CHECK_ACCESS == 3
    v.back() *= 42;
    return v.back();
#endif
  });
  printf("%d %d", result, d[3]);
  delete[] d;
  return 0;
}
