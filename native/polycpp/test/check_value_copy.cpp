#pragma region case: value_copy
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

#include <cstdint>
#include <cstdio>

#include "test_utils.h"

struct Cell {
  int v;
};

static int bump(Cell s) {
  s.v += 100;
  return s.v;
}

static Cell next(Cell x) {
  x.v += 1;
  return x;
}

int main() {
  int out[10] = {};
  int expect[10] = {1, 6, 102, 2, 1, 1, 2, 3, 4, 1};
  __polyregion_offload_workgroup__(1, [=, &out](uint32_t) {
    Cell a;
    a.v = 1;
    Cell b = a;
    b.v += 5;
    out[0] = a.v;
    out[1] = b.v;
    Cell c;
    c.v = 2;
    out[2] = bump(c);
    out[3] = c.v;
    Cell d = a;
    a.v = 50;
    out[4] = d.v;
    Cell f = a;
    f.v = 7;
    a.v = 1;
    out[5] = a.v;
    Cell g;
    g.v = 1;
    int sum = 0;
    for (int i = 0; i < 3; i++) {
      Cell t = g;
      t.v += i;
      out[6 + i] = t.v + 1;
    }
    Cell n = next(g);
    out[9] = g.v;
    (void)n;
  });
  int bad = 0;
  for (int i = 0; i < 10; i++)
    bad += out[i] != expect[i];
  if (bad)
    for (int i = 0; i < 10; i++)
      std::printf("%d:%d/%d ", i, out[i], expect[i]);
  else std::printf("pass");
  return bad ? 1 : 0;
}
