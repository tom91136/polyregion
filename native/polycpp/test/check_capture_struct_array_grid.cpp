#pragma region case: capture_struct_array_grid
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: sum=1234 tail=7 values=100,101,102,103 order=3,1,2,0 written=203,201,202,200

#include <cstddef>
#include <cstdio>

#include "test_utils.h"

int main() {
  struct Slot {
    int *data;
  };
  struct Grid {
    Slot grid[2][2];
    int tail;
  };

  int *storage[4];
  Grid value{};
  value.tail = 7;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) {
      const int k = i * 2 + j;
      value.grid[i][j].data = storage[k] = new int[2]{k + 1, 0};
    }

  const int sum = __polyregion_offload_f1__([value]() {
    int acc = 0;
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) {
        acc = acc * 10 + value.grid[i][j].data[0];
        value.grid[i][j].data[1] = 100 + i * 2 + j;
      }
    return acc;
  });
  printf("sum=%d tail=%d values=", sum, value.tail);
  for (int k = 0; k < 4; ++k)
    printf("%s%d", k ? "," : "", storage[k][1]);

  __polyregion_offload_f1__([&value]() {
    int *first = value.grid[0][0].data;
    value.grid[0][0].data = value.grid[1][1].data;
    value.grid[1][1].data = first;
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
        value.grid[i][j].data[1] = 200 + i * 2 + j;
    return 0;
  });
  printf(" order=");
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      for (int k = 0; k < 4; ++k)
        if (value.grid[i][j].data == storage[k]) printf("%s%d", i * 2 + j ? "," : "", k);
  printf(" written=");
  for (int k = 0; k < 4; ++k)
    printf("%s%d", k ? "," : "", storage[k][1]);

  for (int k = 0; k < 4; ++k)
    delete[] storage[k];
  return 0;
}
