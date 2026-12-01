#pragma region case: capture_ptr_array
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: sum=210 tail=7 values=100,101,102,103,104,105,106 order=6,1,2,3,4,5,0 written=206,201,202,203,204,205,200

#include <cstddef>
#include <cstdio>

#include "test_utils.h"

int main() {
  constexpr int Count = 7;
  struct Blocks {
    int *blocks[Count];
    int tail;
  };

  int *storage[Count];
  Blocks value{};
  value.tail = 7;
  for (int i = 0; i < Count; ++i)
    value.blocks[i] = storage[i] = new int[2]{i * 10, 0};

  const int sum = __polyregion_offload_f1__([value]() {
    int acc = 0;
    for (int i = 0; i < Count; ++i) {
      acc += value.blocks[i][0];
      value.blocks[i][1] = 100 + i;
    }
    return acc;
  });
  printf("sum=%d tail=%d values=", sum, value.tail);
  for (int i = 0; i < Count; ++i)
    printf("%s%d", i ? "," : "", storage[i][1]);

  __polyregion_offload_f1__([&value]() {
    int *first = value.blocks[0];
    value.blocks[0] = value.blocks[Count - 1];
    value.blocks[Count - 1] = first;
    for (int i = 0; i < Count; ++i)
      value.blocks[i][1] = 200 + i;
    return 0;
  });
  printf(" order=");
  for (int i = 0; i < Count; ++i)
    for (int j = 0; j < Count; ++j)
      if (value.blocks[i] == storage[j]) printf("%s%d", i ? "," : "", j);
  printf(" written=");
  for (int i = 0; i < Count; ++i)
    printf("%s%d", i ? "," : "", storage[i][1]);

  for (int i = 0; i < Count; ++i)
    delete[] storage[i];
  return 0;
}
