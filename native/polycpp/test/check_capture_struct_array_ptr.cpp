#pragma region case: capture_struct_array_ptr
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: sum=123 tail=7 values=100,101,102 order=2,1,0 written=202,201,200

#include <cstddef>
#include <cstdio>

#include "test_utils.h"

int main() {
  struct Slot {
    int *data;
  };
  struct Slots {
    Slot slot[3];
    int tail;
  };

  constexpr int Count = 3;
  int *storage[Count];
  Slots value{};
  value.tail = 7;
  for (int i = 0; i < Count; ++i)
    value.slot[i].data = storage[i] = new int[2]{i + 1, 0};

  const int sum = __polyregion_offload_f1__([value]() {
    int acc = 0;
    for (int i = 0; i < Count; ++i) {
      acc = acc * 10 + value.slot[i].data[0];
      value.slot[i].data[1] = 100 + i;
    }
    return acc;
  });
  printf("sum=%d tail=%d values=", sum, value.tail);
  for (int i = 0; i < Count; ++i)
    printf("%s%d", i ? "," : "", storage[i][1]);

  __polyregion_offload_f1__([&value]() {
    int *first = value.slot[0].data;
    value.slot[0].data = value.slot[Count - 1].data;
    value.slot[Count - 1].data = first;
    for (int i = 0; i < Count; ++i)
      if (value.slot[i].data) value.slot[i].data[1] = 200 + i;
    return 0;
  });
  printf(" order=");
  for (int i = 0; i < Count; ++i)
    for (int j = 0; j < Count; ++j)
      if (value.slot[i].data == storage[j]) printf("%s%d", i ? "," : "", j);
  printf(" written=");
  for (int i = 0; i < Count; ++i)
    printf("%s%d", i ? "," : "", storage[i][1]);

  for (int i = 0; i < Count; ++i)
    delete[] storage[i];
  return 0;
}
