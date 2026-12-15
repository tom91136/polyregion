#pragma region case: capture_struct_array_zero
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: sum=12 tail=7 values=100,101 emptyOffDelta=0

#include <cstddef>
#include <cstdio>

#include "test_utils.h"

int main() {
  struct Slot {
    int *data;
  };
  struct Slots {
    int tail;
    Slot slot[2];
    Slot empty[0];
  };

  int *storage[2];
  Slots value{};
  value.tail = 7;
  for (int i = 0; i < 2; ++i)
    value.slot[i].data = storage[i] = new int[2]{i + 1, 0};

  const int sum = __polyregion_offload_f1__([value]() {
    int acc = 0;
    for (int i = 0; i < 2; ++i) {
      acc = acc * 10 + value.slot[i].data[0];
      value.slot[i].data[1] = 100 + i;
    }
    return acc;
  });
  printf("sum=%d tail=%d values=", sum, value.tail);
  for (int i = 0; i < 2; ++i)
    printf("%s%d", i ? "," : "", storage[i][1]);

  int emptyOff = -1;
  __polyregion_offload_f1__([&value, &emptyOff]() {
    emptyOff = static_cast<int>(reinterpret_cast<const char *>(&value.empty[0]) - reinterpret_cast<const char *>(&value));
    return 0;
  });
  printf(" emptyOffDelta=%d", emptyOff - static_cast<int>(offsetof(Slots, empty)));

  for (int i = 0; i < 2; ++i)
    delete[] storage[i];
  return 0;
}
