#pragma region case: loop_closed_form
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: 2 1 1 1 1 1 5 10 30 10 10 30 100 4950 328350 4950 4950 328350 1000 499500 332833500 499500 499500 332833500

#include <cstdint>
#include <cstdio>

#include "test_utils.h"

int main() {
  const std::int64_t ns[] = {2, 5, 100, 1000};
  for (const std::int64_t n : ns) {
    const int sum = __polyregion_offload_f1__([=]() {
      int acc = 0;
      for (std::int64_t i = 0; i < n; ++i)
        acc += static_cast<int>(i);
      return acc;
    });
    const int squares = __polyregion_offload_f1__([=]() {
      int acc = 0;
      for (std::int64_t i = 0; i < n; ++i)
        acc += static_cast<int>(i) * static_cast<int>(i);
      return acc;
    });
    const int narrow = __polyregion_offload_f1__([=]() {
      int acc = 0;
      for (std::int32_t i = 0; i < static_cast<std::int32_t>(n); ++i)
        acc += i;
      return acc;
    });
    const std::int32_t bound = static_cast<std::int32_t>(n);
    const int sumBound = __polyregion_offload_f1__([=]() {
      int acc = 0;
      for (std::int64_t i = 0; i < bound; ++i)
        acc += static_cast<int>(i);
      return acc;
    });
    const int squaresBound = __polyregion_offload_f1__([=]() {
      int acc = 0;
      for (std::int64_t i = 0; i < bound; ++i)
        acc += static_cast<int>(i) * static_cast<int>(i);
      return acc;
    });
    std::printf("%s%d %d %d %d %d %d", n == ns[0] ? "" : " ", static_cast<int>(n), sum, squares, narrow, sumBound, squaresBound);
  }
  return 0;
}
