#pragma region case: global-record
#pragma region offload-only
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

#include <cstddef>
#include <cstdio>
#include <type_traits>

#include "reflect-rt/rt_reflect.hpp"

constexpr std::size_t N = 16;

static int internal_zeroed[N];
static int internal_seeded[N] = {1, 2, 3};
int external_zeroed[N];
struct Pair {
  double a;
  double b;
};
Pair external_pairs[N / 2];
inline int inline_zeroed[N];

template <typename T> struct Holder {
  static inline T slots[N]{};
};

template <typename T> bool bounded(const T *base, const std::size_t count, const std::size_t index) {
  const auto meta = polyregion::rt_reflect::_rt_reflect_p(base + index);
  const bool ok = meta.size == sizeof(T) * count && meta.offset == sizeof(T) * index;
  if (!ok)
    std::fprintf(stderr, "element %zu of %zu: size %zu offset %zu, want size %zu offset %zu\n", index, count, meta.size, meta.offset,
                 sizeof(T) * count, sizeof(T) * index);
  return ok;
}

template <typename T> bool bounded(const T &array) {
  using E = std::remove_all_extents_t<T>;
  constexpr std::size_t count = sizeof(T) / sizeof(E);
  const auto *base = reinterpret_cast<const E *>(&array);
  return bounded(base, count, 0) && bounded(base, count, count / 2) && bounded(base, count, count - 1);
}

int main() {
  static long local_static[N];
  int bad = 0;
  bad += !bounded(internal_zeroed);
  bad += !bounded(internal_seeded);
  bad += !bounded(external_zeroed);
  bad += !bounded(external_pairs);
  bad += !bounded(inline_zeroed);
  bad += !bounded(Holder<int>::slots);
  bad += !bounded(local_static);
  std::printf(bad == 0 ? "pass" : "fail");
  return bad == 0 ? 0 : 1;
}
