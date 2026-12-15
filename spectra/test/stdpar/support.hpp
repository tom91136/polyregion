#pragma once

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <iterator>
#include <string>
#include <vector>

inline std::string failures;

inline void expect(const char *name, const bool ok) {
  if (!ok) failures += failures.empty() ? name : std::string(" ") + name;
}

inline std::vector<std::size_t> edge_sizes(std::initializer_list<std::size_t> extra = {}) {
  std::vector<std::size_t> sizes{0u, 1u, 31u, 32u, 33u};
  sizes.insert(sizes.end(), extra);
  return sizes;
}

template <class T, class Par, class Seq> void check_out(const char *name, const std::size_t capacity, Par par, Seq seq) {
  std::vector<T> ref(capacity);
  const auto count = static_cast<std::size_t>(seq(ref.begin()) - ref.begin());
  ref.resize(count);

  std::vector<T> exact(count);
  expect(name, par(exact.begin()) == exact.end() && exact == ref);

  const T sentinel = static_cast<T>(12345);
  std::vector<T> big(capacity + 5, sentinel);
  bool ok = par(big.begin()) == big.begin() + static_cast<std::ptrdiff_t>(count);
  ok = ok && std::equal(ref.begin(), ref.end(), big.begin());
  for (std::size_t i = count; i < big.size(); ++i)
    ok = ok && big[i] == sentinel;
  expect(name, ok);
}

template <class C, class Par, class Seq> void check_inplace(const char *name, const C &a, Par par, Seq seq) {
  C ref = a, got = a;
  const auto expected = std::distance(ref.begin(), seq(ref));
  const auto actual = std::distance(got.begin(), par(got));
  expect(name, actual == expected && std::equal(ref.begin(), std::next(ref.begin(), expected), got.begin()));
}
