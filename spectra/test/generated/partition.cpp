#pragma region case: partition
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `partition`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> data(n), orig;
  for (int i = 0; i < n; ++i)
    data[i] = T((i * 37 + 11) % n);
  orig = data;
  std::sort(orig.begin(), orig.end());
  const auto op = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(T x) { return live ? bool(x < T(100)) : bool{}; };
    } else {
      return [] SPECTRA_TEST_FN(T x) { return bool(x < T(100)); };
    }
  }();
  const int __r = spectra::partition<T>(data.data(), n, op);
  int split = 0;
  while (split < n && op(data[split]))
    ++split;
  bool ok = __r == split;
  for (int i = split; i < n; ++i)
    if (op(data[i])) ok = false;
  spectra_test_vector<T> a = data;
  std::sort(a.begin(), a.end());
  if (!sameSeq(a, orig, n)) ok = false;
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "partition", scenario, ok ? "OK" : "MISMATCH");
  return ok;
}

int main() {
  bool ok = true;
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n200", 200);
  ok &= run<spectra_test_value8, spectra_test_run_mode::plain>("w8/n200", 200);
  ok &= run<spectra_test_value12, spectra_test_run_mode::plain>("w12/n200", 200);
  ok &= run<spectra_test_value4, spectra_test_run_mode::captured>("w4/n200/captured", 200);
  std::printf("%s", ok ? "pass" : "fail");
  return ok ? 0 : 1;
}
