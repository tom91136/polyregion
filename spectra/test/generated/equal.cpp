#pragma region case: equal
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `equal`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> a(n), b(n);
  for (int i = 0; i < n; ++i) {
    a[i] = T(i % 11);
    b[i] = T(i % 11);
  }
  const auto op = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(T a, T b) { return live ? bool(a == b) : bool{}; };
    } else {
      return [] SPECTRA_TEST_FN(T a, T b) { return bool(a == b); };
    }
  }();
  const bool __r = spectra::equal<T>(a.data(), b.data(), n, op);
  const bool ok = (__r == true);
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "equal", scenario, ok ? "OK" : "MISMATCH");
  return ok;
}

int main() {
  bool ok = true;
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n300", 300);
  ok &= run<spectra_test_value8, spectra_test_run_mode::plain>("w8/n300", 300);
  ok &= run<spectra_test_value12, spectra_test_run_mode::plain>("w12/n300", 300);
  ok &= run<spectra_test_value4, spectra_test_run_mode::captured>("w4/n300/captured", 300);
  std::printf("%s", ok ? "pass" : "fail");
  return ok ? 0 : 1;
}
