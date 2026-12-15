#pragma region case: mismatch
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `mismatch`: deterministic input -> device call -> host-oracle comparison.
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
  b[50] = T(99);
  int ref = n;
  for (int i = 0; i < n; ++i)
    if (a[i] != b[i]) {
      ref = i;
      break;
    }
  const auto op = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(T a, T b) { return live ? bool(a == b) : bool{}; };
    } else {
      return [] SPECTRA_TEST_FN(T a, T b) { return bool(a == b); };
    }
  }();
  const int __r = spectra::mismatch<T>(a.data(), b.data(), n, op);
  const bool ok = __r == ref;
  if (!ok)
    std::printf(" result=%d expected=%d a0=%lld b0=%lld a50=%lld b50=%lld\n", __r, ref, (long long)a[0], (long long)b[0], (long long)a[50],
                (long long)b[50]);
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "mismatch", scenario, ok ? "OK" : "MISMATCH");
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
