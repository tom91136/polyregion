#pragma region case: replace_copy
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `replace_copy`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> in(n), out(n, T(0)), ref(n);
  for (int i = 0; i < n; ++i)
    in[i] = T((i * 17 + 3) % 97);
  const T oldv = T(6), newv = T(42);
  for (int i = 0; i < n; ++i)
    ref[i] = (in[i] == oldv) ? newv : in[i];
  const auto eq = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(T a, T b) { return live ? bool(a == b) : bool{}; };
    } else {
      return [] SPECTRA_TEST_FN(T a, T b) { return bool(a == b); };
    }
  }();
  spectra::replace_copy<T>(in.data(), out.data(), n, oldv, newv, eq);
  const bool ok = sameSeq(out, ref, n);
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "replace_copy", scenario, ok ? "OK" : "MISMATCH");
  return ok;
}

int main() {
  bool ok = true;
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n256", 256);
  ok &= run<spectra_test_value8, spectra_test_run_mode::plain>("w8/n256", 256);
  ok &= run<spectra_test_value12, spectra_test_run_mode::plain>("w12/n256", 256);
  ok &= run<spectra_test_value4, spectra_test_run_mode::captured>("w4/n256/captured", 256);
  std::printf("%s", ok ? "pass" : "fail");
  return ok ? 0 : 1;
}
