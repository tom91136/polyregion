#pragma region case: tabulate
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `tabulate`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> out(n, T(-1));
  const auto op = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(int i) { return live ? T(i * 3) : T{}; };
    } else {
      return [] SPECTRA_TEST_FN(int i) { return T(i * 3); };
    }
  }();
  spectra::tabulate<T>(out.data(), n, op);
  bool ok = true;
  for (int i = 0; i < n; ++i)
    if (out[i] != T(i * 3)) ok = false;
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "tabulate", scenario, ok ? "OK" : "MISMATCH");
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
