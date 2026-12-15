#pragma region case: fill_n
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `fill_n`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> out(n, T(-1));
  const T v = T(5);

  spectra::fill_n<T>(out.data(), n, v);
  bool ok = true;
  for (int i = 0; i < n; ++i)
    if (out[i] != T(5)) ok = false;
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "fill_n", scenario, ok ? "OK" : "MISMATCH");
  return ok;
}

int main() {
  bool ok = true;
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n256", 256);
  ok &= run<spectra_test_value8, spectra_test_run_mode::plain>("w8/n256", 256);
  ok &= run<spectra_test_value12, spectra_test_run_mode::plain>("w12/n256", 256);
  std::printf("%s", ok ? "pass" : "fail");
  return ok ? 0 : 1;
}
