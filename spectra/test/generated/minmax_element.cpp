#pragma region case: minmax_element
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `minmax_element`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> in(n);
  spectra_test_vector<std::int32_t> min_out(1, -1), max_out(1, -1);
  for (int i = 0; i < n; ++i)
    in[i] = T((i + 3) % 11);
  const auto extrema = std::minmax_element(in.begin(), in.end());
  const int min_ref = int(extrema.first - in.begin());
  const int max_ref = int(extrema.second - in.begin());
  const auto op = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(T a, T b) { return live ? bool(a < b) : bool{}; };
    } else {
      return [] SPECTRA_TEST_FN(T a, T b) { return bool(a < b); };
    }
  }();
  spectra::minmax_element<T>(in.data(), n, min_out.data(), max_out.data(), op);
  const bool ok = min_out[0] == min_ref && max_out[0] == max_ref;
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "minmax_element", scenario, ok ? "OK" : "MISMATCH");
  return ok;
}

int main() {
  bool ok = true;
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n300", 300);
  ok &= run<spectra_test_value8, spectra_test_run_mode::plain>("w8/n300", 300);
  ok &= run<spectra_test_value12, spectra_test_run_mode::plain>("w12/n300", 300);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n0", 0);
  ok &= run<spectra_test_value4, spectra_test_run_mode::captured>("w4/n300/captured", 300);
  ok &= run<spectra_test_value4, spectra_test_run_mode::captured>("w4/n0/captured", 0);
  std::printf("%s", ok ? "pass" : "fail");
  return ok ? 0 : 1;
}
