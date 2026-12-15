#include "polyregion/show.hpp"

#include <cstdio>
#include <cstring>
#include <string>

#include "catch2/catch_test_macros.hpp"

namespace {
template <typename F> std::string capture(F &&f) {
  std::FILE *file = std::tmpfile();
  REQUIRE(file != nullptr);
  f(file);
  std::fflush(file);
  const auto size = static_cast<size_t>(std::ftell(file));
  std::rewind(file);
  std::string out(size, '\0');
  REQUIRE(std::fread(out.data(), 1, size, file) == size);
  std::fclose(file);
  return out;
}
} // namespace

TEST_CASE("showPtr prints a pointer of native width", "[show]") {
  int x = 0;
  void *p = &x;
  char data[sizeof(void *)];
  std::memcpy(data, &p, sizeof(p));
  const auto out = capture([&](std::FILE *f) { polyregion::compiletime::showPtr(f, sizeof(void *), data); });
  char expected[64];
  std::snprintf(expected, sizeof(expected), "%p", p);
  CHECK(out == expected);
}

TEST_CASE("showPtr stops after the hex dump for an unsupported width", "[show]") {
  const char data[sizeof(void *)] = {static_cast<char>(0xde), static_cast<char>(0xad), static_cast<char>(0xbe), static_cast<char>(0xef)};
  // no target has a 3-byte pointer, so this stays unsupported on 32- and 64-bit
  const auto out = capture([&](std::FILE *f) { polyregion::compiletime::showPtr(f, 3, data); });
  CHECK(out == "(unsupported pointer width 3) de  ad be ");
}
