#include "polyregion/types.h"

#include "catch2/catch_test_macros.hpp"
#include "magic_enum/magic_enum.hpp"

using namespace polyregion;

TEST_CASE("every codegen target decodes through the registry") {
  for (const auto target : magic_enum::enum_values<compiletime::Target>()) {
    INFO(magic_enum::enum_name(target));
    const auto &spec = runtime::targetSpecOf(target);
    CHECK(spec.codegen == target);
    for (const auto &other : compiletime::TargetSpec::registry())
      if (other.codegen == target) {
        CHECK(other.platformKind() == spec.platformKind());
        CHECK(other.moduleFormat == spec.moduleFormat);
      }
  }
}
