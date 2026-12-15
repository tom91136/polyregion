#include "polytest/profile.hpp"

#include <fstream>
#include <string>
#include <vector>

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"

#include <catch2/catch_test_macros.hpp>

#include "polyregion/env.h"
#include "polyregion/env_keys.h"

TEST_CASE("Profile environment separates generic inherited-variable directives") {
  using namespace polyregion::polytest;

  const auto profile = parseProfileEnvironment({
      "STATIC=profile",
      "POLYTEST_FORWARD_ENV=RPC_PORT; RPC_CLIENT;;RPC_PORT",
      "POLYTEST_FORWARD_ENV=:LD_PRELOAD",
      "OTHER=value",
  });

  CHECK(profile.assignments == std::vector<std::string>{"STATIC=profile", "OTHER=value"});
  CHECK(profile.forwardedNames == std::vector<std::string>{"RPC_PORT", "RPC_CLIENT", "LD_PRELOAD"});

  polyregion::env::put("POLYTEST_TEST_INHERITED", "dynamic", true);
  CHECK(materialiseProfileEnvironment({"STATIC=profile", "POLYTEST_FORWARD_ENV=:POLYTEST_TEST_INHERITED"})
        == std::vector<std::string>{"STATIC=profile", "POLYTEST_TEST_INHERITED=dynamic"});
}

TEST_CASE("The compile part of a target is what precedes the device selector") {
  using namespace polyregion::polytest;

  CHECK(compileTargetOf("spirv_glcompute@!spirv_glcompute@*llvmpipe*") == "spirv_glcompute@");
  CHECK(compileTargetOf("spirv64_kernel@1_1!spirv64_kernel@rusticl:*SPIR-V*") == "spirv64_kernel@1_1");
  CHECK(compileTargetOf("host@native") == "host@native");
}

TEST_CASE("Profile environment is cached per profile directory") {
  using namespace polyregion::polytest;

  const auto makeProfile = [](const std::string &line) {
    llvm::SmallString<256> dir;
    llvm::sys::fs::createUniqueDirectory("polytest-profile-test", dir);
    std::ofstream(std::string(dir) + "/default.env") << line << "\n";
    return std::string(dir);
  };
  const polyregion::env::ScopedEnv noProfile(polyregion::env::PolyregionTestProfile, "polytest-no-such-profile");
  const auto first = makeProfile("PROFILE_CACHE_A=1");
  const auto second = makeProfile("PROFILE_CACHE_B=2");

  CHECK(loadProfileEnv(first) == std::vector<std::string>{"PROFILE_CACHE_A=1"});
  CHECK(loadProfileEnv(second) == std::vector<std::string>{"PROFILE_CACHE_B=2"});
  CHECK(loadProfileEnv(first) == std::vector<std::string>{"PROFILE_CACHE_A=1"});

  llvm::sys::fs::remove_directories(first);
  llvm::sys::fs::remove_directories(second);
}
