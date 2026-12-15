#include "test_all.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"

#include "polyregion/env_keys.h"

#include "polytest/driver.hpp"

int main(int argc, const char **argv) {
  using namespace polyregion::polytest;
  llvm::SmallString<256> siblingFixture(argv[0]);
  llvm::sys::fs::make_absolute(siblingFixture);
  llvm::sys::path::remove_filename(siblingFixture);
  llvm::sys::path::append(siblingFixture, llvm::sys::path::filename(PackageFixture));
  const auto packageFixture = llvm::sys::fs::exists(siblingFixture) ? siblingFixture.str().str() : std::string(PackageFixture);
  llvm::SmallString<256> polycDir(argv[0]);
  llvm::sys::fs::make_absolute(polycDir);
  llvm::sys::path::remove_filename(polycDir);
#ifdef _WIN32
  constexpr auto polycFilename = "polyc.exe";
#else
  constexpr auto polycFilename = "polyc";
#endif
  llvm::SmallString<256> sameBinPolyc(polycDir);
  llvm::sys::path::append(sameBinPolyc, polycFilename);
  llvm::SmallString<256> buildTreePolyc(polycDir);
  llvm::sys::path::append(buildTreePolyc, "..", "polyc", polycFilename);
  const auto polyc = [&] {
    if (llvm::sys::fs::exists(sameBinPolyc)) return sameBinPolyc.str().str();
    if (llvm::sys::fs::exists(buildTreePolyc)) return buildTreePolyc.str().str();
    if (const auto executable = llvm::sys::findProgramByName("polyc")) return *executable;
    return sameBinPolyc.str().str();
  }();
#if defined(_WIN32)
  constexpr auto sharedLibraryFlags = "-shared";
  constexpr auto dynamicLoadFlags = "";
#elif defined(__APPLE__)
  constexpr auto sharedLibraryFlags = "-shared -fPIC";
  constexpr auto dynamicLoadFlags = "";
#else
  constexpr auto sharedLibraryFlags = "-shared -fPIC";
  constexpr auto dynamicLoadFlags = "-rdynamic -ldl";
#endif
  const auto profileDir = envOr(polyregion::env::PolytestProfileDir, POLYREGION_TEST_PROFILE_DIR);
  return runMain(
      argc, argv,
      DriverConfig{
          .driverPath = Driver,
          .binaryDir = BinaryDir,
          .polyinfo = Polyinfo,
          .workDir = WorkDir,
          .testFiles = TestFiles,
          .profileDir = profileDir,
          .profileEnvs = materialiseProfileEnvironment(loadProfileEnv(profileDir)),
          .archVar = "polycpp_arch",
          .defaultsVar = "polycpp_defaults",
          .defaultsLabelVar = "opt",
          .defaultsVariants = {{"O0", POLYTEST_APPLE_TARGET_FLAG "-fno-crash-diagnostics -O0 -g3 -Wall -Wextra -pedantic -std=c++17"},
                               {"O3", POLYTEST_APPLE_TARGET_FLAG "-fno-crash-diagnostics -O3 -g3 -Wall -Wextra -pedantic -std=c++17"}},
          .extraVars = {{"package_fixture", packageFixture},
                        {"polypackage_emit", polyc},
                        {"mini_app_iters", "2"},
                        {"shared_library_flags", sharedLibraryFlags},
                        {"dynamic_load_flags", dynamicLoadFlags}},
          .stdpar = {"polycpp_stdpar",
#ifdef _WIN32
                     "-fstdpar -fstdpar-verbose=info -fstdpar-arch={polycpp_arch} -fstdpar-mem=reflect -fstdpar-rt=static -v"
#else
                     POLYTEST_APPLE_TARGET_FLAG
                     "-fstdpar -fstdpar-verbose=info -fstdpar-arch={polycpp_arch} -fstdpar-mem=reflect -fstdpar-rt=dynamic -v"
#endif
          },
          .driverEnvVar = polyregion::env::PolycppDriver,
          .passthroughEnvs = {std::string(polyregion::env::PolycppNoRewrite) + "=1", std::string(polyregion::env::PolystlNoOffload) + "=1"},
          .outputPrefix = "polycpp_test_",
          .directive = "#pragma region",
          .cleanupOnSuccess = true,
          .preamble = "test_utils.h",
      });
}
