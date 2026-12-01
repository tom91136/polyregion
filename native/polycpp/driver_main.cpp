#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Program.h"

#ifdef POLYREGION_FUSED_DRIVER
  #include "llvm/Support/LLVMDriver.h"
int clang_main(int Argc, char **Argv, const llvm::ToolContext &ToolContext);
#endif

#include "aspartame/all.hpp"
#include "fmt/core.h"

#include "polyfront/options_frontend.hpp"
#include "polyfront/package_program.hpp"
#include "polyfront/program_fragment.hpp"
#include "polyregion/conventions.h"
#include "polyregion/env.h"
#include "polyregion/env_keys.h"

#include "driver_polyc.h"
#include "polyast_codec.h"
#include "program_fragment_hip.hpp"

using namespace aspartame;
using namespace polyregion::polyfront;
using polyregion::conventions::reflect::FlagLate;
using polyregion::conventions::reflect::FlagVerbose;
using polyregion::conventions::reflect::PassInterpose;
using polyregion::conventions::reflect::PassLinkMirror;
using polyregion::conventions::reflect::PassMem;
using polyregion::conventions::reflect::PassProtectRt;
using polyregion::conventions::reflect::PassRecordAlloc;
using polyregion::conventions::reflect::PassStack;

namespace {

int finishPackageCompilation(const int result, const std::string &path) {
  if (path.empty()) return result;
  const auto hostPath = path + ".host";
  const auto devicePath = path + ".device";
  const llvm::scope_exit cleanup([&] {
    llvm::sys::fs::remove(hostPath);
    llvm::sys::fs::remove(devicePath);
  });
  if (result != 0) return result;
  const auto read = [](const std::string &input) -> std::optional<polyregion::polyast::Program> {
    const auto buffer = llvm::MemoryBuffer::getFile(input);
    if (!buffer) return {};
    const auto bytes = (*buffer)->getBuffer();
    return polyregion::polyast::hashed_program_from_msgpack(reinterpret_cast<const uint8_t *>(bytes.begin()),
                                                            reinterpret_cast<const uint8_t *>(bytes.end()));
  };
  const auto host = read(hostPath);
  const auto device = read(devicePath);
  if (!host && !device) return result;

  auto program = host ? *host : *device;
  if (host && device) {
    const auto merged = polyregion::polyfront::package::mergeProgramFragments(*host, *device);
    if (!merged) {
      fmt::print(stderr, "[PolyCpp] Unable to merge package compilation fragments:\n{}\n", merged.errors ^ mk_string("\n") ^ indent(2));
      return EXIT_FAILURE;
    }
    program = polyregion::polystl::hip::reconcileLaunchConstants(std::move(*merged.value), *device);
  }
  const auto written = polyregion::polyfront::writeProgramMsgpack(program, path);
  if (const auto *const error = std::get_if<std::error_code>(&written)) {
    fmt::print(stderr, "[PolyCpp] Cannot write package program {}: {}\n", path, error->message());
    return EXIT_FAILURE;
  }
  return result;
}

} // namespace

int main(int argc, const char *argv[]) {
#ifdef POLYREGION_FUSED_DRIVER
  // XXX clang_main requires InitLLVM for target/PassBuilder registration; use throwaway argv
  // copies so the Windows GetCommandLineArgumentsW rescan cannot clobber ours.
  int initArgc = argc;
  const char **initArgv = argv;
  llvm::InitLLVM initLLVM(initArgc, initArgv);
#endif
  CliArgs args(std::vector(argv, argv + argc));
  if (args.has("--polyc", 1)) {
    return polyregion::polyc(argc - 1, argv + 1);
  }

#ifdef _WIN32
  // XXX per-process mspdbsrv endpoint; see polyfc/driver_main.cpp.
  polyregion::env::put("_MSPDBSRV_ENDPOINT_", fmt::format("polycpp-{}", llvm::sys::Process::getProcessId()).c_str(), true);
#endif

  std::string execPath = llvm::sys::fs::getMainExecutable(argv[0], reinterpret_cast<void *>(&addrAnchor));
  std::string execParentPath = llvm::sys::path::parent_path(execPath).str();

  std::string clangPath;

#ifdef POLYREGION_FUSED_DRIVER
  // XXX fused build has no external driver; --driver/POLYCPP_DRIVER are accepted but ignored.
  (void)args.popValue("--driver");
#else
  clangPath = resolveExternalDriver(args, polyregion::env::PolycppDriver, "clang++", execPath);
  if (clangPath.empty()) {
    fmt::print(
        stderr,
        "[PolyCpp] No usable driver next to {} (it must exist and not be polycpp itself), specify one with `--driver <path_to_clang++>`\n",
        execPath);
    return EXIT_FAILURE;
  }
#endif

  return StdParOptions::parse(args) //
         ^ fold_total(
             [&](const std::vector<std::string> &errors) {
               fmt::print(stderr, "[PolyCpp] Unable to parse PolyCpp specific arguments:\n{}\n", (errors ^ mk_string("\n") ^ indent(2)));
               return EXIT_FAILURE;
             },
             [&](const std::optional<StdParOptions> &opts) {
               auto remaining = args.remaining() ^ map([](const auto &s) -> std::string { return s; });
               const auto append = [&](const std::vector<std::string> &xs) { xs ^ append_to(remaining); };

               if (opts) {
                 remaining ^= concat(mkDelimitedEnvPaths(polyregion::env::PolystlInclude, "-isystem", llvm::sys::EnvPathSeparator));
                 remaining ^= concat(mkDelimitedEnvPaths(polyregion::env::PolystlLib, {}, llvm::sys::EnvPathSeparator));

                 const auto polycppResourcePath = resolveResourcePath(execParentPath, "polycpp");
                 const auto polycppIncludePath = joinPath(polycppResourcePath, "include");
                 const auto polycppLibPath = joinPath(polycppResourcePath, "lib");
                 const auto polyreflectPlugin = joinPath(polycppLibPath, fmt::format("polyreflect-plugin.{}", dynamicLibSuffix()));
                 const auto polycppClangPlugin = joinPath(polycppLibPath, fmt::format("polycpp-clang-plugin.{}", dynamicLibSuffix()));
                 append({"-isystem", polycppIncludePath});
                 const auto includeRoots =
                     opts->libraryPath.empty() ? package::packageRoots() : package::splitPackageRoots(opts->libraryPath);
                 for (const auto &include : package::packageIncludeDirs(includeRoots))
                   append({"-isystem", include});
                 if (opts->emitLibrary.empty()) append({"-include", "polystl/polystl.h"});

                 const auto debug = opts->verbose == StdParOptions::VerboseLevel::Debug;
                 if (!opts->emitLibrary.empty()) {
                   llvm::sys::fs::remove(opts->emitLibrary);
                   llvm::sys::fs::remove(opts->emitLibrary + ".host");
                   llvm::sys::fs::remove(opts->emitLibrary + ".device");
                 }
                 const bool noRewrite = std::getenv(polyregion::env::PolycppNoRewrite) != nullptr;
                 const auto mem = noRewrite ? StdParOptions::MemKind::Direct : opts->mem;
#ifndef POLYREGION_FUSED_DRIVER
                 // XXX non-fused: plugin only loaded when rewriting; fused needs it for polyreflect callbacks.
                 if (!noRewrite) append({"-Xclang", "-load", "-Xclang", polycppClangPlugin});
#endif
                 if (!noRewrite
#ifdef POLYREGION_FUSED_DRIVER
                     || mem != StdParOptions::MemKind::Direct
#endif
                 ) {
                   append({"-Xclang", "-add-plugin", "-Xclang", "polycpp"});
                   append({"-Xclang", "-plugin-arg-polycpp", "-Xclang", fmt::format("{}={}", PolyfrontExe, execPath)});
                   append({"-Xclang", "-plugin-arg-polycpp", "-Xclang", fmt::format("{}={}", PolyfrontVerbose, debug ? "1" : "0")});
                   append({"-Xclang", "-plugin-arg-polycpp", "-Xclang", fmt::format("{}={}", PolyfrontTargets, opts->targets)});
                   if (opts->stackDepth)
                     append({"-Xclang", "-plugin-arg-polycpp", "-Xclang", fmt::format("{}={}", PolyfrontStackDepth, *opts->stackDepth)});
                   append({"-Xclang", "-plugin-arg-polycpp", "-Xclang",
                           fmt::format("{}={}", PolyfrontJit, opts->jit != StdParOptions::LinkKind::Disabled ? "1" : "0")});
                   if (!opts->emitLibrary.empty())
                     append({"-Xclang", "-plugin-arg-polycpp", "-Xclang", fmt::format("{}={}", PolyfrontEmitLibrary, opts->emitLibrary)});
                   if (!opts->libraryPath.empty())
                     append({"-Xclang", "-plugin-arg-polycpp", "-Xclang", fmt::format("{}={}", PolyfrontLibraryPath, opts->libraryPath)});
                   if (!opts->libraryCapabilities.empty())
                     append({"-Xclang", "-plugin-arg-polycpp", "-Xclang",
                             fmt::format("{}={}", PolyfrontLibraryCapabilities, opts->libraryCapabilities)});
                   if (opts->requireOffload)
                     append({"-Xclang", "-plugin-arg-polycpp", "-Xclang", fmt::format("{}=1", PolyfrontRequireOffload)});
                 }

                 const auto compileOnly = std::vector{"-c", "-S", "-E", "-M", "-MM", "-MD", "-fsyntax-only"} //
                                          ^ exists([&](const auto &flag) { return args.has(flag); });

                 const auto passPluginFlags = [&](const std::vector<std::string> &mllvmArgs) {
#ifdef POLYREGION_FUSED_DRIVER
                   return mllvmArgs ^ map([](const auto &arg) { return fmt::format("-mllvm={}", arg); });
#else
                   return Driver::clangPassPluginFlags(polyreflectPlugin, mllvmArgs);
#endif
                 };
                 switch (mem) {
                   case StdParOptions::MemKind::Direct: break;
                   case StdParOptions::MemKind::Interpose:
                     append(passPluginFlags({fmt::format("-{}={}", FlagVerbose, debug ? "1" : "0"), //
                                             fmt::format("-{}={}+{}", FlagLate, PassInterpose, PassStack)}));
                     break;
                   case StdParOptions::MemKind::Reflect:
                     append(
                         {"-include", opts->emitLibrary.empty() ? "reflect-rt/rt.hpp" : joinPath(polycppIncludePath, "reflect-rt/rt.hpp")});
                     // XXX run ProtectRT per-TU; otherwise LLD's plugin would see the ODR error first.
                     append(passPluginFlags({fmt::format("-{}={}", FlagVerbose, debug ? "1" : "0"), //
                                             fmt::format("-{}={}", FlagLate, PassProtectRt)}));
                     append(Driver::enableLLDAndLTO(args));
                     break;
                 }

                 if (!compileOnly) {
                   switch (mem) {
                     case StdParOptions::MemKind::Direct: break;
                     case StdParOptions::MemKind::Interpose: break;
                     case StdParOptions::MemKind::Reflect:
#ifdef POLYREGION_FUSED_DRIVER
                       // XXX polyld-link is installed as ld.lld / lld-link.exe next to polycpp; -B
                       // routes `-fuse-ld=lld` (literal name required by clang's LTO check) to it.
                       append({fmt::format("-B{}", execParentPath), "-fuse-ld=lld"});
  #ifdef _WIN32
                       // XXX lld-link takes /mllvm:VAL, ld.lld takes -mllvm VAL; -Xlinker forwards either.
                       // lld-link has no --lto-newpm-passes equivalent, so keep the EP-callback path.
                       append({"-Xlinker", fmt::format("/mllvm:-{}={}", FlagVerbose, debug ? "1" : "0"), "-Xlinker",
                               fmt::format("/mllvm:-{}={}+{}+{}", FlagLate, PassRecordAlloc, PassStack, PassMem)});
  #else
                       // XXX At -O0 LLD's LTO codegen builds no optimisation pipeline at all, so
                       // EP-callback-registered passes never fire. Inject the late passes by name
                       // via --lto-newpm-passes so they run regardless of opt level. Comma in
                       // value uses -Xlinker to avoid `-Wl,...,...` arg splitting.
                       append({fmt::format("-Wl,-mllvm,-{}={}", FlagVerbose, debug ? "1" : "0"), "-Xlinker",
                               fmt::format("--lto-newpm-passes={},{},{},{}", PassRecordAlloc, PassStack, PassMem, PassLinkMirror)});
  #endif
#else
                       append(Driver::lldPassPluginFlags(polyreflectPlugin, //
                                                         {
                                                             fmt::format("-{}={}", FlagVerbose, debug ? "1" : "0"),
                                                             fmt::format("-{}={}+{}+{}", FlagLate, PassRecordAlloc, PassStack, PassMem),
                                                         }));
                       // XXX -O0 LLD LTO skips EP callbacks; force the passes by name.
                       append({"-Xlinker",
                               fmt::format("--lto-newpm-passes={},{},{},{}", PassRecordAlloc, PassStack, PassMem, PassLinkMirror)});
#endif
                       break;
                   }
                   const auto compilerLibPath = clangPath.empty() ? joinPath(execParentPath, "..", "lib")
                                                                  : joinPath(llvm::sys::path::parent_path(clangPath), "..", "lib");
                   switch (opts->rt) {
                     case StdParOptions::LinkKind::Static: {
                       remaining.insert(remaining.end(), joinPath(polycppLibPath, staticLibraryName("polystl-static")));
                       append(staticRuntimeLinkFlags(compilerLibPath, /*needsCxxRuntime*/ false));
                       // XXX link libpolyreflect-rt so the per-TU malloc/free interposers resolve to
                       // its single `_rt_record` / `_rt_release` instance.
                       append(Driver::dynamicOriginLinkFlags(polycppLibPath, "polyreflect-rt"));
                       // if (!opts->noCompress) append({"-Wl,--compress-debug-sections=zlib,--gc-sections"});
                       break;
                     }
                     case StdParOptions::LinkKind::Dynamic: {
                       append(linuxSystemLinkFlags());
                       append(Driver::dynamicOriginLinkFlags(polycppLibPath, "polystl"));
                       append(Driver::dynamicOriginLinkFlags(polycppLibPath, "polyreflect-rt"));
                       append(appleDistLibcxxRpath(execParentPath));
                       if (opts->verbose == StdParOptions::VerboseLevel::Info) {
                         fmt::print(stderr,
                                    "[PolyCpp] Dynamic linking of PolySTL runtime requested, if you would like to relocate your binary, "
                                    "please copy {} to the same directory as the executable (-rpath=$ORIGIN has been set for you)\n",
                                    joinPath(polycppLibPath, fmt::format("libpolystl.{}", dynamicLibSuffix())));
                       }
                       break;
                     }
                     case StdParOptions::LinkKind::Disabled: break;
                   }
                   append(jitCompilerLinkFlags(opts->jit, polycppLibPath, compilerLibPath, /*needsCxxRuntime*/ false));
                   // XXX on macOS static libc++ so the interposer sees its internal allocations; last so it resolves
                   // against the user + polystl objects
                   if (opts->mem == StdParOptions::MemKind::Reflect && opts->rt != StdParOptions::LinkKind::Dynamic) {
                     const auto toolchainBin = clangPath.empty() ? execParentPath : llvm::sys::path::parent_path(clangPath).str();
                     append(appleDistLibcxxStatic(joinPath(toolchainBin, "..", "lib")));
                   }
                   if (const char *t = std::getenv(polyregion::env::PolycppLinkThreads); t && *t)
                     append({fmt::format("-Wl,--threads={}", t)});
#ifdef _WIN32
                   // XXX pocl runs kernels on worker threads that inherit the EXE stack reserve
                   // and Windows' 1 MB default (vs Linux's 8 MB) overflows on the -O0 frames of deeply-nested std::array kernels
                   append({"-Xlinker", "/STACK:8388608"});
#endif
                 }
               }

#ifdef __APPLE__
               // Runtime, libc++, and JIT dependencies can share install locations; ld64.lld warns for repeated identical rpaths.
               remaining ^= distinct_by_if([](const auto &x) { return x.starts_with("-Wl,-rpath,"); }, [](const auto &x) { return x; });
#endif

#ifdef POLYREGION_FUSED_DRIVER
               // XXX a basename ending in `cpp` puts clang into CPP (preprocess-only) mode; force
               // g++ mode via argv[1], except for -cc1* re-entrant invocations.
               remaining[0] = execPath;
               const bool isCC1 =
                   remaining.size() >= 2 && (remaining[1] == "-cc1" || remaining[1] == "-cc1as" || remaining[1] == "-cc1gen-reproducer");
               if (!isCC1) remaining.insert(remaining.begin() + 1, "--driver-mode=g++");
               auto rawArgs = remaining ^ map([](const auto &arg) { return const_cast<char *>(arg.data()); });
               llvm::ToolContext toolContext{execPath.c_str(), nullptr, false};
               return finishPackageCompilation(clang_main(static_cast<int>(rawArgs.size()), rawArgs.data(), toolContext),
                                               opts ? opts->emitLibrary : std::string{});
#else
               remaining[0] = "clang++";
               return finishPackageCompilation(
                   llvm::sys::ExecuteAndWait(clangPath, remaining ^ map([](const auto &x) -> llvm::StringRef { return x; })),
                   opts ? opts->emitLibrary : std::string{});
#endif
             });
}
