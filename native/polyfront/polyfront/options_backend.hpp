#pragma once

#include <cstdlib>
#include <functional>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include "aspartame/all.hpp"
#include "aspartame/ext/llvm.hpp"
#include "nlohmann/json.hpp"

#include "polyregion/conventions.h"
#include "polyregion/mirror_names.h"
#include "polyregion/types.h"

#include "image_manifest.hpp"
#include "options.hpp"
#include "pass_specs.hpp"
#include "polyast_codec.h"

template <> struct std::hash<std::pair<polyregion::compiletime::Target, std::string>> {
  std::size_t operator()(const std::pair<polyregion::compiletime::Target, std::string> &p) const noexcept {
    const std::size_t h1 = std::hash<polyregion::compiletime::Target>{}(p.first);
    const std::size_t h2 = std::hash<std::string>{}(p.second);
    return h1 ^ h2 << 1;
  }
};

namespace polyregion::polyfront {

using namespace aspartame;

inline bool entryNeedsErrorBuffer(const polyast::CompileResult &r) {
  return r.entryArgs ^ exists([](const auto &n) { return n.symbol == conventions::ErrorArg; });
}

inline std::optional<compiletime::TargetSpec> objectTargetFor(const llvm::Triple &triple,
                                                              const llvm::Triple &host = llvm::Triple(llvm::sys::getProcessTriple())) {
  switch (triple.getArch()) {
    case llvm::Triple::x86_64: return compiletime::TargetSpec::findByName("x86_64");
    case llvm::Triple::aarch64: return compiletime::TargetSpec::findByName("aarch64");
    case llvm::Triple::arm: return compiletime::TargetSpec::findByName("arm");
    case llvm::Triple::riscv64:
    case llvm::Triple::ppc64le: return triple.getArch() == host.getArch() ? std::optional(compiletime::TargetSpec::host()) : std::nullopt;
    default: return {};
  }
}

inline std::string objectCPUFor(const llvm::Triple &triple, const std::string &cpu,
                                const llvm::Triple &host = llvm::Triple(llvm::sys::getProcessTriple())) {
  if (!cpu.empty()) return cpu;
  if (triple.getArch() == host.getArch()) return "native";
  switch (triple.getArch()) {
    case llvm::Triple::x86_64: return "x86-64";
    case llvm::Triple::aarch64:
    case llvm::Triple::arm: return "generic";
    default: return {};
  }
}

inline bool objectTargetsCompatible(const llvm::Triple &source, const llvm::Triple &target) {
  const auto sourceOS = source.getOS(), targetOS = target.getOS();
  const bool sameOS = sourceOS == targetOS || (sourceOS == llvm::Triple::Darwin && targetOS == llvm::Triple::MacOSX)
                      || (sourceOS == llvm::Triple::MacOSX && targetOS == llvm::Triple::Darwin);
  return source.getArch() == target.getArch() && source.getObjectFormat() == target.getObjectFormat()
         && source.getEnvironment() == target.getEnvironment() && sameOS;
}

inline bool objectLayoutsCompatible(const llvm::Module &source, const llvm::DataLayout &target) {
  const auto &layout = source.getDataLayout();
  llvm::SmallPtrSet<llvm::Type *, 32> visited;
  std::function<bool(llvm::Type *)> visit = [&](llvm::Type *type) {
    if (!visited.insert(type).second) return true;
    if (const auto *const pointer = llvm::dyn_cast<llvm::PointerType>(type)) {
      const auto addressSpace = pointer->getAddressSpace();
      if (layout.getPointerSizeInBits(addressSpace) != target.getPointerSizeInBits(addressSpace)
          || layout.getPointerABIAlignment(addressSpace) != target.getPointerABIAlignment(addressSpace)
          || layout.getPointerPrefAlignment(addressSpace) != target.getPointerPrefAlignment(addressSpace))
        return false;
    } else if (type->isSized()
               && (layout.getTypeStoreSize(type) != target.getTypeStoreSize(type)
                   || layout.getTypeAllocSize(type) != target.getTypeAllocSize(type)
                   || layout.getABITypeAlign(type) != target.getABITypeAlign(type)
                   || layout.getPrefTypeAlign(type) != target.getPrefTypeAlign(type)))
      return false;
    return type->subtypes() ^ forall([&](llvm::Type *subtype) { return visit(subtype); });
  };
  if (!(source.getIdentifiedStructTypes() ^ forall([&](auto *type) { return visit(type); }))) return false;
  if (!(source.globals() ^ forall([&](const auto &global) { return visit(global.getValueType()); }))) return false;
  for (const auto &function : source) {
    if (!visit(function.getFunctionType())) return false;
    for (const auto &instruction : llvm::instructions(function)) {
      if (!visit(instruction.getType())) return false;
      for (const auto &operand : instruction.operands())
        if (!visit(operand->getType())) return false;
    }
  }
  return true;
}

struct KernelObject {
  runtime::ModuleFormat format{};
  runtime::PlatformKind kind{};
  std::vector<std::string> features;
  std::string moduleImage;
  compiletime::Target target{};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string arch{};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string pipelineSpec{};
};

struct KernelBundle {
  std::string moduleName;
  std::vector<KernelObject> objects;
  std::vector<std::pair<bool, polyast::StructLayout>> layouts;
  std::unordered_map<std::string, std::unordered_set<std::string>> readOnlyMembers;
  std::string metadata;
  std::string hostMirrorBitcode;
  std::string mirrorId;
  bool asserts = false;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::string program{};
  std::unordered_map<std::string, polyast::UnionTag> unionTags{};
};

inline KernelBundle recorded(KernelBundle bundle) {
  recordImages(bundle.moduleName, bundle.objects | map([](const auto &object) {
                                    return imageJson(object.kind, object.format, object.features);
                                  }) | to_vector());
  return bundle;
}

struct Options {
  using Target = std::pair<compiletime::TargetSpec, std::string>;

  bool verbose = false;
  bool jit = false;
  std::string executable;
  std::vector<Target> targets;
  std::optional<int> stackDepth;
  std::string emitLibraryPath;
  std::string libraryPath;
  std::set<std::string> libraryCapabilities;
  bool requireOffload = false;

  static std::variant<std::vector<std::string>, Options>
  parseArgs(std::optional<std::string> maybeExe, std::optional<std::string> maybeVerbose, std::optional<std::string> maybeTargets,
            std::optional<std::string> maybeStackDepth = {}, std::optional<std::string> maybeJit = {},
            std::optional<std::string> maybeEmitLibrary = {}, std::optional<std::string> maybeLibraryPath = {},
            std::optional<std::string> maybeLibraryCapabilities = {}, std::optional<std::string> maybeRequireOffload = {}) {
    Options opts;
    std::vector<std::string> errors;
    if (auto verbose = maybeVerbose) opts.verbose = *verbose == "1";
    if (auto jit = maybeJit) opts.jit = *jit == "1";
    if (auto require = maybeRequireOffload) opts.requireOffload = *require == "1";
    if (auto emit = maybeEmitLibrary) opts.emitLibraryPath = *emit;
    if (auto path = maybeLibraryPath) opts.libraryPath = *path;
    if (auto capabilities = maybeLibraryCapabilities) {
      opts.libraryCapabilities = *capabilities ^ split(',') ^ filter([](const auto &x) { return !x.empty(); }) ^ to<std::set>();
      capabilityErrors(std::vector<std::string>(opts.libraryCapabilities.begin(), opts.libraryCapabilities.end())) ^ append_to(errors);
    }
    if (auto exe = maybeExe) opts.executable = *exe;
    else errors.emplace_back("exe argument missing");
    if (auto depth = maybeStackDepth) {
      if (auto n = parsePositiveInt(*depth)) opts.stackDepth = *n;
      else errors.emplace_back("invalid stack depth: " + *depth);
    }
    if (auto targets = maybeTargets) {
      for (const auto &rawEntry : *targets ^ split(';')) {
        const auto compileAndRuntime = rawEntry ^ split_once('!');
        const auto rawArchAndFeaturesList = compileAndRuntime ? compileAndRuntime->first : rawEntry;
        const auto archAndFeatures = rawArchAndFeaturesList ^ split_once('@');
        if (!archAndFeatures) {
          errors.emplace_back("Missing or invalid placement of arch and feature separator '@' in " + rawArchAndFeaturesList);
          continue;
        }
        if (auto s = polyregion::compiletime::TargetSpec::findByName(archAndFeatures->first); s) {
          archAndFeatures->second //
              ^ split(',')        //
              ^ for_each([&](const auto &feature) { opts.targets.emplace_back(*s, feature); });
        } else errors.emplace_back("Unknown arch " + archAndFeatures->first);
      }
      opts.targets = opts.targets ^ distinct_by([](const auto &t) { return std::pair{t.first.codegen, t.second}; });
    } else errors.emplace_back("target argument missing");
    if (errors.empty()) return opts;
    else return errors;
  }

  static std::variant<std::vector<std::string>, Options> parseArgs(const std::vector<std::string> &args) {
    const auto parseSuffix = [&](const std::string &key) -> std::optional<std::string> {
      const auto prefix = key + "=";
      return args ^ collect_first([&](const auto &arg) -> std::optional<std::string> {
               if (arg ^ starts_with(prefix)) return arg.substr(prefix.size());
               return {};
             });
    };
    return parseArgs(parseSuffix(PolyfrontExe), parseSuffix(PolyfrontVerbose), parseSuffix(PolyfrontTargets),
                     parseSuffix(PolyfrontStackDepth), parseSuffix(PolyfrontJit), parseSuffix(PolyfrontEmitLibrary),
                     parseSuffix(PolyfrontLibraryPath), parseSuffix(PolyfrontLibraryCapabilities), parseSuffix(PolyfrontRequireOffload));
  }

  static std::variant<std::vector<std::string>, Options> parseArgsFromEnv() {
    const auto readEnv = [&](const auto &key) -> std::optional<std::string> {
      if (auto env = std::getenv(key)) return env;
      else return {};
    };
    return parseArgs(readEnv(PolyfrontExe), readEnv(PolyfrontVerbose), readEnv(PolyfrontTargets), readEnv(PolyfrontStackDepth),
                     readEnv(PolyfrontJit), readEnv(PolyfrontEmitLibrary), readEnv(PolyfrontLibraryPath),
                     readEnv(PolyfrontLibraryCapabilities), readEnv(PolyfrontRequireOffload));
  }
};

inline KernelObject kernelObjectOf(const Options &opts, const compiletime::TargetSpec &target, const std::string &arch) {
  return KernelObject{.format = target.moduleFormat,
                      .kind = target.platformKind(),
                      .features = passes::jitFeaturesFor(target.codegen, arch),
                      .moduleImage = {},
                      .target = target.codegen,
                      .arch = arch,
                      .pipelineSpec = passes::arenaPassesFor(target.codegen, arch, opts.stackDepth)};
}

static std::variant<std::string, polyast::CompileResult> compileProgram(const polyfront::Options &opts,        //
                                                                        const polyast::Program &p,             //
                                                                        const compiletime::TargetSpec &target, //
                                                                        const std::string &arch,               //
                                                                        const std::vector<std::string> &extraArgs = {}) {
  auto data = polyast::hashed_program_to_msgpack(p);

  // Use createTemporaryFile (returns path, closes its FD) rather than fs::TempFile (keeps the FD
  // open + on Windows opens with FILE_FLAG_DELETE_ON_CLOSE). A held parent FD blocks the child
  // from opening via Windows file sharing; closing it deletes the file outright. Either way the
  // child's read_struct throws "Cannot open ..." into SEH 0xE06D7363.
  llvm::SmallString<128> inputPath, outputPath;
  if (const auto ec = llvm::sys::fs::createTemporaryFile("polyfront-in", "msgpack", inputPath))
    return "Failed to create temp input file: " + ec.message();
  if (const auto ec = llvm::sys::fs::createTemporaryFile("polyfront-out", "msgpack", outputPath)) {
    llvm::sys::fs::remove(inputPath);
    return "Failed to create temp output file: " + ec.message();
  }
  const auto cleanup = llvm::scope_exit([&] {
    llvm::sys::fs::remove(inputPath);
    llvm::sys::fs::remove(outputPath);
  });

  {
    std::error_code ec;
    llvm::raw_fd_ostream file(inputPath, ec, llvm::sys::fs::OF_None);
    if (ec) return "Failed to open temp input file for writing: " + ec.message();
    file.write(reinterpret_cast<const char *>(data.data()), data.size());
    file.flush();
  }

  std::vector<llvm::StringRef> args{//
                                    "",         "--polyc",        inputPath.str(), "--out", outputPath.str(),
                                    "--target", target.canonical, "--arch",        arch};
  extraArgs ^ append_to(args);

  if (opts.verbose) {
    (llvm::errs() << (args | prepend(opts.executable) | mk_string(" ", [](const auto &s) { return s.data(); })) << "\n").flush();
  }

  if (const int code = llvm::sys::ExecuteAndWait(opts.executable, args); code != 0)
    return "Non-zero exit code for task: " + (args ^ mk_string(" ", [](const auto &s) { return s.str(); }));

  auto BufferOrErr = llvm::MemoryBuffer::getFile(outputPath);

  if (const auto Err = BufferOrErr.getError()) return "Failed to read output buffer: " + toString(llvm::errorCodeToError(Err));
  // The polycpp clang plugin is built with -fno-exceptions, so a throw from `from_msgpack(empty)`
  // would unwind into terminate(); return a string error here instead of letting it propagate.
  if ((*BufferOrErr)->getBufferSize() == 0)
    return "Empty output from polyc subprocess (exit code was zero, this is a polyc bug) for task: "
           + (args ^ mk_string(" ", [](const auto &s) { return s.str(); }));
  const auto *begin = reinterpret_cast<const uint8_t *>((*BufferOrErr)->getBufferStart());
  const auto *end = begin + (*BufferOrErr)->getBufferSize();
  return polyast::compileresult_from_msgpack(begin, end);
}

struct HostMirrorResult {
  std::optional<std::string> error;
  std::string bitcode;
};

static HostMirrorResult compileHostMirror(const polyfront::Options &opts,  //
                                          const polyast::Program &program, //
                                          const std::string &passSpec) {
  auto result = compileProgram(opts, program, compiletime::TargetSpec::host(), "native", {"--host-mirroring", "--passes", passSpec});
  if (auto *err = std::get_if<std::string>(&result)) return {*err, {}};
  const auto &r = std::get<polyast::CompileResult>(result);
  if (r.binary) return {std::nullopt, std::string(reinterpret_cast<const char *>(r.binary->data()), r.binary->size())};
  return {std::nullopt, {}};
}

struct ManagedHostMirror {
  std::string bitcode;
  std::string mirrorId;
  std::optional<std::string> error;
};

static ManagedHostMirror compileManagedHostMirror(const Options &opts, const polyast::Program &program, const runtime::PlatformKind kind,
                                                  const std::string &moduleId) {
  const auto managed = [](const auto &t, const auto &) { return t.platformKind() == runtime::PlatformKind::Managed; };
  if (kind != runtime::PlatformKind::Managed || !(opts.targets ^ exists(managed))) return {};
  // physical backends (cuda/hsa Compiletime mirror) consume this host prelude; binding-slot targets
  // marshal through the runtime arena and ignore it
  const auto id = mirror::idFor(moduleId);
  if (auto res = compileHostMirror(opts, program, passes::hostMirror(id)); res.error)
    return {.bitcode = {}, .mirrorId = {}, .error = res.error};
  else return {.bitcode = std::move(res.bitcode), .mirrorId = id, .error = std::nullopt};
}

} // namespace polyregion::polyfront
