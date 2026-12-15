#include "driver_polyc.h"

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <ios>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "aspartame/optional.hpp"
#include "aspartame/string.hpp"
#include "aspartame/unordered_map.hpp"
#include "aspartame/vector.hpp"
#include "fmt/format.h"
#include "magic_enum/magic_enum.hpp"

#include "polyregion/io.hpp"
#include "polyregion/polypass.h"

#include "ast.h"
#include "compiler.h"
#include "driver_package.h"
#include "fire.hpp"
#include "generated/polypass_symbols.h"
#include "polyast_codec.h"

using namespace polyregion;
using namespace aspartame;

// See https://stackoverflow.com/a/39758021/896997
template <typename T = std::byte> static std::vector<T> readFromStdIn() {
  std::freopen(nullptr, "rb", stdin);
  if (std::ferror(stdin)) throw std::runtime_error(std::strerror(errno));
  std::size_t len;
  std::array<T, 1024> buf{};
  std::vector<T> input;
  while ((len = std::fread(buf.data(), sizeof(buf[0]), buf.size(), stdin)) > 0) {
    if (std::ferror(stdin) && !std::feof(stdin)) throw std::runtime_error(std::strerror(errno));
    input.insert(input.end(), buf.data(), buf.data() + len); // append to vector
  }
  return input;
}

static std::string targetDescription = [] {
  const std::string targets =
      compiletime::TargetSpec::registry() ^ mk_string("\n\t", "\n\t", "", [](const compiletime::TargetSpec &s) {
        std::string names(s.canonical);
        names += s.aliases ^ mk_string("", [](const auto &a) { return "|" + std::string(a); });
        return names + ": \t" + std::string(magic_enum::enum_name(s.codegen)) + " via " + std::string(magic_enum::enum_name(s.runtime));
      });
  const std::string env = std::string("\n\nEnvironment:\n  ") + polypass::abi::EnvPlugins
                          + " - PATH-separated list of PolyPass plugin paths (libpolypass.so / polypass.js). "
                            "Overrides the bundled default plugin.";
  return "PolyAST to object code compiler.\nSupported targets:" + targets + env;
}();

namespace {
int fired_main(fire::optional<std::string> maybePath = // NOLINT(*-unnecessary-value-param)
               fire::arg({0, "Input source, in either JSON or MessagePack format. Format is auto detected based on ASCII ranges."}),
               std::string out = // NOLINT(*-unnecessary-value-param)
               fire::arg({"-o", "--out", "Output binary name"}, "-"),
               std::string rawTarget = //
               fire::arg({"-m", "--target", "Output target, see program description for a list of supported targets"}, "host"),
               std::string rawArch = //
               fire::arg({"-a", "--arch", "Target architecture (e.g sm_35, gfx906, skylake)"}, "native"),
               int rawOpt = //
               fire::arg({"-O", "--opt", "Optimisation level, from 0 (no optimisation) to 4 (unsafe optimisations)"}, 3),
               std::string passes = //
               fire::arg({"-p", "--passes",
                          "PolyPass pipeline spec: `;`-separated `Name(k=v,k=v)` steps. "
                          "Empty selects the default."},
                         ""),
               int rawWorkgroupMemoryBytes = //
               fire::arg({"--workgroup-memory-bytes", "Workgroup-local storage capacity in bytes; zero selects the target default"}, 0),
               bool hostMirroring = //
               fire::arg({"--host-mirroring", "Compile only the generated Host-affinity functions and emit LLVM bitcode"}),
               bool emitAst = //
               fire::arg({"--emit-ast", "Skip the backend and write the post-pass program as MessagePack polyAST"}),
               std::string exportName = //
               fire::arg({"--export", "With --emit-ast, narrow the export seed to this symbol so a pruning pass keeps only its "
                                      "closure; absent leaves every export seeded"},
                         ""),
               bool listExports = //
               fire::arg({"--list-exports", "Print the exported symbol names, one per line, and exit"}),
               bool verbose = fire::arg({"--verbose", "-v", "Verbose output"})

) {
  return compiletime::TargetSpec::findByName(rawTarget) //
         ^ fold(
             [&](const auto &spec) {
               const auto target = spec.codegen;
               compiletime::OptLevel opt;
               switch (rawOpt) {
                 case 0: opt = compiletime::OptLevel::O0; break;
                 case 1: opt = compiletime::OptLevel::O1; break;
                 case 2: opt = compiletime::OptLevel::O2; break;
                 case 3: opt = compiletime::OptLevel::O3; break;
                 case 4: opt = compiletime::OptLevel::Ofast; break;
                 default: fmt::print(stderr, "Unknown optimisation level: {}\n", rawOpt); return EXIT_FAILURE;
               }

               auto bytes = maybePath ? polyregion::read_struct<uint8_t>(maybePath.value()) : readFromStdIn<uint8_t>();
               auto isJson = bytes ^ forall([](const auto &c) { return c <= 127; });

               try {
                 auto program = [&] {
                   if (isJson) {
                     const auto raw = nlohmann::json::parse(bytes.begin(), bytes.end());
                     return polyast::program_from_json(polyast::hashed_from_json(raw));
                   }
                   return polyast::hashed_program_from_msgpack(bytes.data(), bytes.data() + bytes.size());
                 }();

                 const auto exportsOf = [](const polyast::Program &p) {
                   return p.functions ^ collect([](const auto &f) {
                            return f.visibility.template is<polyast::FunctionVisibility::Exported>() ? std::optional{fqcn(f.decl.name)}
                                                                                                     : std::nullopt;
                          });
                 };

                 if (listExports) {
                   for (auto &name : exportsOf(program) ^ sort())
                     fmt::print("{}\n", name);
                   return EXIT_SUCCESS;
                 }

                 const auto writeOut = [&](const auto &bytes, std::ios_base::openmode mode) {
                   if (out == "-") {
                     std::freopen(nullptr, "wb", stdout);
                     std::fwrite(bytes.data(), sizeof(std::byte), bytes.size(), stdout);
                   } else {
                     std::ofstream outStream(out, std::ios_base::binary | std::ios_base::out | mode);
                     outStream.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
                   }
                 };

                 if (emitAst) {
                   if (!exportName.empty()) {
                     const auto known = exportsOf(program);
                     if (!(known ^ contains(exportName))) {
                       fmt::print(stderr, "[POLYC] Unknown export `{}`; the program exports: {}\n", exportName, known ^ mk_string(", "));
                       return EXIT_FAILURE;
                     }
                     for (auto &f : program.functions)
                       if (f.visibility.template is<polyast::FunctionVisibility::Exported>() && fqcn(f.decl.name) != exportName)
                         f.visibility = polyast::FunctionVisibility::Internal();
                   }
                   // an empty spec means no passes here, not the compile default: FullOpt on an entry-less library
                   // prunes it to nothing
                   const auto shaken = passes.empty() ? program : compiler::runPipeline(program, passes);
                   const auto astBytes = polyast::hashed_program_to_msgpack(shaken);
                   writeOut(astBytes, std::ios_base::trunc);
                   if (verbose)
                     fmt::print(stderr, "[POLYC] Wrote polyAST {} ({} functions, {} structs, {} bytes)\n", out, shaken.functions.size(),
                                shaken.defs.size(), astBytes.size());
                   return EXIT_SUCCESS;
                 }

                 compiler::initialise();
                 if (verbose) fmt::print(stderr, "[POLYC] Compiling program:\n=================\n{}\n=================\n", repr(program));

                 if (rawWorkgroupMemoryBytes < 0) {
                   fmt::print(stderr, "Workgroup-local storage capacity must not be negative: {}\n", rawWorkgroupMemoryBytes);
                   return EXIT_FAILURE;
                 }
                 auto options = compiler::Options{target, rawArch, passes, hostMirroring};
                 if (rawWorkgroupMemoryBytes != 0) options.workgroupMemoryBytes = static_cast<uint32_t>(rawWorkgroupMemoryBytes);
                 auto compilation = compiler::compile(program, options, opt);
                 if (verbose) fmt::print(stderr, "{}\n", repr(compilation));
                 if (!compilation.messages.empty()) fmt::print(stderr, "{}\n", compilation.messages);
                 writeOut(compileresult_to_msgpack(compilation), std::ios_base::app);
               } catch (const std::exception &e) {
                 fmt::print(stderr, "[POLYC] {}\n", e.what());
                 return EXIT_FAILURE;
               }
               return EXIT_SUCCESS;
             },
             [&] {
               fmt::print(stderr, "Unknown target: {}\n", rawTarget);
               return EXIT_FAILURE;
             });
}
} // namespace

int polyregion::polyc(int argc, const char *argv[]) {
  if (const auto result = packageDriver(argc, argv)) return *result;
  // NOLINTNEXTLINE(misc-const-correctness)
  PREPARE_FIRE_(argc, argv, false, fired_main, targetDescription);
  fire::_::logger.set_program_descr(FIRE_EXTRACT_2_PAD_(fired_main, targetDescription));
  return FIRE_EXTRACT_1_PAD_(fired_main, targetDescription)();
}
