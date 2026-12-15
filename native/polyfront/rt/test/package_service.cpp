#include <algorithm>
#include <cctype>
#include <unordered_set>

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"

#include <catch2/catch_test_macros.hpp>

#include "polyfront/options_backend.hpp"
#include "polyfront/package_emit.hpp"
#include "polyfront/package_program.hpp"
#include "polyfront/polyc_client.hpp"
#include "polyfront/program_fragment.hpp"

#include "polyast_codec.h"

using namespace polyregion;

namespace {

polyast::FunctionDecl transform(const polyast::Sym &name, const std::string &variable, std::optional<int32_t> exactSizeInBytes = {}) {
  using namespace polyast;
  const auto typeVariable = Type::Var(variable, exactSizeInBytes);
  const auto type = typeVariable.widen();
  const auto pointer = Type::Ptr(type, TypeSpace::Global()).widen();
  const auto extent = ArgExtent::Elements(ArgSizeExpr::Param(2));
  return FunctionDecl(name, {typeVariable}, {},
                      {Arg(Named("in", pointer), {}, ArgBoundary(ArgAccess::Read(), extent)),
                       Arg(Named("out", pointer), {}, ArgBoundary(ArgAccess::Write(), extent)), Arg(Named("n", Type::IntS32()), {}, {})},
                      {}, {}, Type::Unit0(), FunctionAffinity::Host());
}

compiletime::TargetSpec namedTarget(const std::string_view name) { return *compiletime::TargetSpec::findByName(name); }

polyast::Function variant(polyast::FunctionDecl decl, const polyast::Sym &publicName) {
  using namespace polyast;
  return Function(std::move(decl), {}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::RegularCall(), publicName,
                  {"gpu"});
}

} // namespace

TEST_CASE("program fragments merge host functions with device entries") {
  using namespace polyast;
  const auto i32 = Type::IntS32().widen();
  const auto hostDecl = FunctionDecl(Sym({"dispatch"}), {}, {}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Host());
  const auto kernelDecl = FunctionDecl(Sym({"kernel"}), {}, {}, {Arg(Named("out", Type::Ptr(i32, TypeSpace::Global())), {})}, {}, {},
                                       Type::Unit0(), FunctionAffinity::Offload());
  const auto hostKernel = Function(kernelDecl, {Stmt::Return(Expr::Alias(Term::Unit0Const()))}, FunctionVisibility::Internal(),
                                   FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());
  const auto deviceKernel = hostKernel.withBody(
      {Stmt::Var(Named("device", i32), Expr::Alias(Term::IntS32Const(7)), false), Stmt::Return(Expr::Alias(Term::Unit0Const()))});
  const auto host =
      polyfront::packageProgram({Function(hostDecl, {Stmt::Return(Expr::Alias(Term::Unit0Const()))}, FunctionVisibility::Exported(),
                                          FunctionFpMode::Relaxed(), CallConvention::RegularCall()),
                                 hostKernel},
                                {});
  const auto device = polyfront::packageProgram({deviceKernel}, {});
  const auto merged = polyfront::package::mergeProgramFragments(host, device);
  REQUIRE(merged);
  REQUIRE_FALSE(merged.value->entry);
  REQUIRE(merged.value->functions.size() == 2);
  const auto kernel = merged.value->functions ^ aspartame::collect_first([&](const auto &function) -> std::optional<Function> {
                        return function.decl.name == kernelDecl.name ? std::optional{function} : std::nullopt;
                      });
  REQUIRE(kernel);
  CHECK(kernel->convention.is<CallConvention::OffloadEntry>());
  CHECK(kernel->collect_all<Term::IntS32Const>() == std::vector{Term::IntS32Const(7)});
}

TEST_CASE("program fragment merging rejects host entries missing device definitions") {
  using namespace polyast;
  const auto declaration = FunctionDecl(Sym({"portable_kernel"}), {}, {}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Offload());
  const auto entry = Function(
      declaration,
      {Stmt::Var(Named("host", Type::IntS32()), Expr::Alias(Term::IntS32Const(7)), false), Stmt::Return(Expr::Alias(Term::Unit0Const()))},
      FunctionVisibility::Internal(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());
  const auto merged = polyfront::package::mergeProgramFragments(polyfront::packageProgram({entry}, {}), polyfront::packageProgram({}, {}));
  CHECK_FALSE(merged);
  CHECK(merged.errors ^ aspartame::exists([](const auto &error) { return error.find("missing offload entry") != std::string::npos; }));
}

TEST_CASE("program fragment merging keeps same-named host callees distinct from device entries") {
  using namespace polyast;
  const auto decl = FunctionDecl(Sym({"callee"}), {}, {}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Host());
  const auto host =
      polyfront::packageProgram({Function(decl, {Stmt::Return(Expr::Alias(Term::Unit0Const()))}, FunctionVisibility::Internal(),
                                          FunctionFpMode::Relaxed(), CallConvention::RegularCall())},
                                {});
  const auto device =
      polyfront::packageProgram({Function(decl.withAffinity(FunctionAffinity::Offload()), {Stmt::Return(Expr::Alias(Term::Unit0Const()))},
                                          FunctionVisibility::Internal(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry())},
                                {});
  const auto merged = polyfront::package::mergeProgramFragments(host, device);
  REQUIRE(merged);
  CHECK(merged.value->functions.size() == 2);
  CHECK(merged.value->functions ^ aspartame::exists([](const auto &function) { return function.decl.name == Sym({"callee"}); }));
  CHECK(merged.value->functions ^ aspartame::exists([](const auto &function) { return function.decl.name == Sym({"#device", "callee"}); }));
}

TEST_CASE("program fragment merging keeps same-named host and device callees with different ABIs distinct") {
  using namespace polyast;
  const auto name = Sym({"vendor", "callee"});
  const auto hostDecl = FunctionDecl(name, {}, {}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Host());
  const auto deviceDecl = hostDecl.withAffinity(FunctionAffinity::Offload()).withArgs({Arg(Named("value", Type::IntS32()), {})});
  const auto make = [](const FunctionDecl &decl) {
    return Function(decl, {Stmt::Return(Expr::Alias(Term::Unit0Const()))}, FunctionVisibility::Internal(), FunctionFpMode::Relaxed(),
                    CallConvention::RegularCall());
  };
  const auto merged = polyfront::package::mergeProgramFragments(polyfront::packageProgram({make(hostDecl)}, {}),
                                                                polyfront::packageProgram({make(deviceDecl)}, {}));
  REQUIRE(merged);
  REQUIRE(merged.value->functions.size() == 2);
  std::unordered_set<Sym> names;
  for (const auto &function : merged.value->functions)
    CHECK(names.insert(function.decl.name).second);
  CHECK(merged.value->functions
        ^ aspartame::exists([](const auto &function) { return function.decl.name == Sym({"#device", "vendor", "callee"}); }));
}

TEST_CASE("program fragment merging preserves overload signatures") {
  using namespace polyast;
  const auto name = Sym({"overloaded"});
  const auto make = [&](const Type::Any &type, int32_t value) {
    const auto decl = FunctionDecl(name, {}, {}, {Arg(Named("value", type), {})}, {}, {}, type, FunctionAffinity::Offload());
    return Function(decl, {Stmt::Return(Expr::Alias(Term::IntS32Const(value)))}, FunctionVisibility::Internal(), FunctionFpMode::Relaxed(),
                    CallConvention::RegularCall());
  };
  const auto device = polyfront::packageProgram({make(Type::IntS32(), 1), make(Type::Float32(), 2)}, {});
  const auto merged = polyfront::package::mergeProgramFragments(polyfront::packageProgram({}, {}), device);
  REQUIRE(merged);
  REQUIRE(merged.value->functions.size() == 2);
  CHECK(merged.value->functions[0].decl.args.front().named.tpe != merged.value->functions[1].decl.args.front().named.tpe);
}

TEST_CASE("program fragment struct renaming propagates through enclosing device types") {
  using namespace polyast;
  const auto a = Sym({"A"});
  const auto b = Sym({"B"});
  const auto hostA = StructDef(a, {}, {Named("value", Type::IntS32())}, {}, false);
  const auto deviceA = StructDef(a, {}, {Named("value", Type::Float32())}, {}, false);
  const auto bType = Type::Struct(b, {}).widen();
  const auto nestedA = Type::Struct(a, {}).widen();
  const auto hostB = StructDef(b, {}, {Named("nested", nestedA)}, {}, false);
  const auto deviceB = StructDef(b, {}, {Named("nested", nestedA)}, {}, false);
  const auto declaration =
      FunctionDecl(Sym({"callee"}), {}, {}, {Arg(Named("value", bType), {})}, {}, {}, Type::Unit0(), FunctionAffinity::Offload());
  const auto function = Function(declaration, {Stmt::Return(Expr::Alias(Term::Unit0Const()))}, FunctionVisibility::Internal(),
                                 FunctionFpMode::Relaxed(), CallConvention::RegularCall());
  const auto merged = polyfront::package::mergeProgramFragments(polyfront::packageProgram({function}, {hostA, hostB}),
                                                                polyfront::packageProgram({function}, {deviceA, deviceB}));
  REQUIRE(merged);
  CHECK(merged.value->defs ^ aspartame::exists([](const auto &definition) { return definition.name == Sym({"#device", "A"}); }));
  CHECK(merged.value->defs ^ aspartame::exists([](const auto &definition) { return definition.name == Sym({"#device", "B"}); }));
}

TEST_CASE("program fragment merging rejects mismatched offload entry ABIs") {
  using namespace polyast;
  const auto name = Sym({"kernel"});
  const auto entry = [&](const Type::Any &type) {
    const auto declaration =
        FunctionDecl(name, {}, {}, {Arg(Named("value", type), {})}, {}, {}, Type::Unit0(), FunctionAffinity::Offload());
    return Function(declaration, {Stmt::Return(Expr::Alias(Term::Unit0Const()))}, FunctionVisibility::Internal(), FunctionFpMode::Relaxed(),
                    CallConvention::OffloadEntry());
  };
  const auto merged = polyfront::package::mergeProgramFragments(polyfront::packageProgram({entry(Type::IntS32())}, {}),
                                                                polyfront::packageProgram({entry(Type::IntS64())}, {}));
  CHECK_FALSE(merged);
  CHECK(merged.errors ^ aspartame::exists([](const auto &error) { return error.find("offload entry ABI") != std::string::npos; }));
}

TEST_CASE("program fragment merging renames body-local entry types outside the entry ABI") {
  using namespace polyast;
  const auto name = Sym({"LocalState"});
  const auto type = Type::Struct(name, {}).widen();
  const auto declaration = FunctionDecl(Sym({"kernel"}), {}, {}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Offload());
  const auto entry = Function(
      declaration, {Stmt::Var(Named("local", type), std::optional<Expr::Any>{}, true), Stmt::Return(Expr::Alias(Term::Unit0Const()))},
      FunctionVisibility::Internal(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());
  const auto hostDefinition = StructDef(name, {}, {Named("value", Type::IntS32())}, {}, false);
  const auto deviceDefinition = StructDef(name, {}, {Named("value", Type::Float32())}, {}, false);
  const auto merged = polyfront::package::mergeProgramFragments(polyfront::packageProgram({entry}, {hostDefinition}),
                                                                polyfront::packageProgram({entry}, {deviceDefinition}));
  REQUIRE(merged);
  CHECK(merged.value->defs ^ aspartame::exists([](const auto &definition) { return definition.name == Sym({"#device", "LocalState"}); }));
}

TEST_CASE("program fragment merging uses device layouts for host launch sizes") {
  using namespace polyast;
  const auto name = Sym({"LaunchStorage"});
  const auto type = Type::Struct(name, {}).widen();
  const auto host =
      Function(FunctionDecl(Sym({"launch"}), {}, {}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Host()),
               {Stmt::Var(Named("bytes", Type::IntU64()), Expr::SizeOf(type), false), Stmt::Return(Expr::Alias(Term::Unit0Const()))},
               FunctionVisibility::Internal(), FunctionFpMode::Relaxed(), CallConvention::RegularCall());
  const auto device =
      Function(FunctionDecl(Sym({"kernel_body"}), {}, {}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Offload()),
               {Stmt::Var(Named("storage", type), std::optional<Expr::Any>{}, true), Stmt::Return(Expr::Alias(Term::Unit0Const()))},
               FunctionVisibility::Internal(), FunctionFpMode::Relaxed(), CallConvention::RegularCall());
  const auto hostDefinition = StructDef(name, {}, {Named("value", Type::IntS32())}, {}, false);
  const auto deviceDefinition = StructDef(name, {}, {Named("value", Type::IntS64())}, {}, false);
  const auto merged = polyfront::package::mergeProgramFragments(polyfront::packageProgram({host}, {hostDefinition}),
                                                                polyfront::packageProgram({device}, {deviceDefinition}));
  REQUIRE(merged);
  REQUIRE(merged.value->defs.size() == 1);
  CHECK(merged.value->defs.front() == deviceDefinition);
}

TEST_CASE("linked package programs follow the consumer architecture") {
  using polyregion::compiletime::Target;
  const llvm::Triple x86("x86_64-unknown-linux-gnu"), riscv("riscv64-unknown-linux-gnu"), ppc("powerpc64le-unknown-linux-gnu");
  CHECK(polyfront::objectTargetFor(llvm::Triple("x86_64-apple-darwin")) == compiletime::TargetSpec::findByName("x86_64"));
  CHECK(polyfront::objectTargetFor(llvm::Triple("aarch64-apple-darwin")) == compiletime::TargetSpec::findByName("aarch64"));
  CHECK(polyfront::objectTargetFor(llvm::Triple("armv7-unknown-linux-gnueabihf")) == compiletime::TargetSpec::findByName("arm"));
  CHECK(polyfront::objectTargetFor(riscv, riscv) == std::optional(compiletime::TargetSpec::host()));
  CHECK(polyfront::objectTargetFor(ppc, ppc) == std::optional(compiletime::TargetSpec::host()));
  CHECK_FALSE(polyfront::objectTargetFor(riscv, x86));
  CHECK(polyfront::objectCPUFor(llvm::Triple("aarch64-unknown-linux-gnu"), "", x86) == "generic");
  CHECK(polyfront::objectCPUFor(x86, "", x86) == "native");
  CHECK(polyfront::objectCPUFor(x86, "haswell", x86) == "haswell");
  CHECK(polyfront::objectTargetsCompatible(llvm::Triple("aarch64-apple-darwin"), llvm::Triple("arm64-apple-macosx26.0.0")));
  CHECK_FALSE(polyfront::objectTargetsCompatible(llvm::Triple("aarch64-unknown-linux-gnu"), llvm::Triple("arm64-apple-macosx26.0.0")));
  CHECK_FALSE(polyfront::objectTargetsCompatible(llvm::Triple("x86_64-unknown-linux"), llvm::Triple("x86_64-unknown-freebsd")));
  CHECK_FALSE(
      polyfront::objectTargetsCompatible(llvm::Triple("armv7-unknown-linux-gnueabi"), llvm::Triple("armv7-unknown-linux-gnueabihf")));

  llvm::LLVMContext context;
  llvm::Module consumer("consumer", context);
  consumer.setDataLayout("e-p:64:64");
  llvm::Function::Create(llvm::FunctionType::get(llvm::Type::getVoidTy(context), {llvm::PointerType::get(context, 0)}, false),
                         llvm::GlobalValue::ExternalLinkage, "entry", consumer);
  CHECK(polyfront::objectLayoutsCompatible(consumer, llvm::DataLayout("e-p:64:64-p270:32:32")));
  CHECK_FALSE(polyfront::objectLayoutsCompatible(consumer, llvm::DataLayout("e-p:32:32")));
}

TEST_CASE("package service links and compiles a typed consumer program") {
  using namespace polyast;
  using namespace polyast::dsl;
  const auto publicName = Sym({"bar", "transform"});
  const auto publicDecl = transform(publicName, "T");
  const auto implementation = variant(transform(Sym({"implementation", "transform_w4"}), "Element", 4), publicName);
  const auto remoteKernelName = Sym({"implementation", "transform_kernel"});
  const auto contextType = Type::Ptr(Type::IntU8(), TypeSpace::Global()).widen();
  const Named context("#context", contextType);
  auto remoteArgs = implementation.decl.args;
  const auto remoteExtent = ArgExtent::Elements(ArgSizeExpr::Param(3));
  remoteArgs[0] = remoteArgs[0].withBoundary(ArgBoundary(ArgAccess::Read(), remoteExtent));
  remoteArgs[1] = remoteArgs[1].withBoundary(ArgBoundary(ArgAccess::Write(), remoteExtent));
  remoteArgs.insert(remoteArgs.begin(), Arg(context, {}));
  const auto one = Term::IntU32Const(1).widen();
  const auto zero = Term::IntU32Const(0).widen();
  const auto remoteLaunch = Spec::RemoteLaunch(selectNamed(context).widen(), Term::Poison(Type::FnRef(remoteKernelName)).widen(), {}, one,
                                               one, one, zero, zero, zero, zero, {});
  const auto remoteImplementation = implementation.withDecl(implementation.decl.withArgs(remoteArgs))
                                        .withBody({let("launched") = Expr::SpecOp(remoteLaunch).widen(), ret()});
  const auto remoteKernel = Function(FunctionDecl(remoteKernelName, {}, {}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Offload()),
                                     {ret()}, FunctionVisibility::Internal(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());
  const auto pkg = Package(Interface(Sym({"foo"}), {publicDecl}, {}), polyfront::packageProgram({remoteImplementation, remoteKernel}, {}));
  const auto f32 = Type::Float32().widen();
  const auto f32Pointer = Type::Ptr(f32, TypeSpace::Global()).widen();
  const auto rootDecl =
      FunctionDecl(Sym({"__package_program"}), {}, {},
                   {Arg(Named("in", f32Pointer), {}), Arg(Named("out", f32Pointer), {}), Arg(Named("n", Type::IntS32()), {})}, {}, {},
                   Type::Unit0(), FunctionAffinity::Host());
  const auto root =
      Function(rootDecl, {}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::RegularCall(), publicName);
  const auto request =
      ProgramLinkRequest({pkg}, polyfront::packageProgram({root}, {}), {"gpu"}, {ProgramTypeSize(f32, 4)}, std::nullopt, false);
  const auto compiled =
      polyfront::package::compileProgram(request, {}, compiletime::TargetSpec::host(), "native", {{namedTarget("metal1_0"), "host"}}, 8);
  for (const auto &error : compiled.errors)
    UNSCOPED_INFO(error);
  REQUIRE(compiled);
  CHECK(compiled.value->implementations == std::vector<std::string>{"implementation.transform_w4"});
  CHECK(compiled.value->unfit.empty());
  CHECK_FALSE(compiled.value->hostObject.empty());
  REQUIRE(compiled.value->remoteModules.size() == 1);
  CHECK_FALSE(compiled.value->remoteModules.front().image.empty());
  CHECK(compiled.value->remoteModules.front().target == static_cast<int32_t>(compiletime::Target::Source_C_Metal1_0));
  CHECK(std::string(compiled.value->remoteModules.front().image.begin(), compiled.value->remoteModules.front().image.end())
            .find(compiled.value->remoteModules.front().moduleName)
        != std::string::npos);

  const auto distinctKernel = remoteKernel.withBody({let("distinct") = Term::IntS32Const(7), ret()});
  const auto distinctPackage = pkg.withProgram(polyfront::packageProgram({remoteImplementation, distinctKernel}, {}));
  const auto distinctRequest =
      ProgramLinkRequest({distinctPackage}, polyfront::packageProgram({root}, {}), {"gpu"}, {ProgramTypeSize(f32, 4)}, std::nullopt, false);
  const auto distinct = polyfront::package::compileProgram(distinctRequest, {}, compiletime::TargetSpec::host(), "native",
                                                           {{namedTarget("metal1_0"), "host"}}, 8);
  REQUIRE(distinct);
  REQUIRE(distinct.value->remoteModules.size() == 1);
  CHECK(distinct.value->remoteModules.front().moduleName != compiled.value->remoteModules.front().moduleName);

  const auto distinctProfile =
      polyfront::package::compileProgram(request, {}, compiletime::TargetSpec::host(), "native", {{namedTarget("metal1_0"), "host"}}, 9);
  REQUIRE(distinctProfile);
  REQUIRE(distinctProfile.value->remoteModules.size() == 1);
  CHECK(distinctProfile.value->remoteModules.front().moduleName != compiled.value->remoteModules.front().moduleName);

  const auto f64 = Type::Float64().widen();
  const auto f64Pointer = Type::Ptr(f64, TypeSpace::Global()).widen();
  const auto wideRoot = root.withDecl(
      rootDecl.withArgs({Arg(Named("in", f64Pointer), {}), Arg(Named("out", f64Pointer), {}), Arg(Named("n", Type::IntS32()), {})}));
  const auto compileWide = [&](std::vector<ProgramTypeSize> typeSizes) {
    return polyfront::package::compileProgram(
        ProgramLinkRequest({pkg}, polyfront::packageProgram({wideRoot}, {}), {"gpu"}, typeSizes, std::nullopt, false), {},
        compiletime::TargetSpec::host(), "native", {{namedTarget("metal1_0"), "host"}}, 8);
  };
  const auto unfit = compileWide({ProgramTypeSize(f64, 8)});
  for (const auto &error : unfit.errors)
    UNSCOPED_INFO(error);
  REQUIRE(unfit);
  CHECK(unfit.value->unfit == std::vector<std::string>{"no implementation fits `F64` of 8 bytes (sizes: 4)"});
  CHECK(unfit.value->implementations.empty());
  CHECK(unfit.value->hostObject.empty());
  CHECK(unfit.value->remoteModules.empty());
  llvm::SmallString<128> archiveRoot;
  REQUIRE_FALSE(llvm::sys::fs::createUniqueDirectory("polyregion-package-archive", archiveRoot));
  const llvm::scope_exit removeArchive([&] { llvm::sys::fs::remove_directories(archiveRoot); });
  const auto archive = polyfront::package::publishPackage(pkg, archiveRoot.str().str());
  REQUIRE(archive);
  const auto headers = polyfront::package::loadPackageHeaders(*archive.value, polyast::fqcn(publicName));
  REQUIRE(headers);
  CHECK(headers.value->program.functions.size() == 1);
  CHECK(headers.value->program.functions.front().body.empty());
  const auto compileHeaders = [&](const polyast::Function &consumerRoot, std::vector<ProgramTypeSize> typeSizes) {
    return polyfront::package::compileProgram(ProgramLinkRequest({*headers.value}, polyfront::packageProgram({consumerRoot}, {}), {"gpu"},
                                                                 std::move(typeSizes), std::nullopt, false),
                                              {}, compiletime::TargetSpec::host(), "native", {{namedTarget("metal1_0"), "host"}}, 8,
                                              {archive.value->path});
  };
  const auto hydrated = compileHeaders(root, {ProgramTypeSize(f32, 4)});
  for (const auto &error : hydrated.errors)
    UNSCOPED_INFO(error);
  REQUIRE(hydrated);
  CHECK(*hydrated.value == *compiled.value);
  const auto hydratedUnfit = compileHeaders(wideRoot, {ProgramTypeSize(f64, 8)});
  REQUIRE(hydratedUnfit);
  CHECK(hydratedUnfit.value->unfit == unfit.value->unfit);
  const auto missingArchive = polyfront::package::compileProgram(
      ProgramLinkRequest({*headers.value}, polyfront::packageProgram({root}, {}), {"gpu"}, {ProgramTypeSize(f32, 4)}, std::nullopt, false),
      {}, compiletime::TargetSpec::host(), "native", {{namedTarget("metal1_0"), "host"}}, 8, {archive.value->path + ".absent"});
  CHECK_FALSE(missingArchive);

  const auto unlaid = compileWide({});
  REQUIRE_FALSE(unlaid);
  CHECK((unlaid.errors ^ aspartame::exists([](const auto &error) { return error.find("has no layout for `F64`") != std::string::npos; })));
  const auto mismatched =
      polyfront::package::compileProgram(ProgramLinkRequest({pkg}, polyfront::packageProgram({root.withDecl(rootDecl.withArgs({}))}, {}),
                                                            {"gpu"}, {ProgramTypeSize(f32, 4)}, std::nullopt, false),
                                         {}, compiletime::TargetSpec::host(), "native", {{namedTarget("metal1_0"), "host"}}, 8);
  REQUIRE_FALSE(mismatched);
  CHECK((mismatched.errors
         ^ aspartame::exists([](const auto &error) { return error.find("no matching public declaration") != std::string::npos; })));

  CHECK(polyast::offloadEntrySymbol(polyast::Sym({"a", "b"})) != polyast::offloadEntrySymbol(polyast::Sym({"a_b"})));
  CHECK(polyast::offloadEntrySymbol(polyast::Sym({"-_3f"})) != polyast::offloadEntrySymbol(polyast::Sym({"_2d?"})));
}

TEST_CASE("package-service wire formats reject a stale fingerprint") {
  using namespace polyast;
  const auto request = PackageLinkRequest(Interface(Sym({"foo"}), {}, {}), {}, {}, false);
  auto bytes = packagelinkrequest_to_msgpack(request);
  auto hash = bytes.end();
  for (size_t i = 0; i + 32 <= bytes.size(); ++i) {
    if (bytes | aspartame::slice(i, i + 32) | aspartame::forall([](uint8_t value) { return std::isxdigit(value) != 0; })) {
      hash = bytes.begin() + static_cast<ptrdiff_t>(i);
      break;
    }
  }
  REQUIRE(hash != bytes.end());
  *hash = *hash == static_cast<uint8_t>('0') ? static_cast<uint8_t>('1') : static_cast<uint8_t>('0');
  CHECK_THROWS(packagelinkrequest_from_msgpack(bytes));
}

TEST_CASE("Program and Package payloads retain their persistent wire schemas") {
  using namespace polyast;
  const auto program = polyfront::packageProgram({}, {});
  const auto programBytes = hashed_program_to_msgpack(program);
  const auto packageBytes = package_to_msgpack(Package(Interface(Sym({"foo"}), {}, {}), program));
  CHECK(std::holds_alternative<std::string>(decodePackage(programBytes.data(), programBytes.data() + programBytes.size())));
  CHECK(std::holds_alternative<std::string>(decodeHashedProgram(packageBytes.data(), packageBytes.data() + packageBytes.size())));
}
