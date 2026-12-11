#include <algorithm>
#include <cstring>
#include <set>

#include "llvm/Analysis/LoopInfo.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include "aspartame/all.hpp"
#include "aspartame/ext/llvm.hpp"
#include "catch2/catch_all.hpp"
#include "fmt/format.h"
#include "spirv/unified1/spirv.hpp"

#include "polyregion/env_keys.h"
#include "polyregion/group_native.h"

#include "ast.h"
#include "backend/llvm.h"
#include "compiler.h"
#include "generated/polyast.h"
#include "generated/polyast_codec.h"
#include "scoped_env.h"
#include "spirv_val.h"

using namespace aspartame;
using namespace polyregion::polyast;
using namespace polyregion::compiletime;
using namespace Stmt;
using namespace Expr;
using namespace Intr;

static Function mkFn(const std::string &name, std::vector<Arg> args, Type::Any rtn, std::vector<Stmt::Any> body,
                     FunctionVisibility::Any visibility = FunctionVisibility::Exported(),
                     FunctionFpMode::Any fpMode = FunctionFpMode::Relaxed(), bool offloadEntry = false) {
  return Function(FunctionDecl(Sym({name}), {}, std::optional<Arg>{}, std::move(args), {}, {}, std::move(rtn), FunctionAffinity::Offload()),
                  std::move(body), std::move(visibility), std::move(fpMode),
                  offloadEntry ? CallConvention::OffloadEntry().widen() : CallConvention::RegularCall().widen());
}

template <typename C> static const std::string &eventDataOf(const C &c, const std::string &name) {
  const auto event = c.events ^ find_cref([&](const auto &e) { return e.name == name; });
  REQUIRE(event);
  return event->get().data;
}

template <typename C> static const std::string &llvmIrOf(const C &c) { return eventDataOf(c, "ast_to_llvm_ir"); }

static polyregion::backend::LLVMBackend::Options llvmHostOptions() {
  using Backend = polyregion::backend::LLVMBackend;
  switch (polyregion::backend::llvmc::defaultHostTriple().getArch()) {
    case llvm::Triple::x86_64: return {Backend::Target::x86_64, "native"};
    case llvm::Triple::aarch64: return {Backend::Target::AArch64, "native"};
    case llvm::Triple::arm: return {Backend::Target::ARM, "native"};
    case llvm::Triple::riscv64: return {Backend::Target::RISCV64, "native"};
    case llvm::Triple::ppc64le: return {Backend::Target::PPC64LE, "native"};
    default: throw std::logic_error("Unsupported host architecture in LLVM backend test");
  }
}

static Program arenaOffsetCastProgram() {
  using namespace polyregion::polyast::dsl;
  const Named off("off", Type::IntU64());
  const auto ptrTpe = Type::Ptr(Type::IntS8(), TypeSpace::Global());
  const Named ptr("p", ptrTpe);
  Function entry = mkFn("kernel", {}, Type::Unit0(),
                        {
                            Var(off, Expr::Alias(Term::IntU64Const(16).widen()).widen(), false).widen(),
                            Var(ptr, Expr::Cast(selectNamed(off).widen(), ptrTpe).widen(), false).widen(),
                            ret(),
                        },
                        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  return Program(entry, {}, {}, PassPhase::Initial(), {});
}

TEST_CASE("compiler options use target workgroup storage defaults", "[backend]") {
  const polyregion::compiler::Options defaults{};
  const polyregion::compiler::Options amd{Target::Object_LLVM_AMDGCN, "gfx1036"};
  const polyregion::compiler::Options cuda{Target::Object_LLVM_NVPTX64, "sm_89"};
  CHECK(defaults.target == Target::Object_LLVM_HOST);
  CHECK(defaults.workgroupMemoryBytes == polyregion::compiler::DefaultWorkgroupMemoryBytes);
  CHECK(amd.workgroupMemoryBytes == 65536);
  CHECK(cuda.workgroupMemoryBytes == 49152);
}

TEST_CASE("LLVM compares pointers with distinct proven address spaces", "[backend][pointer]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named global("global", Type::Ptr(Type::IntS32(), TypeSpace::Global()));
  const Named local("local", Type::Ptr(Type::IntS32(), TypeSpace::Private()));
  const Named equal("equal", Type::Bool1());
  const Named unequal("unequal", Type::Bool1());
  const Function entry = mkFn("kernel", {Arg(global, {}), Arg(local, {})}, Type::Unit0(),
                              {Var(equal, IntrOp(LogicEq(selectNamed(global), selectNamed(local))).widen(), false).widen(),
                               Var(unequal, IntrOp(LogicNeq(selectNamed(global), selectNamed(local))).widen(), false).widen(), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "Mirror";
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
}

TEST_CASE("LLVM stores a proven private pointer in a generic pointer binding", "[backend][pointer]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named local("local", Type::Ptr(Type::IntS32(), TypeSpace::Private()));
  const Named generic("generic", Type::Ptr(Type::IntS32(), TypeSpace::Global()));
  const Function entry = mkFn("kernel", {Arg(local, {})}, Type::Unit0(),
                              {Var(generic, Alias(selectNamed(local)).widen(), true).widen(),
                               Mut(selectNamed(generic), Alias(selectNamed(local)).widen()).widen(), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "Mirror";
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
}

TEST_CASE("backends follow a cell marker without a member lookup", "[backend][pointer]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym cellName({"Cell"});
  const auto cell = Type::Struct(cellName, {}).widen();
  const StructDef cellDef(cellName, {}, {Named("x", Type::IntS32())}, {}, false);
  const auto pointer = Type::Ptr(cell, TypeSpace::Global()).widen();
  const Named slots("slots", Type::Ptr(pointer, TypeSpace::Global())), q("q", pointer);
  const auto marked = [&](const int32_t i, std::vector<PathStep::Any> tail, const Type::Any &tpe) {
    std::vector<PathStep::Any> steps{PathStep::IndexDyn(Term::IntS32Const(i)), PathStep::Field(polyregion::conventions::CellSlotField)};
    steps.insert(steps.end(), tail.begin(), tail.end());
    return Term::Select(slots, steps, tpe);
  };
  const Function entry =
      mkFn("kernel", {Arg(slots, {})}, Type::Unit0(),
           {Var(q, Expr::Alias(marked(0, {}, pointer)).widen(), false).widen(),
            Mut(marked(1, {PathStep::Deref(), PathStep::Field("x")}, Type::IntS32()), Expr::Alias(Term::IntS32Const(1)).widen()).widen(),
            Mut(marked(1, {}, pointer), Expr::Alias(selectNamed(q)).widen()).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {cellDef}, PassPhase::Initial(), {});

  for (const auto &[target, arch] : std::vector<std::pair<Target, std::string>>{
           {Target::Object_LLVM_HOST, "native"}, {Target::Object_LLVM_NVPTX64, "sm_89"}, {Target::Source_C_OpenCL1_1, ""}}) {
    INFO(static_cast<int>(target));
    const auto compiled = polyregion::compiler::compile(program, {target, arch}, OptLevel::O0);
    INFO(repr(compiled));
    REQUIRE(compiled.binary);
    if (target == Target::Source_C_OpenCL1_1)
      CHECK_FALSE(std::string(compiled.binary->begin(), compiled.binary->end()) ^ contains_slice("cell"));
  }
}

TEST_CASE("LLVM lowers aggregate atomic exchange through an integer of the same width", "[backend][atomic]") {
  polyregion::compiler::initialise();
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const Sym stateName({"AtomicState"});
  const auto state = Type::Struct(stateName, {}).widen();
  const StructDef stateDef(stateName, {}, {Named("value", Type::IntS64())}, {}, false);
  const auto pointerType = Type::Ptr(state, TypeSpace::Global()).widen();
  const Named pointer("pointer", pointerType), value("value", state), expected("expected", state), exchanged("exchanged", state),
      compared("compared", state);
  const Function entry = mkFn("kernel", {Arg(pointer, {}), Arg(value, {}), Arg(expected, {})}, Type::Unit0(),
                              {Var(exchanged,
                                   Expr::SpecOp(Spec::GpuAtomicRMW(AtomicOp::Xchg(), selectNamed(pointer), selectNamed(value),
                                                                   MemScope::System(), MemOrder::SeqCst(), state))
                                       .widen(),
                                   false)
                                   .widen(),
                               Var(compared,
                                   Expr::SpecOp(Spec::GpuAtomicCAS(selectNamed(pointer), selectNamed(expected), selectNamed(value),
                                                                   MemScope::System(), MemOrder::SeqCst(), state))
                                       .widen(),
                                   false)
                                   .widen(),
                               ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options options{Target::Object_LLVM_HOST, "native"};
  options.pipelineSpec = "Mirror";

  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {stateDef}, PassPhase::Initial(), {}), options, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK(llvmIrOf(compiled) ^ contains_slice("atomicrmw xchg ptr"));
  CHECK(llvmIrOf(compiled) ^ contains_slice("cmpxchg ptr"));
  CHECK(llvmIrOf(compiled) ^ contains_slice("i64"));
}

TEST_CASE("LLVM defines aggregate atomic padding before packing storage", "[backend][atomic]") {
  polyregion::compiler::initialise();
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const Sym stateName({"PaddedAtomicState"});
  const auto state = Type::Struct(stateName, {}).widen();
  const StructDef stateDef(stateName, {}, {Named("valid", Type::Bool1()), Named("value", Type::IntS32())}, {}, false);
  const auto pointerType = Type::Ptr(state, TypeSpace::Global()).widen();
  const Named pointer("pointer", pointerType), value("value", state), exchanged("exchanged", state);
  const Function entry = mkFn("kernel", {Arg(pointer, {}), Arg(value, {})}, Type::Unit0(),
                              {Var(exchanged,
                                   Expr::SpecOp(Spec::GpuAtomicRMW(AtomicOp::Xchg(), selectNamed(pointer), selectNamed(value),
                                                                   MemScope::System(), MemOrder::SeqCst(), state))
                                       .widen(),
                                   false)
                                   .widen(),
                               ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options options{Target::Object_LLVM_HOST, "native"};
  options.pipelineSpec = "Mirror";

  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {stateDef}, PassPhase::Initial(), {}), options, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK(llvmIrOf(compiled) ^ contains_slice("atomicrmw xchg ptr"));
  CHECK(llvmIrOf(compiled) ^ contains_slice("memset"));
}

TEST_CASE("LLVM IR event payloads are opt-in", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv noDebug(polyregion::env::PolyregionDebug, std::nullopt);
  const ScopedEnv noVerbose(polyregion::env::PolycVerboseNames, std::nullopt);
  const Program p = arenaOffsetCastProgram();
  const polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};

  const auto normal = polyregion::compiler::compile(p, opts, OptLevel::O3);
  REQUIRE(normal.binary);
  CHECK(eventDataOf(normal, "ast_to_llvm_ir").empty());
  CHECK(eventDataOf(normal, "llvm_to_obj_opt").empty());

  {
    const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
    const auto diagnostic = polyregion::compiler::compile(p, opts, OptLevel::O3);
    REQUIRE(diagnostic.binary);
    CHECK_FALSE(eventDataOf(diagnostic, "ast_to_llvm_ir").empty());
    CHECK_FALSE(eventDataOf(diagnostic, "llvm_to_obj_opt").empty());
  }
}

TEST_CASE("LLVM backend lowers an erased kernel handle local", "[backend][callable]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto fnTpe = Type::FnRef(Sym({"kernel"})).widen();
  const auto erasedTpe = Type::Ptr(Type::Nothing(), TypeSpace::Global()).widen();
  const Named handle("handle", erasedTpe);
  const Function entry =
      mkFn("entry", {}, Type::Unit0(), {Var(handle, Expr::Alias(Term::Poison(fnTpe).widen()).widen(), false).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options options{Target::Object_LLVM_HOST, "native"};
  options.pipelineSpec = "FullOpt(level=0)";

  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), options, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
}

TEST_CASE("entry-less libraries compile their exported closure", "[backend][library]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Function helper = mkFn("helper", {}, Type::IntS32(), {ret(Term::IntS32Const(42))}, FunctionVisibility::Internal());
  const Function exported =
      mkFn("exported", {}, Type::IntS32(), {ret(Expr::Invoke(Type::FnRef(helper.decl.name), {}, {}, {}, Type::IntS32()).widen())},
           FunctionVisibility::Exported());
  const Program library({}, {exported, helper}, {}, PassPhase::Initial(), {});

  polyregion::compiler::Options llvmOptions{Target::Object_LLVM_HOST, "native"};
  llvmOptions.pipelineSpec = "DeadFunctionElimination";
  const auto object = polyregion::compiler::compile(library, llvmOptions, OptLevel::O0);
  REQUIRE(object.binary);
  CHECK(object.entryArgs.empty());

  polyregion::compiler::Options sourceOptions{Target::Source_C_C11, ""};
  sourceOptions.pipelineSpec = "DeadFunctionElimination";
  const auto source = polyregion::compiler::compile(library, sourceOptions, OptLevel::O0);
  REQUIRE(source.binary);
  CHECK(source.entryArgs.empty());
  CHECK_THAT(std::string(source.binary->begin(), source.binary->end()), Catch::Matchers::ContainsSubstring("exported"));
}

TEST_CASE("host runtime failures lower to a host assert instead of an abort", "[backend][host]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto pointer = Type::Ptr(Type::IntU8(), TypeSpace::Global());
  const Named context("context", pointer);
  const Named memory("memory", pointer);
  const Function driver = mkFn(
      "driver", {Arg(context, {})}, Type::Unit0(),
      {Var(memory, Expr::SpecOp(Spec::RemoteAlloc(selectNamed(context).widen(), Term::IntU64Const(64).widen())).widen(), false).widen(),
       Var(Named("freed", Type::Unit0()), Expr::SpecOp(Spec::RemoteFree(selectNamed(context).widen(), selectNamed(memory).widen())).widen(),
           false)
           .widen(),
       ret()},
      FunctionVisibility::Exported());
  const Function host(FunctionDecl(driver.decl.name, {}, {}, driver.decl.args, {}, {}, Type::Unit0(), FunctionAffinity::Host()),
                      driver.body, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::RegularCall().widen());
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled =
      polyregion::compiler::compile(Program(host, {}, {}, PassPhase::Initial(), {}), {Target::Object_LLVM_HOST, "native"}, OptLevel::O0);
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  INFO(ir);
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("polyrt_remote_failed"));
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("__polyregion_builtin_assert"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("polyrt_abort"));
}

TEST_CASE("population count uses native backends with portable C source fallbacks", "[backend][intrinsic]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named value("value", Type::IntU32());
  const Function entry = mkFn("population_count", {Arg(value, {})}, Type::IntU32(),
                              {ret(Expr::IntrOp(Intr::PopCount(selectNamed(value), Type::IntU32())).widen())},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed());
  const Program program(entry, {}, {}, PassPhase::Initial(), {});

  {
    const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
    const auto compiled = polyregion::compiler::compile(program, {Target::Object_LLVM_HOST, "native"}, OptLevel::O0);
    REQUIRE(compiled.binary);
    CHECK(llvmIrOf(compiled) ^ contains_slice("llvm.ctpop.i32"));
  }

  for (const auto &[target, arch] : std::vector<std::pair<Target, std::string>>{
           {Target::Object_LLVM_NVPTX64, "sm_35"},
           {Target::Object_LLVM_AMDGCN, "gfx906"},
           {Target::Object_LLVM_SPIRV64_Kernel, ""},
           {Target::Object_LLVM_SPIRV_GLCompute, ""},
       }) {
    INFO(static_cast<int>(target));
    REQUIRE(polyregion::compiler::compile(program, {target, arch}, OptLevel::O0).binary);
  }

  const auto source = [&](const Program &input, const Target target) {
    const auto compiled = polyregion::compiler::compile(input, {target, ""}, OptLevel::O0);
    REQUIRE(compiled.binary);
    return std::string(compiled.binary->begin(), compiled.binary->end());
  };

  const auto c11 = source(program, Target::Source_C_C11);
  CHECK(c11 ^ contains_slice("_polyregion_popcount_u32"));
  CHECK_FALSE(c11 ^ contains_slice("_polyregion_popcount_u64"));
  CHECK(c11 ^ contains_slice("#define POLY_POPCOUNT32(x) _polyregion_popcount_u32(x)"));

  const auto opencl = source(program, Target::Source_C_OpenCL1_1);
  CHECK(opencl ^ contains_slice("__OPENCL_C_VERSION__ >= 120"));
  CHECK(opencl ^ contains_slice("#define POLY_POPCOUNT32(x) popcount(x)"));
  CHECK(opencl ^ contains_slice("#define POLY_POPCOUNT32(x) _polyregion_popcount_u32(x)"));
  CHECK_FALSE(opencl ^ contains_slice("POLY_POPCOUNT64"));

  const auto metal = source(program, Target::Source_C_Metal1_0);
  CHECK(metal ^ contains_slice("metal::popcount("));
  CHECK_FALSE(metal ^ contains_slice("_polyregion_popcount_u32"));

  const Named wideValue("value", Type::IntU64());
  const Function wideEntry = mkFn("population_count", {Arg(wideValue, {})}, Type::IntU64(),
                                  {ret(Expr::IntrOp(Intr::PopCount(selectNamed(wideValue), Type::IntU64())).widen())},
                                  FunctionVisibility::Exported(), FunctionFpMode::Relaxed());
  const Program wideProgram(wideEntry, {}, {}, PassPhase::Initial(), {});
  {
    const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
    const auto compiled = polyregion::compiler::compile(wideProgram, {Target::Object_LLVM_HOST, "native"}, OptLevel::O0);
    REQUIRE(compiled.binary);
    CHECK(llvmIrOf(compiled) ^ contains_slice("llvm.ctpop.i64"));
  }
  const auto wideC11 = source(wideProgram, Target::Source_C_C11);
  CHECK(wideC11 ^ contains_slice("_polyregion_popcount_u64"));
  CHECK_FALSE(wideC11 ^ contains_slice("_polyregion_popcount_u32"));
  const auto wideOpencl = source(wideProgram, Target::Source_C_OpenCL1_1);
  CHECK(wideOpencl ^ contains_slice("#define POLY_POPCOUNT64(x) popcount(x)"));
  CHECK(wideOpencl ^ contains_slice("#define POLY_POPCOUNT64(x) _polyregion_popcount_u64(x)"));
}

static std::string spirvBytes(const std::vector<uint32_t> &words) {
  return {reinterpret_cast<const char *>(words.data()), words.size() * sizeof(uint32_t)};
}

static std::vector<uint32_t> spirvWords(const std::string &bytes) {
  std::vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
  std::memcpy(words.data(), bytes.data(), bytes.size());
  return words;
}

static std::vector<std::vector<uint32_t>> spirvInstructions(const std::vector<uint32_t> &words) {
  std::vector<std::vector<uint32_t>> instructions;
  for (size_t i = 5; i < words.size(); i += words[i] >> 16)
    instructions.emplace_back(words.begin() + static_cast<long>(i), words.begin() + static_cast<long>(i + (words[i] >> 16)));
  return instructions;
}

TEST_CASE("module-processed markers follow the debug names and precede the annotations", "[backend][spirv]") {
  const auto words =
      std::vector<std::vector<uint32_t>>{
          {spv::MagicNumber, 0x00010400u, 0u, 8u, 0u},
          {(2u << 16) | spv::OpCapability, spv::CapabilityShader},
          {(3u << 16) | spv::OpName, 5u, 0x00007661u}, // "av"
          {(4u << 16) | spv::OpDecorate, 5u, spv::DecorationBinding, 7u},
          {(4u << 16) | spv::OpTypeInt, 6u, 32u, 0u},
      }
      ^ flatten();
  const auto expected =
      std::vector<std::vector<uint32_t>>{
          {spv::MagicNumber, 0x00010400u, 0u, 8u, 0u},
          {(2u << 16) | spv::OpCapability, spv::CapabilityShader},
          {(3u << 16) | spv::OpName, 5u, 0x00007661u},
          {(2u << 16) | spv::OpModuleProcessed, 0x00373d6bu}, // "k=7"
          {(4u << 16) | spv::OpDecorate, 5u, spv::DecorationBinding, 7u},
          {(4u << 16) | spv::OpTypeInt, 6u, 32u, 0u},
      }
      ^ flatten();
  CHECK(spirvWords(polyregion::backend::llvmc::appendSpirvModuleProcessed(spirvBytes(words), "k=7")) == expected);
}

TEST_CASE("SPIR-V addresses an aggregate local's leading scalar through a GEP", "[backend][spirv]") {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(R"(
%inner = type { ptr addrspace(4), i64 }
%outer = type { %inner }
declare void @llvm.memcpy.p0.p1.i64(ptr, ptr addrspace(1), i64, i1)
define spir_kernel void @kernel(ptr addrspace(1) %src, ptr addrspace(4) %p) {
  %local = alloca %outer, align 8
  call void @llvm.memcpy.p0.p1.i64(ptr %local, ptr addrspace(1) %src, i64 16, i1 false)
  %leaf = load ptr addrspace(4), ptr %local, align 8
  store ptr addrspace(4) %p, ptr %local, align 8
  ret void
}
)",
                                                diagnostic, context);
  REQUIRE(module);
  auto &kernel = *module->getFunction("kernel");
  polyregion::backend::llvmc::restoreLeafGeps(kernel);
  const auto accesses = llvm::instructions(kernel) ^ collect([](llvm::Instruction &I) -> std::optional<llvm::Value *> {
                          if (auto *load = llvm::dyn_cast<llvm::LoadInst>(&I)) return load->getPointerOperand();
                          if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&I)) return store->getPointerOperand();
                          return std::nullopt;
                        });
  REQUIRE(accesses.size() == 2);
  for (auto *pointer : accesses) {
    auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(pointer);
    REQUIRE(gep);
    CHECK(gep->getSourceElementType()->isStructTy());
    CHECK(gep->getResultElementType()->isPointerTy());
    CHECK(gep->hasAllZeroIndices());
  }
}

TEST_CASE("a workgroup size the kernel never reads still follows the launch", "[backend][spirv][vulkan]") {
  const auto words =
      std::vector<std::vector<uint32_t>>{
          {spv::MagicNumber, 0x00010600u, 0u, 5u, 0u},
          {(2u << 16) | spv::OpCapability, spv::CapabilityShader},
          {(3u << 16) | spv::OpMemoryModel, spv::AddressingModelLogical, spv::MemoryModelGLSL450},
          {(4u << 16) | spv::OpEntryPoint, spv::ExecutionModelGLCompute, 1u, 0x0000006bu}, // "k"
          {(6u << 16) | spv::OpExecutionMode, 1u, spv::ExecutionModeLocalSize, 256u, 1u, 1u},
          {(2u << 16) | spv::OpTypeVoid, 2u},
          {(3u << 16) | spv::OpTypeFunction, 3u, 2u},
          {(5u << 16) | spv::OpFunction, 2u, 1u, spv::FunctionControlMaskNone, 3u},
          {(2u << 16) | spv::OpLabel, 4u},
          {(1u << 16) | spv::OpReturn},
          {(1u << 16) | spv::OpFunctionEnd},
      }
      ^ flatten();
  const auto out = spirvWords(polyregion::backend::llvmc::patchSpirvWorkgroupSpecConstant(spirvBytes(words)));
  const auto instructions = spirvInstructions(out);
  const auto has = [&](const auto &p) { return instructions ^ exists(p); };
  CHECK_FALSE(has([](const auto &x) { return (x[0] & 0xFFFFu) == spv::OpExecutionMode && x[2] == spv::ExecutionModeLocalSize; }));
  for (uint32_t id = 0; id < 3; ++id)
    CHECK(has([&](const auto &x) { return (x[0] & 0xFFFFu) == spv::OpDecorate && x[2] == spv::DecorationSpecId && x[3] == id; }));
  CHECK(has([](const auto &x) {
    return (x[0] & 0xFFFFu) == spv::OpDecorate && x[2] == spv::DecorationBuiltIn && x[3] == spv::BuiltInWorkgroupSize;
  }));
  CHECK(has([](const auto &x) { return (x[0] & 0xFFFFu) == spv::OpSpecConstantComposite; }));
  CHECK(out[3] > words[3]);
}

TEST_CASE("SPIR-V normalises narrowed integer operands", "[backend][spirv]") {
  const std::vector<uint32_t> words{
      spv::MagicNumber,
      0x00010300u,
      0u,
      20u,
      0u,
      (4u << 16) | spv::OpTypeInt,
      1u,
      64u,
      0u,
      (4u << 16) | spv::OpTypeInt,
      2u,
      32u,
      0u,
      (5u << 16) | spv::OpConstant,
      1u,
      3u,
      7u,
      0u,
      (4u << 16) | spv::OpConstant,
      2u,
      4u,
      255u,
      (5u << 16) | spv::OpBitwiseAnd,
      2u,
      5u,
      3u,
      4u,
  };
  const std::string input(reinterpret_cast<const char *>(words.data()), words.size() * sizeof(uint32_t));
  const auto repaired = polyregion::backend::llvmc::normaliseSpirvNarrowIntegerOperands(input);
  REQUIRE(repaired.size() == input.size() + 4 * sizeof(uint32_t));
  const auto *out = reinterpret_cast<const uint32_t *>(repaired.data());
  CHECK(out[3] == 21u);
  const size_t convert = words.size() - 5;
  CHECK(out[convert] == ((4u << 16) | spv::OpUConvert));
  CHECK(out[convert + 1] == 2u);
  CHECK(out[convert + 2] == 20u);
  CHECK(out[convert + 3] == 3u);
  CHECK(out[convert + 4] == ((5u << 16) | spv::OpBitwiseAnd));
  CHECK(out[convert + 7] == 20u);
  CHECK(out[convert + 8] == 4u);

  auto wideningWords = words;
  wideningWords[23] = 1u;
  wideningWords[25] = 4u;
  wideningWords[26] = 3u;
  const std::string widening(reinterpret_cast<const char *>(wideningWords.data()), wideningWords.size() * sizeof(uint32_t));
  CHECK(polyregion::backend::llvmc::normaliseSpirvNarrowIntegerOperands(widening) == widening);

  for (const auto op : {spv::OpBitwiseOr, spv::OpBitwiseXor}) {
    auto variant = words;
    variant[convert] = (5u << 16) | op;
    const std::string blob(reinterpret_cast<const char *>(variant.data()), variant.size() * sizeof(uint32_t));
    const auto normalised = polyregion::backend::llvmc::normaliseSpirvNarrowIntegerOperands(blob);
    REQUIRE(normalised.size() == blob.size() + 4 * sizeof(uint32_t));
    const auto *normalisedWords = reinterpret_cast<const uint32_t *>(normalised.data());
    CHECK(normalisedWords[convert] == ((4u << 16) | spv::OpUConvert));
    CHECK(normalisedWords[convert + 4] == ((5u << 16) | op));
  }

  auto shiftWords = words;
  shiftWords[convert] = (5u << 16) | spv::OpShiftLeftLogical;
  const std::string shiftBlob(reinterpret_cast<const char *>(shiftWords.data()), shiftWords.size() * sizeof(uint32_t));
  const auto normalisedShift = polyregion::backend::llvmc::normaliseSpirvNarrowIntegerOperands(shiftBlob);
  REQUIRE(normalisedShift.size() == shiftBlob.size() + 4 * sizeof(uint32_t));
  const auto *normalisedShiftWords = reinterpret_cast<const uint32_t *>(normalisedShift.data());
  CHECK(normalisedShiftWords[convert] == ((4u << 16) | spv::OpUConvert));
  CHECK(normalisedShiftWords[convert + 4] == ((5u << 16) | spv::OpShiftLeftLogical));
  CHECK(normalisedShiftWords[convert + 7] == 20u);
  CHECK(normalisedShiftWords[convert + 8] == 4u);

  auto extendedWords = words;
  extendedWords.resize(convert);
  extendedWords[3] = 40u;
  const std::vector<uint32_t> vectorAndUnary{
      (4u << 16) | spv::OpTypeVector,
      6u,
      1u,
      2u,
      (4u << 16) | spv::OpTypeVector,
      7u,
      2u,
      2u,
      (3u << 16) | spv::OpUndef,
      6u,
      8u,
      (3u << 16) | spv::OpUndef,
      7u,
      9u,
      (5u << 16) | spv::OpBitwiseAnd,
      7u,
      10u,
      8u,
      9u,
      (4u << 16) | spv::OpNot,
      2u,
      11u,
      3u,
  };
  extendedWords.insert(extendedWords.end(), vectorAndUnary.begin(), vectorAndUnary.end());
  const std::string extendedBlob(reinterpret_cast<const char *>(extendedWords.data()), extendedWords.size() * sizeof(uint32_t));
  const auto normalisedExtended = polyregion::backend::llvmc::normaliseSpirvNarrowIntegerOperands(extendedBlob);
  REQUIRE(normalisedExtended.size() == extendedBlob.size() + 8 * sizeof(uint32_t));
  const auto *normalisedExtendedWords = reinterpret_cast<const uint32_t *>(normalisedExtended.data());
  CHECK(normalisedExtendedWords[extendedWords.size() - 9] == ((4u << 16) | spv::OpUConvert));
  CHECK(normalisedExtendedWords[extendedWords.size() - 8] == 7u);
  CHECK(normalisedExtendedWords[extendedWords.size() - 5] == ((5u << 16) | spv::OpBitwiseAnd));
  CHECK(normalisedExtendedWords[extendedWords.size()] == ((4u << 16) | spv::OpUConvert));
  CHECK(normalisedExtendedWords[extendedWords.size() + 1] == 2u);
  CHECK(normalisedExtendedWords[extendedWords.size() + 4] == ((4u << 16) | spv::OpNot));
}

TEST_CASE("SPIR-V kernels load and store Bool fields as bytes", "[backend][spirv]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym flagsName({"BoolFlags"});
  const auto flagsType = Type::Struct(flagsName, {}).widen();
  const StructDef flagsDef(flagsName, {}, {Named("pad", Type::IntS8()), Named("flag", Type::Bool1())}, {}, false);
  const Named flags("flags", Type::Ptr(flagsType, TypeSpace::Global()));
  const auto flagField = [&] { return Term::Select(flags, {PathStep::Deref().widen(), PathStep::Field("flag").widen()}, Type::Bool1()); };
  const Function entry = mkFn(
      "copy_flag", {Arg(flags, {})}, Type::Unit0(),
      {Mut(flagField(), Expr::Alias(flagField().widen()).widen()).widen(), Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {flagsDef}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV64_Kernel, ""}, OptLevel::O0);
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("load i8"));
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("icmp ne i8"));
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("store i8"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("load i1"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("store i1"));
}

TEST_CASE("SPIR-V kernel argument metadata skips the parameters the prototype drops", "[backend][spirv]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named unitCapture("unit_capture", Type::Unit0());
  const Named pointer("pointer_arg", Type::Ptr(Type::IntS32(), TypeSpace::Global()));
  const Function entry(FunctionDecl(Sym({"kernel"}), {}, std::optional<Arg>{}, {Arg(pointer, {})}, {}, {Arg(unitCapture, {})},
                                    Type::Unit0(), FunctionAffinity::Offload()),
                       {Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()}, FunctionVisibility::Exported(),
                       FunctionFpMode::Relaxed(), CallConvention::OffloadEntry().widen());
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const ScopedEnv verbose(polyregion::env::PolycVerboseNames, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV64_Kernel, ""}, OptLevel::O0);
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  INFO(ir);
  const auto names = ir.find("!kernel_arg_name");
  REQUIRE(names != std::string::npos);
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("!\"pointer_arg\""));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("!\"unit_capture\""));
}

TEST_CASE("SPIR-V kernels store bool array elements as bytes", "[backend][spirv]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named scratch("scratch", Type::Arr(Type::Bool1(), 8, TypeSpace::Local()).widen());
  const Named out("out", Type::Arr(Type::Bool1(), 1, TypeSpace::Global()).widen());
  const Named flag("flag", Type::Bool1());
  const Function entry =
      mkFn("kernel", {Arg(out, {})}, Type::Unit0(),
           {Var(scratch, std::optional<Expr::Any>{}, false).widen(),
            Stmt::Update(selectNamed(scratch), Term::IntS32Const(3), Term::Bool1Const(true)).widen(),
            Var(flag, Expr::Index(selectNamed(scratch).widen(), Term::IntS32Const(3), Type::Bool1()).widen(), false).widen(),
            Stmt::Update(selectNamed(out), Term::IntS32Const(0), selectNamed(flag).widen()).widen(),
            Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV64_Kernel, ""}, OptLevel::O0);
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("addrspace(3) global [8 x i8]"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("[8 x i1]"));
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("load i8, ptr addrspace(3)"));
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("icmp ne i8"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("load i1, ptr addrspace(3)"));
}

TEST_CASE("SPIR-V kernels read a global pointer field through a private pointer without a space cast", "[backend][spirv]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto iterSym = Sym({"Iter"});
  const auto iterTpe = Type::Struct(iterSym, {}).widen();
  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const StructDef iterDef(iterSym, {}, {Named("_Ptr", globalPtr)}, {}, false);
  const auto privateIterPtr = Type::Ptr(iterTpe, TypeSpace::Private()).widen();
  const Named base("base", globalPtr), offset("offset", Type::IntS64()), it("it", iterTpe), view("view", privateIterPtr),
      cursor("cursor", globalPtr);
  const auto field = [&] { return Term::Select(view, {PathStep::Field("_Ptr").widen()}, globalPtr); };
  const Function entry = mkFn(
      "kernel", {Arg(base, {}), Arg(offset, {})}, Type::Unit0(),
      {
          Var(it, std::optional<Expr::Any>{}, true).widen(),
          Var(view, Expr::RefTo(Term::Select(it, {}, iterTpe).widen(), {}, iterTpe, TypeSpace::Private(), Region::Opaque()).widen(), true)
              .widen(),
          Mut(field(), Expr::Alias(Term::Select(base, {}, globalPtr).widen()).widen()).widen(),
          Var(cursor,
              Expr::RefTo(field().widen(), Term::Select(offset, {}, Type::IntS64()).widen(), Type::IntS32(), TypeSpace::Global(),
                          Region::Opaque())
                  .widen(),
              false)
              .widen(),
          Mut(field(), Expr::Alias(Term::Select(cursor, {}, globalPtr).widen()).widen()).widen(),
          Update(Term::Select(cursor, {}, globalPtr), Term::IntS64Const(0).widen(), Term::IntS32Const(42).widen()).widen(),
          Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {iterDef}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV64_Kernel, ""}, OptLevel::O0);
  REQUIRE(compiled.binary);

  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(eventDataOf(compiled, "llvm_to_spirv_ir"), diagnostic, context);
  REQUIRE(module);
  size_t privateCasts = 0, integerCasts = 0;
  for (const auto &F : *module)
    for (const auto &I : llvm::instructions(F)) {
      if (auto *cast = llvm::dyn_cast<llvm::AddrSpaceCastInst>(&I); cast && cast->getSrcAddressSpace() == 0) ++privateCasts;
      if (llvm::isa<llvm::PtrToIntInst>(&I) || llvm::isa<llvm::IntToPtrInst>(&I)) ++integerCasts;
    }
  CHECK(privateCasts == 0);
  CHECK(integerCasts == 0);
}

TEST_CASE("Vulkan folds a byte offset into a buffer pointer into the resource index", "[backend][spirv][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named buf("buf", Type::Ptr(Type::IntS8(), TypeSpace::Global()));
  const Named offset("offset", Type::IntS64());
  const Named cursor("cursor", Type::Ptr(Type::IntS8(), TypeSpace::Global()));
  const auto refTo = [&](const Named &base, const Term::Any &index) {
    return Expr::RefTo(selectNamed(base).widen(), index, Type::IntS8(), TypeSpace::Global(), Region::Opaque()).widen();
  };
  const Function entry = mkFn("read_byte", {Arg(buf, {}), Arg(offset, {})}, Type::IntS8(),
                              {Var(cursor, refTo(buf, Term::IntS32Const(0).widen()), false).widen(),
                               Mut(selectNamed(cursor), refTo(buf, selectNamed(offset).widen())).widen(),
                               Mut(selectNamed(cursor), refTo(cursor, selectNamed(offset).widen())).widen(),
                               ret(Expr::Index(selectNamed(cursor).widen(), selectNamed(offset).widen(), Type::IntS8()).widen())},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  REQUIRE(compiled.binary);

  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(eventDataOf(compiled, "llvm_to_spirv_ir"), diagnostic, context);
  REQUIRE(module);
  const auto isResourcePointer = [](const llvm::Value *v) {
    if (auto *cast = llvm::dyn_cast<llvm::AddrSpaceCastInst>(v)) v = cast->getOperand(0);
    auto *call = llvm::dyn_cast<llvm::CallInst>(v);
    return call && call->getIntrinsicID() == llvm::Intrinsic::spv_resource_getpointer;
  };
  size_t resourcePointers = 0, byteOffsets = 0;
  for (const auto &F : *module)
    for (const auto &I : llvm::instructions(F)) {
      if (isResourcePointer(&I)) ++resourcePointers;
      if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I);
          gep && gep->getSourceElementType()->isIntegerTy(8) && isResourcePointer(gep->getPointerOperand()))
        ++byteOffsets;
    }
  CHECK(resourcePointers > 0);
  CHECK(byteOffsets == 0);
}

TEST_CASE("SPIR-V reads glcompute scalar arguments through the uniform block", "[backend][spirv][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named out("out", Type::Ptr(Type::IntS32(), TypeSpace::Global())), scale("scale", Type::IntS32());
  const Function entry = mkFn("scale_store", {Arg(out, {}), Arg(scale, {})}, Type::Unit0(),
                              {Mut(Term::Select(out, {PathStep::Deref().widen()}, Type::IntS32()),
                                   Expr::Alias(Term::Select(scale, {}, Type::IntS32()).widen()).widen())
                                   .widen(),
                               Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  REQUIRE(compiled.binary);

  const auto instructions = spirvInstructions(spirvWords(std::string(compiled.binary->begin(), compiled.binary->end())));
  std::vector<uint32_t> uniformObjects, scalarAccessTypes;
  for (const auto &x : instructions) {
    const auto op = x[0] & 0xFFFFu;
    if (op == spv::OpVariable && x[3] == spv::StorageClassUniform) uniformObjects.push_back(x[2]);
    else if (op == spv::OpCopyObject && (uniformObjects ^ contains(x[3]))) uniformObjects.push_back(x[2]);
    else if ((op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain) && (uniformObjects ^ contains(x[3])))
      scalarAccessTypes.push_back(x[1]);
  }
  const auto storageClassOf = [&](const uint32_t id) {
    for (const auto &x : instructions)
      if ((x[0] & 0xFFFFu) == spv::OpTypePointer && x[1] == id) return x[2];
    return 0u;
  };
  REQUIRE_FALSE(scalarAccessTypes.empty());
  for (const auto tpe : scalarAccessTypes)
    CHECK(storageClassOf(tpe) == spv::StorageClassUniform);
}

TEST_CASE("Vulkan guards every 64-bit division behind a 32-bit fast path", "[backend][spirv][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  for (const auto &[tpe, wide] : std::vector<std::pair<Type::Any, std::vector<unsigned>>>{
           {Type::IntU64().widen(), {llvm::Instruction::UDiv, llvm::Instruction::URem}},
           {Type::IntS64().widen(), {llvm::Instruction::SDiv, llvm::Instruction::SRem}},
       }) {
    const Named out("out", Type::Ptr(tpe, TypeSpace::Global())), a("a", tpe), b("b", tpe), q("q", tpe), r("r", tpe);
    const Function entry = mkFn("divide", {Arg(out, {}), Arg(a, {}), Arg(b, {})}, Type::Unit0(),
                                {Var(q, IntrOp(Div(selectNamed(a), selectNamed(b), tpe)).widen(), false).widen(),
                                 Var(r, IntrOp(Rem(selectNamed(a), selectNamed(b), tpe)).widen(), false).widen(),
                                 Update(selectNamed(out), Term::IntS32Const(0).widen(), selectNamed(q).widen()).widen(),
                                 Update(selectNamed(out), Term::IntS32Const(1).widen(), selectNamed(r).widen()).widen(), ret()},
                                FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
    const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                        {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
    INFO(repr(compiled));
    REQUIRE(compiled.binary);
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    const auto module = llvm::parseAssemblyString(eventDataOf(compiled, "llvm_to_spirv_ir"), diagnostic, context);
    REQUIRE(module);
    size_t narrow = 0, guarded = 0;
    for (const auto &F : *module)
      for (const auto &I : llvm::instructions(F)) {
        const auto *op = llvm::dyn_cast<llvm::BinaryOperator>(&I);
        if (!op) continue;
        const bool division = op->getOpcode() == llvm::Instruction::UDiv || op->getOpcode() == llvm::Instruction::URem;
        if (op->getType()->isIntegerTy(32) && division) ++narrow;
        if (!op->getType()->isIntegerTy(64) || !(wide ^ contains(static_cast<unsigned>(op->getOpcode())))) continue;
        const auto *predecessor = op->getParent()->getSinglePredecessor();
#if LLVM_VERSION_MAJOR >= 23
        const auto *branch = predecessor ? llvm::dyn_cast<llvm::CondBrInst>(predecessor->getTerminator()) : nullptr;
        REQUIRE(branch);
#else
        const auto *branch = predecessor ? llvm::dyn_cast<llvm::BranchInst>(predecessor->getTerminator()) : nullptr;
        REQUIRE(branch);
        REQUIRE(branch->isConditional());
#endif
        const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(branch->getCondition());
        REQUIRE(cmp);
        CHECK(cmp->getPredicate() == llvm::CmpInst::ICMP_EQ);
        CHECK(cmp->getOperand(0)->getType()->isIntegerTy(64));
        ++guarded;
      }
    CHECK(narrow >= 1);
    CHECK(guarded >= 1);
  }
}

TEST_CASE("Vulkan work-group barriers use acquire-release semantics on the matching storage", "[backend][spirv][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  constexpr uint32_t acquireRelease = spv::MemorySemanticsAcquireReleaseMask;
  for (const auto &[barrier, storage] : std::vector<std::pair<Expr::Any, uint32_t>>{
           {Expr::SpecOp(Spec::GpuBarrierLocal()).widen(), spv::MemorySemanticsWorkgroupMemoryMask},
           {Expr::SpecOp(Spec::GpuBarrierGlobal()).widen(), spv::MemorySemanticsUniformMemoryMask},
           {Expr::SpecOp(Spec::GpuBarrierAll()).widen(), spv::MemorySemanticsWorkgroupMemoryMask | spv::MemorySemanticsUniformMemoryMask},
       }) {
    INFO(storage);
    const Function entry =
        mkFn("sync", {}, Type::Unit0(), {let("sync") = barrier, ret()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                        {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
    INFO(repr(compiled));
    REQUIRE(compiled.binary);
    const auto instructions = spirvInstructions(spirvWords(std::string(compiled.binary->begin(), compiled.binary->end())));
    const auto constantOf = [&](const uint32_t id) {
      for (const auto &x : instructions)
        if ((x[0] & 0xFFFFu) == spv::OpConstant && x[2] == id) return x[3];
      FAIL("semantics operand is not an OpConstant");
      return 0u;
    };
    size_t barriers = 0;
    for (const auto &x : instructions)
      if ((x[0] & 0xFFFFu) == spv::OpControlBarrier) {
        ++barriers;
        const auto semantics = constantOf(x[3]);
        CHECK((semantics & spv::MemorySemanticsSequentiallyConsistentMask) == 0);
        CHECK((semantics & acquireRelease) == acquireRelease);
        CHECK((semantics & storage) == storage);
        CHECK((semantics & ~(acquireRelease | storage)) == 0);
      }
    CHECK(barriers == 1);
  }
}

TEST_CASE("Vulkan declares storage buffer access capabilities for 8 and 16-bit loads", "[backend][spirv][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto compileCopy = [&](const Type::Any &tpe) {
    const Named in("in", Type::Ptr(tpe, TypeSpace::Global())), out("out", Type::Ptr(tpe, TypeSpace::Global())), v("v", tpe), s("s", tpe);
    const Function entry = mkFn("copy", {Arg(in, {}), Arg(out, {}), Arg(s, {})}, Type::Unit0(),
                                {Var(v, Expr::Index(selectNamed(in).widen(), Term::IntS32Const(0).widen(), tpe).widen(), false).widen(),
                                 Update(selectNamed(out), Term::IntS32Const(0).widen(), selectNamed(v).widen()).widen(),
                                 Update(selectNamed(out), Term::IntS32Const(1).widen(), selectNamed(s).widen()).widen(), ret()},
                                FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    return polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), {Target::Object_LLVM_SPIRV_GLCompute, ""},
                                         OptLevel::O0);
  };
  const auto capabilitiesOf = [](const auto &compiled) {
    const auto instructions = spirvInstructions(spirvWords(std::string(compiled.binary->begin(), compiled.binary->end())));
    std::set<uint32_t> capabilities;
    for (const auto &x : instructions)
      if ((x[0] & 0xFFFFu) == spv::OpCapability) capabilities.insert(x[1]);
    return capabilities;
  };

  const auto narrow16 = compileCopy(Type::IntU16().widen());
  REQUIRE(narrow16.binary);
  CHECK(capabilitiesOf(narrow16).count(spv::CapabilityStorageBuffer16BitAccess) == 1);
  CHECK(narrow16.features ^ contains("storage16"));

  const auto narrow8 = compileCopy(Type::IntU8().widen());
  REQUIRE(narrow8.binary);
  CHECK(capabilitiesOf(narrow8).count(spv::CapabilityStorageBuffer8BitAccess) == 1);
  CHECK(narrow8.features ^ contains("storage8"));

  const auto wide = compileCopy(Type::IntU32().widen());
  REQUIRE(wide.binary);
  CHECK(capabilitiesOf(wide).count(spv::CapabilityStorageBuffer16BitAccess) == 0);
  CHECK(capabilitiesOf(wide).count(spv::CapabilityStorageBuffer8BitAccess) == 0);
  CHECK(!(wide.features ^ contains("storage16")));
  CHECK(!(wide.features ^ contains("storage8")));
}

TEST_CASE("CPU remote-operation ABI follows the target pointer width", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto contextType = Type::Ptr(Type::IntU8(), TypeSpace::Global()).widen();
  const Named context("context", contextType);
  const Named bytes("bytes", Type::IntU64());
  const Named extent("extent", Type::IntU32());
  const Named remote("remote", contextType);
  const Named copied("copied", Type::Unit0());
  const Named launched("launched", Type::Unit0());
  const Named freed("freed", Type::Unit0());
  const auto kernel = Term::Poison(Type::FnRef(Sym({"kernel"}))).widen();
  const Function entry = mkFn(
      "invoke", {Arg(context, {}), Arg(bytes, {}), Arg(extent, {})}, Type::Unit0(),
      {Var(remote, Expr::SpecOp(Spec::RemoteAlloc(selectNamed(context).widen(), selectNamed(bytes).widen())).widen(), false).widen(),
       Var(copied,
           Expr::SpecOp(Spec::RemoteMemcpy(selectNamed(context).widen(), selectNamed(remote).widen(), selectNamed(remote).widen(),
                                           selectNamed(bytes).widen(), Direction::RemoteToRemote()))
               .widen(),
           false)
           .widen(),
       Var(launched,
           Expr::SpecOp(Spec::RemoteLaunch(/*context*/ selectNamed(context).widen(),
                                           /*kernel*/ kernel,
                                           /*tpeArgs*/ {},
                                           /*gridX*/ selectNamed(extent).widen(),
                                           /*gridY*/ selectNamed(extent).widen(),
                                           /*gridZ*/ selectNamed(extent).widen(),
                                           /*blockX*/ selectNamed(extent).widen(),
                                           /*blockY*/ selectNamed(extent).widen(),
                                           /*blockZ*/ selectNamed(extent).widen(),
                                           /*shmem*/ selectNamed(extent).widen(),
                                           /*args*/ {}))
               .widen(),
           false)
           .widen(),
       Var(freed, Expr::SpecOp(Spec::RemoteFree(selectNamed(context).widen(), selectNamed(remote).widen())).widen(), false).widen(),
       Var(Named("synced", Type::Unit0()), Expr::SpecOp(Spec::RemoteSync(selectNamed(context).widen())).widen(), false).widen(), ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Function host(FunctionDecl(entry.decl.name, {}, {}, entry.decl.args, {}, {}, Type::Unit0(), FunctionAffinity::Host()), entry.body,
                      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::RegularCall().widen());
  const Program p(host, {}, {}, PassPhase::Initial(), {});
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));

  const auto checkAbi = [&](const auto &result, const std::string &sizeType) {
    REQUIRE(result.binary);
    const auto &ir = llvmIrOf(result);
    CHECK_THAT(ir, Catch::Matchers::ContainsSubstring(fmt::format("declare i1 @polyrt_remote_malloc(ptr, {}, ptr)", sizeType)));
    CHECK_THAT(ir, Catch::Matchers::ContainsSubstring(
                       fmt::format("declare i1 @polyrt_remote_memcpy(ptr, {}, {}, {}, i32)", sizeType, sizeType, sizeType)));
    CHECK_THAT(ir, Catch::Matchers::ContainsSubstring(fmt::format(
                       "declare i1 @polyrt_remote_launch_marshalled(ptr, ptr, ptr, {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}", sizeType)));
    CHECK_THAT(ir, Catch::Matchers::ContainsSubstring(fmt::format("declare i1 @polyrt_remote_free(ptr, {})", sizeType)));
    CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("declare i1 @polyrt_remote_sync(ptr)"));
    CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("call i8 @polyrt_remote_failed()"));
    if (sizeType == "i64") CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("zext i32"));
  };

  checkAbi(polyregion::compiler::compile(p, {Target::Object_LLVM_HOST, "native"}, OptLevel::O0), sizeof(void *) == 4 ? "i32" : "i64");

  llvm::Triple armTriple("armv7-unknown-linux-gnueabihf");
  std::string targetError;
  if (llvm::TargetRegistry::lookupTarget("", armTriple, targetError)) {
    polyregion::compiler::Options armOptions{Target::Object_LLVM_ARM, "cortex-a7"};
    armOptions.triple = armTriple.str();
    checkAbi(polyregion::compiler::compile(p, armOptions, OptLevel::O0), "i32");
  } else WARN("ARM target is unavailable in this LLVM distribution: " << targetError);
}

TEST_CASE("CPU Bool1 boundaries use canonical byte values", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named out("out", Type::Ptr(Type::Bool1(), TypeSpace::Global()));
  const Function entry =
      mkFn("write_bool", {Arg(out, {})}, Type::Bool1(),
           {Stmt::Update(selectNamed(out), Term::IntS32Const(0), Term::Bool1Const(true)).widen(), ret(Term::Bool1Const(true))},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled =
      polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), {Target::Object_LLVM_HOST, "native"}, OptLevel::O0);
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("store i8 1"));
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("ret i8 1"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("i8 -1"));
}

TEST_CASE("CPU entries export the host abi from program metadata", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto entry = [](const std::string &name) {
    return mkFn(name, {}, Type::Unit0(), {ret()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  };
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compile = [&](const std::vector<MetaEntry> &metadata) {
    const auto compiled = polyregion::compiler::compile(Program(entry("kernel"), {}, {}, PassPhase::Initial(), metadata),
                                                        {Target::Object_LLVM_HOST, "native"}, OptLevel::O0);
    REQUIRE(compiled.binary);
    return llvmIrOf(compiled);
  };

  const auto annotated = compile({MetaEntry(polyregion::conventions::HostAbiMeta + std::string("kernel"), "2")});
  CHECK_THAT(annotated, Catch::Matchers::ContainsSubstring("@kernel__polyc_host_abi = constant i64 2"));
  CHECK_THAT(annotated, Catch::Matchers::ContainsSubstring("@kernel__polyc_static_local_bytes"));

  const auto plain = compile({});
  CHECK_THAT(plain, !Catch::Matchers::ContainsSubstring("__polyc_host_abi"));
  CHECK_THAT(plain, Catch::Matchers::ContainsSubstring("@kernel__polyc_static_local_bytes"));

  const auto other = compile({MetaEntry(polyregion::conventions::HostAbiMeta + std::string("other"), "2")});
  CHECK_THAT(other, !Catch::Matchers::ContainsSubstring("__polyc_host_abi"));
}

TEST_CASE("the host pipeline tail lets GroupFission choose the launch abi", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto i32 = Type::IntS32().widen();
  const auto flagPtr = Type::Ptr(i32, TypeSpace::Global()).widen();
  const Named flags("flags", flagPtr), id("id", Type::IntU32()), value("value", i32), done("done", Type::Bool1()),
      unit("unit", Type::Unit0());
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compile = [&](const std::vector<Stmt::Any> &stmts) {
    auto body = stmts;
    body.emplace_back(ret());
    const auto entry =
        mkFn("kernel", {Arg(flags, {})}, Type::Unit0(), body, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
    opts.pipelineSpec = "FullOpt(level=0)" + polyregion::compiletime::hostGroupPipelineTail("lowerGroups=true", false);
    auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
    INFO(repr(compiled));
    REQUIRE(compiled.binary);
    return compiled;
  };
  const auto idVar = [&](const auto &spec) { return Var(id, Expr::SpecOp(spec).widen(), false).widen(); };

  const auto flat = compile({idVar(Spec::GpuGlobalIdx(Term::IntU32Const(0).widen()))});
  CHECK_THAT(llvmIrOf(flat), Catch::Matchers::ContainsSubstring("@kernel__polyc_host_abi = constant i64 1"));
  CHECK(flat.messages == "");

  const auto group = compile({idVar(Spec::GpuLocalIdx(Term::IntU32Const(0).widen()))});
  CHECK_THAT(llvmIrOf(group), Catch::Matchers::ContainsSubstring("@kernel__polyc_host_abi = constant i64 2"));
  CHECK_THAT(llvmIrOf(group), Catch::Matchers::ContainsSubstring("__polyregion_host_local_size"));
  CHECK_THAT(llvmIrOf(group), Catch::Matchers::ContainsSubstring("icmp ult i32"));

  const auto barrierBody = std::vector{idVar(Spec::GpuLocalIdx(Term::IntU32Const(0).widen())),
                                       Var(unit, Expr::SpecOp(Spec::GpuBarrierLocal()).widen(), false).widen()};
  const auto barrier = compile(barrierBody);
  CHECK_THAT(llvmIrOf(barrier), Catch::Matchers::ContainsSubstring("@kernel__polyc_host_abi = constant i64 2"));
  CHECK_THAT(llvmIrOf(barrier), !Catch::Matchers::ContainsSubstring(polyregion::conventions::HostGroupState));
  CHECK_THAT(llvmIrOf(barrier), !Catch::Matchers::ContainsSubstring("__polyregion_host_group_barrier"));
  CHECK(barrier.messages == "");

  const auto carried =
      compile({idVar(Spec::GpuLocalIdx(Term::IntU32Const(0).widen())),
               Var(value, Expr::Index(Term::Select(flags, {}, flagPtr), selectNamed(id).widen(), i32).widen(), false).widen(),
               Var(unit, Expr::SpecOp(Spec::GpuBarrierLocal()).widen(), false).widen(),
               Stmt::Update(Term::Select(flags, {}, flagPtr), selectNamed(id).widen(), selectNamed(value).widen()).widen()});
  CHECK_THAT(llvmIrOf(carried), Catch::Matchers::ContainsSubstring("@kernel__polyc_host_abi = constant i64 2"));
  CHECK_THAT(llvmIrOf(carried), Catch::Matchers::ContainsSubstring(polyregion::conventions::HostGroupState));
  {
    const ScopedEnv lane(polyregion::env::PolyregionHostAbi, std::string("lane"));
    const auto threads = compile(barrierBody);
    CHECK_THAT(llvmIrOf(threads), !Catch::Matchers::ContainsSubstring("__polyc_host_abi"));
    CHECK_THAT(llvmIrOf(threads), Catch::Matchers::ContainsSubstring("__polyregion_host_group_barrier"));
  }

  const auto spin =
      compile({Stmt::While(Term::Bool1Const(true).widen(),
                           {Var(value, Expr::SpecOp(Spec::GpuVolatileLoad(Term::Select(flags, {}, flagPtr), i32)).widen(), false).widen(),
                            Var(done, Expr::IntrOp(LogicNeq(selectNamed(value), Term::IntS32Const(0).widen())).widen(), false).widen(),
                            Stmt::Cond(selectNamed(done).widen(), {Stmt::Break().widen()}, {}).widen()})
                   .widen()});
  CHECK_THAT(llvmIrOf(spin), Catch::Matchers::ContainsSubstring("@kernel__polyc_host_abi = constant i64 0"));
  CHECK_THAT(spin.messages, Catch::Matchers::ContainsSubstring("kernel kernel: loop waits on a volatile or atomic value"));
}

static const std::vector<llvm::StringRef> hostIdGetters{"__polyregion_host_thread_global_idx", "__polyregion_host_thread_global_size",
                                                        "__polyregion_host_group_idx",         "__polyregion_host_group_size",
                                                        "__polyregion_host_local_idx",         "__polyregion_host_local_size"};

static bool callsHostIdGetter(const llvm::Instruction &I) {
  const auto *call = llvm::dyn_cast<llvm::CallBase>(&I);
  const auto *callee = call ? call->getCalledFunction() : nullptr;
  return callee && llvm::is_contained(hostIdGetters, callee->getName());
}

TEST_CASE("host id getters are readnone", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto dim = Term::IntU32Const(0).widen();
  const Named globalIdx("globalIdx", Type::IntU32()), globalSize("globalSize", Type::IntU32()), groupIdx("groupIdx", Type::IntU32()),
      groupSize("groupSize", Type::IntU32()), localIdx("localIdx", Type::IntU32()), localSize("localSize", Type::IntU32());
  const auto bind = [](const Named &name, const auto &spec) { return Var(name, Expr::SpecOp(spec).widen(), false).widen(); };
  const Function entry = mkFn("kernel", {}, Type::Unit0(),
                              {bind(globalIdx, Spec::GpuGlobalIdx(dim)), bind(globalSize, Spec::GpuGlobalSize(dim)),
                               bind(groupIdx, Spec::GpuGroupIdx(dim)), bind(groupSize, Spec::GpuGroupSize(dim)),
                               bind(localIdx, Spec::GpuLocalIdx(dim)), bind(localSize, Spec::GpuLocalSize(dim)), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)";
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);

  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(llvmIrOf(compiled), diagnostic, context);
  REQUIRE(module);
  for (const auto name : hostIdGetters) {
    INFO(name.str());
    const auto *F = module->getFunction(name);
    REQUIRE(F);
    CHECK(F->doesNotAccessMemory());
    CHECK(F->doesNotThrow());
    CHECK(F->willReturn());
    CHECK(F->hasFnAttribute(llvm::Attribute::NoSync));
  }
}

TEST_CASE("host id getters hoist out of the group lane loop", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto u32 = Type::IntU32().widen();
  const auto outTpe = Type::Ptr(Type::IntU32(), TypeSpace::Global()).widen();
  const Named output("output", outTpe), group("group", u32), lane("lane", u32);
  const auto dim = Term::IntU32Const(0).widen();
  const Function entry = mkFn("kernel", {Arg(output, {})}, Type::Unit0(),
                              {Var(group, Expr::SpecOp(Spec::GpuGroupIdx(dim)).widen(), false).widen(),
                               Var(lane, Expr::SpecOp(Spec::GpuLocalIdx(dim)).widen(), false).widen(),
                               Update(selectNamed(output), selectNamed(lane).widen(), selectNamed(group).widen()).widen(), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)" + polyregion::compiletime::hostGroupPipelineTail("lowerGroups=true", false);
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O3);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK(compiled.messages == "");

  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(eventDataOf(compiled, "llvm_to_obj_opt"), diagnostic, context);
  REQUIRE(module);
  std::size_t loops = 0, calls = 0, callsInLoops = 0;
  for (auto &F : *module) {
    if (F.isDeclaration()) continue;
    for (const auto &I : llvm::instructions(F))
      if (callsHostIdGetter(I)) ++calls;
    llvm::DominatorTree dom(F);
    llvm::LoopInfo info(dom);
    for (const auto *loop : info.getLoopsInPreorder()) {
      ++loops;
      for (const auto *BB : loop->blocks())
        for (const auto &I : *BB)
          if (callsHostIdGetter(I)) ++callsInLoops;
    }
  }
  CHECK(loops > 0);
  CHECK(calls > 0);
  CHECK(callsInLoops == 0);
}

TEST_CASE("CPU entries reject a malformed host abi", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Function entry = mkFn("kernel", {}, Type::Unit0(), {ret()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  for (const std::string value : {"3", "-1", "x"}) {
    const Program program(entry, {}, {}, PassPhase::Initial(),
                          {MetaEntry(polyregion::conventions::HostAbiMeta + std::string("kernel"), value)});
    CHECK_THROWS_WITH(polyregion::compiler::compile(program, {Target::Object_LLVM_HOST, "native"}, OptLevel::O0),
                      Catch::Matchers::ContainsSubstring("kernel"));
  }
}

TEST_CASE("the host group state hook is a fresh allocation that returns", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto ptrTpe = Type::Ptr(Type::IntS8(), TypeSpace::Global());
  const Named state("state", ptrTpe);
  const Function entry =
      mkFn("kernel", {}, Type::Unit0(),
           {Var(state, Expr::ForeignCall(polyregion::conventions::HostGroupState, {Term::IntS64Const(64)}, ptrTpe).widen(), false).widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled =
      polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), {Target::Object_LLVM_HOST, "native"}, OptLevel::O0);
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("declare noalias ptr @__polyregion_host_group_state(i64)"));
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("nounwind willreturn"));
}

TEST_CASE("C source bounds local names and retains source names on request", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Origin inputOrigin(SourcePosition("bounded.cpp", 4, 7), std::string("input"), Sym({"source"}));
  const Origin valueOrigin(SourcePosition("bounded.cpp", 5, 3), std::string("value"), Sym({"source"}));
  const Named input("an_internal_parameter_name_that_can_grow_without_bound", Type::IntS32(), inputOrigin);
  const Named value("an_internal_local_name_that_can_grow_without_bound", Type::IntS32(), valueOrigin);
  const Function entry = mkFn(
      "bounded_kernel_name", {Arg(input, {})}, Type::IntS32(),
      {Var(value, Expr::Alias(selectNamed(input).widen()).widen(), false).widen(), Return(Expr::Alias(selectNamed(value).widen()).widen())},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program p(entry, {}, {}, PassPhase::Initial(), {});
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  const auto emit = [&] {
    const auto result = polyregion::compiler::compile(p, opts, OptLevel::O0);
    REQUIRE(result.binary);
    return std::string(result.binary->begin(), result.binary->end());
  };

  const ScopedEnv noVerbose(polyregion::env::PolycVerboseNames, std::nullopt);
  const auto dense = emit();
  CHECK(dense == emit());
  CHECK_THAT(dense, Catch::Matchers::ContainsSubstring("bounded_kernel_name"));
  CHECK_THAT(dense, Catch::Matchers::ContainsSubstring("_v0"));
  CHECK_THAT(dense, Catch::Matchers::ContainsSubstring("_v1"));
  CHECK_THAT(dense, !Catch::Matchers::ContainsSubstring(input.symbol));
  CHECK_THAT(dense, !Catch::Matchers::ContainsSubstring(value.symbol));

  {
    const ScopedEnv verbose(polyregion::env::PolycVerboseNames, std::string("1"));
    const auto readable = emit();
    CHECK_THAT(readable, Catch::Matchers::ContainsSubstring("int input"));
    CHECK_THAT(readable, Catch::Matchers::ContainsSubstring("int value"));
    CHECK_THAT(readable, !Catch::Matchers::ContainsSubstring(input.symbol));
    CHECK_THAT(readable, !Catch::Matchers::ContainsSubstring(value.symbol));
  }
}

TEST_CASE("opencl source kernel takes module captures, term captures, then arguments", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Origin moduleOrigin(SourcePosition("captures.cpp", 2, 3), std::string("module_capture"), Sym({"source"}));
  const Origin termOrigin(SourcePosition("captures.cpp", 3, 3), std::string("term_capture"), Sym({"source"}));
  const Origin inputOrigin(SourcePosition("captures.cpp", 4, 3), std::string("input"), Sym({"source"}));
  const Named moduleCapture("a_module_capture_symbol", Type::IntS64(), moduleOrigin);
  const Named termCapture("a_term_capture_symbol", Type::IntS64(), termOrigin);
  const Named input("an_input_symbol", Type::IntS32(), inputOrigin);
  const Function entry(FunctionDecl(Sym({"kernel"}), {}, std::optional<Arg>{}, {Arg(input, {})}, {Arg(moduleCapture, {})},
                                    {Arg(termCapture, {})}, Type::Unit0(), FunctionAffinity::Offload()),
                       {}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry().widen());
  const Program p(entry, {}, {}, PassPhase::Initial(), {});
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "FullOpt(level=0)";

  const ScopedEnv verbose(polyregion::env::PolycVerboseNames, std::string("1"));
  const auto result = polyregion::compiler::compile(p, opts, OptLevel::O0);
  REQUIRE(result.binary);
  const std::string source(result.binary->begin(), result.binary->end());
  CHECK_THAT(source, Catch::Matchers::ContainsSubstring("module_capture"));
  CHECK_THAT(source, Catch::Matchers::ContainsSubstring("term_capture"));
  CHECK_THAT(source, Catch::Matchers::ContainsSubstring("input"));
  CHECK(source.find("module_capture") < source.find("term_capture"));
  CHECK(source.find("term_capture") < source.find("input"));
}

TEST_CASE("an asserting entry takes the error buffer, then the receiver, captures, and arguments", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto ptrTpe = Type::Ptr(Type::IntS32(), TypeSpace::Global());
  const Named receiver("the_receiver", ptrTpe);
  const Named moduleCapture("the_module_capture", ptrTpe);
  const Named termCapture("the_term_capture", ptrTpe);
  const Named input("the_input", ptrTpe);
  const Function entry(FunctionDecl(Sym({"kernel"}), {}, Arg(receiver, {}), {Arg(input, {})}, {Arg(moduleCapture, {})},
                                    {Arg(termCapture, {})}, Type::Unit0(), FunctionAffinity::Offload()),
                       {Var(Named("trap", Type::Unit0()),
                            Expr::SpecOp(Spec::Assert(Term::IntU32Const(1).widen(), Term::StringConst("trap").widen())).widen(), false)
                            .widen(),
                        Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                       FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry().widen());
  const Program p(entry, {}, {}, PassPhase::Initial(), {});
  const std::vector<std::string> expected{polyregion::conventions::ErrorArg, "the_receiver", "the_module_capture", "the_term_capture",
                                          "the_input"};

  const auto entryOrder = [&](const auto &result) { return result.entryArgs ^ map([](const auto &named) { return named.symbol; }); };

  SECTION("LLVM") {
    const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
    const ScopedEnv verbose(polyregion::env::PolycVerboseNames, std::string("1"));
    const auto result = polyregion::compiler::compile(p, {Target::Object_LLVM_NVPTX64, "sm_89"}, OptLevel::O0);
    INFO(repr(result));
    REQUIRE(result.binary);
    CHECK(entryOrder(result) == expected);
    const auto &ir = llvmIrOf(result);
    const auto signature = ir.substr(ir.find("define"), ir.find('{', ir.find("define")) - ir.find("define"));
    INFO(signature);
    const auto positions = expected ^ map([&](const auto &name) { return signature.find(name); });
    CHECK(std::is_sorted(positions.begin(), positions.end()));
    CHECK(positions.front() != std::string::npos);
  }

  SECTION("OpenCL source") {
    polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
    opts.pipelineSpec = "StructuredExit";
    const ScopedEnv verbose(polyregion::env::PolycVerboseNames, std::string("1"));
    const auto result = polyregion::compiler::compile(p, opts, OptLevel::O0);
    INFO(repr(result));
    REQUIRE(result.binary);
    CHECK(entryOrder(result) == expected);
  }
}

TEST_CASE("an invoke passes the receiver, then the captures, then the arguments", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto ptrTpe = Type::Ptr(Type::IntS32(), TypeSpace::Global());
  const auto named = [&](const std::string &symbol, const Type::Any &tpe) {
    return Named(symbol, tpe, Origin(SourcePosition("invoke.cpp", 1, 1), symbol, Sym({"source"})));
  };
  const Named self = named("the_receiver", ptrTpe), capture = named("the_capture", Type::IntS64()),
              input = named("the_input", Type::IntS32());
  const Function helper(FunctionDecl(Sym({"helper"}), {}, Arg(self, {}), {Arg(input, {})}, {}, {Arg(capture, {})}, Type::Unit0(),
                                     FunctionAffinity::Offload()),
                        {Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()}, FunctionVisibility::Internal(),
                        FunctionFpMode::Relaxed(), CallConvention::RegularCall().widen());
  const Named outer = named("outer_pointer", ptrTpe), outerCapture = named("outer_capture", Type::IntS64()),
              outerInput = named("outer_input", Type::IntS32());
  const Function entry = mkFn("kernel", {Arg(outer, {}), Arg(outerCapture, {}), Arg(outerInput, {})}, Type::Unit0(),
                              {Var(Named("called", Type::Unit0()),
                                   Expr::Invoke(Type::FnRef(helper.decl.name), {}, selectNamed(outer).widen(),
                                                {selectNamed(outerCapture).widen(), selectNamed(outerInput).widen()}, Type::Unit0())
                                       .widen(),
                                   false)
                                   .widen(),
                               ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program p(entry, {helper}, {}, PassPhase::Initial(), {});
  const ScopedEnv verbose(polyregion::env::PolycVerboseNames, std::string("1"));

  SECTION("LLVM") {
    const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
    polyregion::compiler::Options opts{Target::Object_LLVM_NVPTX64, "sm_89"};
    opts.pipelineSpec = "DeadFunctionElimination";
    const auto result = polyregion::compiler::compile(p, opts, OptLevel::O0);
    INFO(repr(result));
    REQUIRE(result.binary);
    const auto &ir = llvmIrOf(result);
    const auto define = ir.find("define internal void @polyregion_internal_helper");
    REQUIRE(define != std::string::npos);
    const auto signature = ir.substr(define, ir.find('{', define) - define);
    INFO(signature);
    CHECK(signature.find("the_receiver") < signature.find("the_capture"));
    CHECK(signature.find("the_capture") < signature.find("the_input"));
  }

  SECTION("OpenCL source") {
    polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
    opts.pipelineSpec = "DeadFunctionElimination";
    const auto result = polyregion::compiler::compile(p, opts, OptLevel::O0);
    INFO(repr(result));
    REQUIRE(result.binary);
    const std::string source(result.binary->begin(), result.binary->end());
    const auto call = source.find("  helper(");
    REQUIRE(call != std::string::npos);
    CHECK(source.find("outer_pointer", call) < source.find("outer_capture", call));
    CHECK(source.find("outer_capture", call) < source.find("outer_input", call));
  }
}

TEST_CASE("opencl source accepts configured subgroup emulation", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named value("value", Type::Float32());
  const Named result("result", Type::Float32());
  const Function entry =
      mkFn("kernel", {Arg(value, {})}, Type::Unit0(),
           {Var(result,
                Expr::SpecOp(Spec::GpuShuffleDown(selectNamed(value).widen(), Term::IntU32Const(1).widen(), Term::IntU32Const(7).widen(),
                                                  Term::IntU32Const(~uint32_t{0}).widen(), Type::Float32()))
                    .widen(),
                false)
                .widen(),
            Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program p(entry, {}, {}, PassPhase::Initial(), {});
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "SubgroupLower(width=8,maxGroupSize=256);StructuredExit";

  const auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("[256]"));
  CHECK(source ^ contains_slice("get_local_id(0u)"));
  CHECK(source ^ contains_slice("barrier(CLK_LOCAL_MEM_FENCE)"));
}

TEST_CASE("C source suffixes integer constants by their width", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named s64("s64", Type::IntS64());
  const Named u64("u64", Type::IntU64());
  const Named u32("u32", Type::IntU32());
  const Function entry = mkFn("constants", {}, Type::Unit0(),
                              {Var(s64, Expr::Alias(Term::IntS64Const(INT64_MIN).widen()).widen(), false).widen(),
                               Var(u64, Expr::Alias(Term::IntU64Const(1ull << 63).widen()).widen(), false).widen(),
                               Var(u32, Expr::Alias(Term::IntU32Const(UINT32_MAX).widen()).widen(), false).widen(),
                               Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program p(entry, {}, {}, PassPhase::Initial(), {});
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "FullOpt(level=0)";

  const auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  INFO(source);
  CHECK(source ^ contains_slice("(-9223372036854775807l - 1)"));
  CHECK(source ^ contains_slice("9223372036854775808ul"));
  CHECK(source ^ contains_slice("4294967295u"));
}

TEST_CASE("C source preserves same-width scalar field reinterpretation", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym sourceName({"ReinterpretSource"});
  const auto sourceType = Type::Struct(sourceName, {}).widen();
  const StructDef sourceDef(sourceName, {}, {Named("bits", Type::IntS32())}, {}, false);
  const Named source("source", sourceType), result("result", Type::Float32());
  const Function entry = mkFn(
      "reinterpret", {Arg(source, {})}, Type::Unit0(),
      {Var(result, Expr::Alias(Term::Select(source, {PathStep::Field("bits").widen()}, Type::Float32()).widen()).widen(), false).widen(),
       ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), false);
  const Program program(entry, {}, {sourceDef}, PassPhase::Initial(), {});

  for (const auto &[target, needle] : std::vector<std::pair<Target, std::string>>{
           {Target::Source_C_C11, "union { int32_t from; float to; }"},
           {Target::Source_C_OpenCL1_1, "as_float("},
           {Target::Source_C_Metal1_0, "metal::as_type<float>("},
       }) {
    polyregion::compiler::Options options{target, ""};
    options.pipelineSpec = "Mirror";
    const auto compiled = polyregion::compiler::compile(program, options, OptLevel::O0);
    INFO(repr(compiled));
    REQUIRE(compiled.binary);
    const std::string generated(reinterpret_cast<const char *>(compiled.binary->data()), compiled.binary->size());
    CHECK(generated ^ contains_slice(needle));
  }

  const Sym targetName({"ReinterpretTarget"});
  const auto targetType = Type::Struct(targetName, {}).widen();
  const StructDef targetDef(targetName, {}, {Named("value", Type::Float32())}, {}, false);
  const Named target("target", targetType);
  const Function writeEntry =
      mkFn("reinterpret_write", {Arg(target, {})}, Type::Unit0(),
           {Mut(Term::Select(target, {PathStep::Field("value").widen()}, Type::IntS32()), Expr::Alias(Term::IntS32Const(0).widen()).widen())
                .widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), false);
  polyregion::compiler::Options writeOptions{Target::Source_C_OpenCL1_1, ""};
  writeOptions.pipelineSpec = "Mirror";
  const auto writeCompiled =
      polyregion::compiler::compile(Program(writeEntry, {}, {targetDef}, PassPhase::Initial(), {}), writeOptions, OptLevel::O0);
  REQUIRE(writeCompiled.binary);
  const std::string writeSource(writeCompiled.binary->begin(), writeCompiled.binary->end());
  CHECK(writeSource ^ contains_slice(".value = as_float(0);"));
  CHECK_FALSE(writeSource ^ contains_slice("as_int("));

  const Sym boolSourceName({"BoolReinterpretSource"});
  const auto boolSourceType = Type::Struct(boolSourceName, {}).widen();
  const StructDef boolSourceDef(boolSourceName, {}, {Named("bits", Type::IntU8())}, {}, false);
  const Named boolSource("source", boolSourceType), boolResult("result", Type::Bool1());
  const Function boolEntry =
      mkFn("reinterpret_bool", {Arg(boolSource, {})}, Type::Unit0(),
           {Var(boolResult, Expr::Alias(Term::Select(boolSource, {PathStep::Field("bits").widen()}, Type::Bool1()).widen()).widen(), false)
                .widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), false);
  polyregion::compiler::Options boolOptions{Target::Source_C_OpenCL1_1, ""};
  boolOptions.pipelineSpec = "Mirror";
  const auto boolCompiled =
      polyregion::compiler::compile(Program(boolEntry, {}, {boolSourceDef}, PassPhase::Initial(), {}), boolOptions, OptLevel::O0);
  REQUIRE(boolCompiled.binary);
  const std::string boolSourceText(boolCompiled.binary->begin(), boolCompiled.binary->end());
  CHECK_FALSE(boolSourceText ^ contains_slice("as_bool("));
}

TEST_CASE("C source shares one bounded workgroup region per kernel", "[backend]") {
  polyregion::compiler::initialise();

  const auto dynamicBytes = Type::Arr(Type::IntS8(), 0, TypeSpace::Local()).widen();
  const auto dynamicInts = Type::Arr(Type::IntS32(), 0, TypeSpace::Local()).widen();
  const auto staticFloats = Type::Arr(Type::Float32(), 64, TypeSpace::Local()).widen();
  const auto kernel = [&](const std::string &name) {
    const auto scratch = Var(Named("static", staticFloats), Expr::Alias(Term::Poison(staticFloats).widen()).widen(), false).widen();
    return mkFn(name, {}, Type::Unit0(),
                {scratch, scratch, Var(Named("bytes", dynamicBytes), std::optional<Expr::Any>{}, false).widen(),
                 Var(Named("ints", dynamicInts), std::optional<Expr::Any>{}, false).widen(),
                 Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  };
  const Program p(kernel("first"), {kernel("second")}, {}, PassPhase::Initial(), {});

  for (const auto target : {Target::Source_C_OpenCL1_1, Target::Source_C_Metal1_0}) {
    polyregion::compiler::Options opts{target, ""};
    opts.pipelineSpec = "Mirror";
    opts.workgroupMemoryBytes = 1024;
    const auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
    INFO(repr(c));
    REQUIRE(c.binary != std::nullopt);
    const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
    const auto occurrences = [&](const std::string &needle) {
      return source | sliding(needle.size(), 1)
             | count([&](const auto &window) { return std::equal(window.begin(), window.end(), needle.begin()); });
    };
    CHECK(occurrences("[64]") == 2);
    CHECK(occurrences("[768]") == 2);
    CHECK(occurrences("_v2 = ((") == 2);
    CHECK_FALSE(source ^ contains_slice("[0]"));
  }
}

TEST_CASE("C source rejects workgroup storage beyond the configured capacity", "[backend]") {
  polyregion::compiler::initialise();

  const auto compile = [](uint32_t elements, uint32_t capacity = 128) {
    const auto local = Type::Arr(Type::IntU8(), elements, TypeSpace::Local()).widen();
    const Function entry = mkFn("kernel", {}, Type::Unit0(),
                                {Var(Named("storage", local), std::optional<Expr::Any>{}, false).widen(),
                                 Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                                FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
    opts.pipelineSpec = "Mirror";
    opts.workgroupMemoryBytes = capacity;
    return polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  };

  CHECK(compile(128).binary != std::nullopt);
  REQUIRE_THROWS_WITH(compile(129), Catch::Matchers::ContainsSubstring("workgroup storage exceeds configured capacity"));
  REQUIRE_THROWS_WITH(compile(0, 0), Catch::Matchers::ContainsSubstring("workgroup storage exceeds configured capacity"));
}

TEST_CASE("C source preserves hoisted workgroup array initialisation", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto fixed = Type::Arr(Type::IntS32(), 2, TypeSpace::Local()).widen();
  const auto dynamic = Type::Arr(Type::IntS32(), 0, TypeSpace::Local()).widen();
  const Named source("source", fixed), copy("copy", fixed), view("view", dynamic);
  const Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {Var(source, std::optional<Expr::Any>{}, false).widen(), Var(copy, Expr::Alias(selectNamed(source).widen()).widen(), false).widen(),
       Var(view, std::optional<Expr::Any>{}, false).widen(), Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  opts.workgroupMemoryBytes = 64;

  const auto c = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string sourceText(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(sourceText ^ contains_slice("local char _v3[48]"));
  CHECK(sourceText ^ contains_slice("local int* _v2 = ((local int*) _v3)"));
  CHECK(sourceText ^ contains_slice("_v1[_ac0] = _v0[_ac0]"));
}

TEST_CASE("OpenCL immutable array aliases keep selected storage", "[backend][opencl]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto values = Named("values", Type::Arr(Type::IntS64(), 4, TypeSpace::Global()));
  const StructDef capDef(Sym({"Cap"}), {}, {values}, {}, false);
  const Type::Struct capTpe(Sym({"Cap"}), {});
  const Named capture("#capture", Type::Ptr(capTpe, TypeSpace::Global()));
  const Named view("view", values.tpe);
  const Named readBack("readBack", Type::IntS64());
  const Function entry =
      mkFn("kernel", {Arg(capture, {})}, Type::Unit0(),
           {Var(view, Expr::Alias(Select({capture}, values).widen()).widen(), false).widen(),
            Var(readBack, Expr::Index(Select({}, view).widen(), Term::IntS32Const(0).widen(), Type::IntS64()).widen(), false).widen(),
            Update(Select({capture}, values), Term::IntS32Const(0).widen(), selectNamed(readBack).widen()).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const ScopedEnv verbose(polyregion::env::PolycVerboseNames, std::string("1"));
  const auto c = polyregion::compiler::compile(Program(entry, {}, {capDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  INFO(source);
  CHECK(source ^ contains_slice("global long* _v1 = (*_v0).values;"));
  CHECK_FALSE(source ^ contains_slice("long _v1[4]"));
}

TEST_CASE("C source accounts for workgroup struct storage", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto stateSym = Sym({"State"});
  const auto emptySym = Sym({"Empty"});
  const auto state = Type::Struct(stateSym, {}).widen();
  const auto empty = Type::Struct(emptySym, {}).widen();
  const StructDef stateDef(stateSym, {}, {Named("x", Type::IntS32()), Named("y", Type::IntS32())}, {}, false);
  const StructDef emptyDef(emptySym, {}, {}, {}, false);
  const auto fixedStates = Type::Arr(state, 2, TypeSpace::Local()).widen();
  const auto fixedEmpty = Type::Arr(empty, 1, TypeSpace::Local()).widen();
  const auto dynamic = Type::Arr(Type::IntS8(), 0, TypeSpace::Local()).widen();
  const auto statePtr = Type::Ptr(state, TypeSpace::Local()).widen();
  const Named states("states", fixedStates), empties("empties", fixedEmpty), storage("storage", dynamic), view("view", statePtr);
  const Function entry =
      mkFn("kernel", {}, Type::Unit0(),
           {Var(states, std::optional<Expr::Any>{}, false).widen(), Var(empties, std::optional<Expr::Any>{}, false).widen(),
            Var(storage, std::optional<Expr::Any>{}, false).widen(),
            Var(view, Expr::Cast(selectNamed(storage).widen(), statePtr).widen(), false).widen(),
            Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  opts.workgroupMemoryBytes = 64;

  const auto c = polyregion::compiler::compile(Program(entry, {}, {stateDef, emptyDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("2 * sizeof(State)"));
  CHECK(source ^ contains_slice("1 * sizeof(Empty)"));
  CHECK(source ^ contains_slice("sizeof(State) <= ("));
}

TEST_CASE("C source specialises pointer-bearing structs by address space", "[backend]") {
  polyregion::compiler::initialise();

  const auto boxSym = Sym({"Box"});
  const auto reservedSym = Sym({"Box_asp"});
  const auto box = Type::Struct(boxSym, {}).widen();
  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const auto localStorage = Type::Arr(Type::IntS32(), 0, TypeSpace::Local()).widen();
  const StructDef boxDef(boxSym, {}, {Named("ptr", globalPtr)}, {}, false);
  const StructDef reservedDef(reservedSym, {}, {Named("marker", Type::IntS32())}, {}, false);
  const auto privateBoxPtrTpe = Type::Ptr(box, TypeSpace::Private()).widen();
  const Named input("input", globalPtr), value("value", Type::IntS32()), globalBox("globalBox", box), privateBox("privateBox", box),
      privateBoxPtr("privateBoxPtr", privateBoxPtrTpe), privateBoxPtrCopy("privateBoxPtrCopy", privateBoxPtrTpe),
      scratch("scratch", localStorage), localBox("localBox", box);
  const auto member = [&](const Named &owner) { return Term::Select(owner, {PathStep::Field("ptr").widen()}, globalPtr); };
  const Function entry =
      mkFn("kernel", {Arg(input, {})}, Type::Unit0(),
           {
               Var(value, std::optional<Expr::Any>{}, true).widen(),
               Var(globalBox, Expr::Alias(Term::Poison(box).widen()).widen(), true).widen(),
               Mut(member(globalBox), Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen()).widen(),
               Var(privateBox, Expr::Alias(Term::Poison(box).widen()).widen(), true).widen(),
               Mut(member(privateBox),
                   Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(), Region::Opaque())
                       .widen())
                   .widen(),
               Var(privateBoxPtr,
                   Expr::RefTo(Term::Select(privateBox, {}, box).widen(), {}, box, TypeSpace::Private(), Region::Opaque()).widen(), false)
                   .widen(),
               Var(privateBoxPtrCopy, Expr::Alias(Term::Select(privateBoxPtr, {}, privateBoxPtrTpe).widen()).widen(), false).widen(),
               Var(scratch, std::optional<Expr::Any>{}, true).widen(),
               Var(localBox, Expr::Alias(Term::Poison(box).widen()).widen(), true).widen(),
               Mut(member(localBox), Expr::RefTo(Term::Select(scratch, {}, localStorage).widen(), Term::IntS32Const(0).widen(),
                                                 Type::IntS32(), TypeSpace::Local(), Region::Opaque())
                                         .widen())
                   .widen(),
               Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
           },
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  opts.workgroupMemoryBytes = 64;
  const auto c = polyregion::compiler::compile(Program(entry, {}, {boxDef, reservedDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("typedef struct Box_asp1 Box_asp1;"));
  CHECK(source ^ contains_slice("typedef struct Box Box;"));
  CHECK(source ^ contains_slice("global int* ptr;"));
  CHECK(source ^ contains_slice("private int* ptr;"));
  CHECK(source ^ contains_slice("local int* ptr;"));
  CHECK(source ^ contains_slice("Box_asp1 _v3;"));
  CHECK(source ^ contains_slice("private Box_asp1* _v4"));
  CHECK(source ^ contains_slice("private Box_asp1* _v5"));
  CHECK(source ^ contains_slice("Box_asl _v7;"));

  opts.target = Target::Source_C_Metal1_0;
  const auto metal = polyregion::compiler::compile(Program(entry, {}, {boxDef, reservedDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(metal));
  REQUIRE(metal.binary != std::nullopt);
  const std::string metalSource(reinterpret_cast<const char *>(metal.binary->data()), metal.binary->size());
  CHECK(metalSource ^ contains_slice("thread int32_t* ptr;"));
  CHECK(metalSource ^ contains_slice("threadgroup int32_t* ptr;"));
  CHECK(metalSource ^ contains_slice("device int32_t* ptr;"));

  opts.target = Target::Source_C_C11;
  const auto c11 = polyregion::compiler::compile(Program(entry, {}, {boxDef, reservedDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c11));
  REQUIRE(c11.binary != std::nullopt);
  const std::string c11Source(reinterpret_cast<const char *>(c11.binary->data()), c11.binary->size());
  CHECK_FALSE(c11Source ^ contains_slice("Box_asg"));
  CHECK_FALSE(c11Source ^ contains_slice("Box_asp1"));
}

TEST_CASE("C source propagates address-space specialisation through stored structs", "[backend]") {
  polyregion::compiler::initialise();

  const auto boxSym = Sym({"Box"}), wrapperSym = Sym({"Wrapper"});
  const auto box = Type::Struct(boxSym, {}).widen(), wrapper = Type::Struct(wrapperSym, {}).widen();
  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const StructDef boxDef(boxSym, {}, {Named("ptr", globalPtr)}, {}, false);
  const StructDef wrapperDef(wrapperSym, {}, {Named("#base_Box", box)}, {Type::Struct(boxSym, {})}, false);
  const Named input("input", globalPtr), value("value", Type::IntS32()), globalBox("globalBox", box), privateBox("privateBox", box),
      globalWrapper("globalWrapper", wrapper), privateWrapper("privateWrapper", wrapper), privateWrapperCopy("privateWrapperCopy", wrapper),
      privateWrapperAssigned("privateWrapperAssigned", wrapper);
  const auto ptrMember = [&](const Named &owner) { return Term::Select(owner, {PathStep::Field("ptr").widen()}, globalPtr); };
  const auto boxMember = [&](const Named &owner) { return Term::Select(owner, {PathStep::Field("#base_Box").widen()}, box); };
  const auto poison = [](const Type::Any &tpe) { return Expr::Alias(Term::Poison(tpe).widen()).widen(); };
  const Function entry = mkFn(
      "kernel", {Arg(input, {})}, Type::Unit0(),
      {
          Var(value, std::optional<Expr::Any>{}, true).widen(),
          Var(globalBox, poison(box), true).widen(),
          Mut(ptrMember(globalBox), Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen()).widen(),
          Var(privateBox, poison(box), true).widen(),
          Mut(ptrMember(privateBox),
              Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(), Region::Opaque())
                  .widen())
              .widen(),
          Var(globalWrapper, poison(wrapper), true).widen(),
          Mut(boxMember(globalWrapper), Expr::Alias(Term::Select(globalBox, {}, box).widen()).widen()).widen(),
          Var(privateWrapper, poison(wrapper), true).widen(),
          Mut(boxMember(privateWrapper), Expr::Alias(Term::Select(privateBox, {}, box).widen()).widen()).widen(),
          Var(privateWrapperCopy, Expr::Alias(Term::Select(privateWrapper, {}, wrapper).widen()).widen(), true).widen(),
          Var(privateWrapperAssigned, poison(wrapper), true).widen(),
          Mut(Term::Select(privateWrapperAssigned, {}, wrapper), Expr::Alias(Term::Select(privateWrapperCopy, {}, wrapper).widen()).widen())
              .widen(),
          Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {boxDef, wrapperDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("typedef struct Wrapper_asp Wrapper_asp;"));
  CHECK(source ^ contains_slice("Box_asp _base_Box;"));
  CHECK(source ^ contains_slice("Wrapper_asp _v5;"));
  CHECK(source ^ contains_slice("Wrapper_asp _v6;"));
  CHECK(source ^ contains_slice("Wrapper_asp _v7;"));

  opts.target = Target::Source_C_Metal1_0;
  const auto metal = polyregion::compiler::compile(Program(entry, {}, {boxDef, wrapperDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(metal));
  REQUIRE(metal.binary != std::nullopt);
  const std::string metalSource(reinterpret_cast<const char *>(metal.binary->data()), metal.binary->size());
  CHECK(metalSource ^ contains_slice("Wrapper_asp _v5;"));
  CHECK(metalSource ^ contains_slice("Wrapper_asp _v6 = _v5;"));
  CHECK(metalSource ^ contains_slice("Wrapper_asp _v7;"));
  CHECK(metalSource ^ contains_slice("_v7 = _v6;"));
}

TEST_CASE("C source specialises pointer fields written through nested structs", "[backend]") {
  polyregion::compiler::initialise();

  const auto boxSym = Sym({"Box"}), wrapperSym = Sym({"Wrapper"});
  const auto box = Type::Struct(boxSym, {}).widen(), wrapper = Type::Struct(wrapperSym, {}).widen();
  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const StructDef boxDef(boxSym, {}, {Named("ptr", globalPtr)}, {}, false);
  const StructDef wrapperDef(wrapperSym, {}, {Named("box", box)}, {}, false);
  const Named input("input", globalPtr), value("value", Type::IntS32()), globalBox("globalBox", box), nested("nested", wrapper);
  const auto ptrMember = [&](const Named &owner) { return Term::Select(owner, {PathStep::Field("ptr").widen()}, globalPtr); };
  const Term::Select nestedPtr(nested, {PathStep::Field("box").widen(), PathStep::Field("ptr").widen()}, globalPtr);
  const auto poison = [](const Type::Any &tpe) { return Expr::Alias(Term::Poison(tpe).widen()).widen(); };
  const Function entry = mkFn(
      "kernel", {Arg(input, {})}, Type::Unit0(),
      {Var(value, std::optional<Expr::Any>{}, true).widen(), Var(globalBox, poison(box), true).widen(),
       Mut(ptrMember(globalBox), Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen()).widen(),
       Var(nested, poison(wrapper), true).widen(),
       Mut(nestedPtr,
           Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(), Region::Opaque()).widen())
           .widen(),
       Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {boxDef, wrapperDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("typedef struct Box_asp Box_asp;"));
  CHECK(source ^ contains_slice("Box_asp box;"));
  CHECK(source ^ contains_slice("private int* ptr;"));
}

TEST_CASE("C source combines nested struct specialisations deterministically", "[backend]") {
  polyregion::compiler::initialise();

  const auto boxSym = Sym({"Box"}), wrapperSym = Sym({"Wrapper"});
  const auto box = Type::Struct(boxSym, {}).widen(), wrapper = Type::Struct(wrapperSym, {}).widen();
  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const StructDef boxDef(boxSym, {}, {Named("ptr", globalPtr)}, {}, false);
  const StructDef wrapperDef(wrapperSym, {}, {Named("left", box), Named("right", box)}, {}, false);
  const Named input("input", globalPtr), value("value", Type::IntS32()), globalBox("globalBox", box), privateBox("privateBox", box),
      mixed("mixed", wrapper), reversed("reversed", wrapper);
  const auto ptrMember = [&](const Named &owner) { return Term::Select(owner, {PathStep::Field("ptr").widen()}, globalPtr); };
  const auto boxMember = [&](const Named &owner, const std::string &name) {
    return Term::Select(owner, {PathStep::Field(name).widen()}, box);
  };
  const auto poison = [](const Type::Any &tpe) { return Expr::Alias(Term::Poison(tpe).widen()).widen(); };
  const auto copy = [&](const Named &destination, const std::string &member, const Named &source) {
    return Mut(boxMember(destination, member), Expr::Alias(Term::Select(source, {}, box).widen()).widen()).widen();
  };
  const Function entry = mkFn(
      "kernel", {Arg(input, {})}, Type::Unit0(),
      {Var(value, std::optional<Expr::Any>{}, true).widen(), Var(globalBox, poison(box), true).widen(),
       Mut(ptrMember(globalBox), Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen()).widen(),
       Var(privateBox, poison(box), true).widen(),
       Mut(ptrMember(privateBox),
           Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(), Region::Opaque()).widen())
           .widen(),
       Var(mixed, poison(wrapper), true).widen(), copy(mixed, "left", privateBox), copy(mixed, "right", globalBox),
       Var(reversed, poison(wrapper), true).widen(), copy(reversed, "left", globalBox), copy(reversed, "right", privateBox),
       Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {boxDef, wrapperDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  const auto gp = source ^ index_of_slice("typedef struct Wrapper_asgp Wrapper_asgp;");
  const auto pg = source ^ index_of_slice("typedef struct Wrapper_aspg Wrapper_aspg;");
  CHECK(gp >= 0);
  CHECK(pg >= 0);
  CHECK(gp < pg);
  CHECK(source ^ contains_slice("Box_asp left;"));
  CHECK(source ^ contains_slice("Box_asp right;"));
}

TEST_CASE("C source demotes an immediately-read cross-space pointer merge", "[backend]") {
  polyregion::compiler::initialise();

  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named input("input", globalPtr), value("value", Type::IntS32()), merged("merged", globalPtr), result("result", Type::IntS32());
  const auto assign = [&](const Expr::Any &expr) { return Mut(Term::Select(merged, {}, globalPtr), expr).widen(); };
  const Function entry =
      mkFn("kernel", {Arg(input, {})}, Type::Unit0(),
           {
               Var(value, std::optional<Expr::Any>{}, true).widen(),
               Var(merged, std::optional<Expr::Any>{}, true).widen(),
               Stmt::Cond(Term::Bool1Const(true).widen(), {assign(Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen())},
                          {assign(Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(),
                                              Region::Opaque())
                                      .widen())})
                   .widen(),
               Var(result, Expr::Alias(Term::Select(merged, {PathStep::Deref().widen()}, Type::IntS32()).widen()).widen(), false).widen(),
               Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
           },
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  for (const auto target : {Target::Source_C_C11, Target::Source_C_OpenCL1_1, Target::Source_C_Metal1_0}) {
    polyregion::compiler::Options opts{target, ""};
    opts.pipelineSpec = "Mirror";
    const auto c = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
    INFO(repr(c));
    REQUIRE(c.binary);
    const std::string source(c.binary->begin(), c.binary->end());
    CHECK(source ^ contains_slice("_v2 = _v0[0l];"));
    CHECK(source ^ contains_slice("_v2 = _v1;"));
  }

  const Named second("second", Type::IntS32());
  auto repeatedBody = entry.body;
  repeatedBody.insert(
      repeatedBody.end() - 1,
      Var(second, Expr::Alias(Term::Select(merged, {PathStep::Deref().widen()}, Type::IntS32()).widen()).widen(), false).widen());
  const Function repeatedRead = entry.withBody(std::move(repeatedBody));
  for (const auto target : {Target::Source_C_OpenCL1_1, Target::Source_C_Metal1_0}) {
    polyregion::compiler::Options opts{target, ""};
    opts.pipelineSpec = "Mirror";
    REQUIRE_THROWS_WITH(polyregion::compiler::compile(Program(repeatedRead, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0),
                        Catch::Matchers::ContainsSubstring("cross-address-space pointer merge escapes read-only use"));
  }
}

TEST_CASE("C source respaces a pointer phi from its private assignment", "[backend]") {
  polyregion::compiler::initialise();

  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named value("value", Type::IntS32()), merged("merged", globalPtr), result("result", Type::IntS32());
  const auto privateRef =
      Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(), Region::Opaque()).widen();
  const Function entry =
      mkFn("kernel", {}, Type::Unit0(),
           {Var(value, std::optional<Expr::Any>{}, true).widen(),
            Var(merged, Expr::Alias(Term::NullPtrConst(Type::IntS32(), TypeSpace::Global(), Region::Opaque())).widen(), true).widen(),
            Stmt::Cond(Term::Bool1Const(true).widen(), {Mut(Term::Select(merged, {}, globalPtr), privateRef).widen()}, {}).widen(),
            Var(result, Expr::Alias(Term::Select(merged, {PathStep::Deref().widen()}, Type::IntS32()).widen()).widen(), false).widen(),
            Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary);
  const std::string source(c.binary->begin(), c.binary->end());
  CHECK(source ^ contains_slice("private int* _v1 = 0;"));
}

TEST_CASE("C source rejects cross-space pointer merges that escape", "[backend]") {
  polyregion::compiler::initialise();

  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named input("input", globalPtr), value("value", Type::IntS32()), merged("merged", globalPtr);
  const auto assign = [&](const Expr::Any &expr) { return Mut(Term::Select(merged, {}, globalPtr), expr).widen(); };
  const Function entry = mkFn(
      "kernel", {Arg(input, {})}, Type::Unit0(),
      {
          Var(value, std::optional<Expr::Any>{}, true).widen(),
          Var(merged, std::optional<Expr::Any>{}, true).widen(),
          Stmt::Cond(Term::Bool1Const(true).widen(), {assign(Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen())},
                     {assign(Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(),
                                         Region::Opaque())
                                 .widen())})
              .widen(),
          Mut(Term::Select(merged, {PathStep::Deref().widen()}, Type::IntS32()), Expr::Alias(Term::IntS32Const(1).widen()).widen()).widen(),
          Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  REQUIRE_THROWS_WITH(polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0),
                      Catch::Matchers::ContainsSubstring("cross-address-space pointer merge escapes read-only use"));
}

TEST_CASE("C source rejects indexed cross-space pointer merges", "[backend]") {
  polyregion::compiler::initialise();

  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named input("input", globalPtr), value("value", Type::IntS32()), merged("merged", globalPtr), result("result", Type::IntS32());
  const auto assign = [&](const Expr::Any &expr) { return Mut(Term::Select(merged, {}, globalPtr), expr).widen(); };
  const Function entry = mkFn(
      "kernel", {Arg(input, {})}, Type::Unit0(),
      {Var(value, std::optional<Expr::Any>{}, true).widen(), Var(merged, std::optional<Expr::Any>{}, true).widen(),
       Stmt::Cond(
           Term::Bool1Const(true).widen(), {assign(Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen())},
           {assign(Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(), Region::Opaque())
                       .widen())})
           .widen(),
       Var(result, Expr::Index(Term::Select(merged, {}, globalPtr), Term::IntS32Const(1).widen(), Type::IntS32()).widen(), false).widen(),
       Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  REQUIRE_THROWS_WITH(polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0),
                      Catch::Matchers::ContainsSubstring("cross-address-space pointer merge escapes read-only use"));
}

TEST_CASE("C source rejects cross-space pointer demotion across mutation", "[backend]") {
  polyregion::compiler::initialise();

  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named input("input", globalPtr), value("value", Type::IntS32()), merged("merged", globalPtr), result("result", Type::IntS32());
  const auto assign = [&](const Expr::Any &expr) { return Mut(Term::Select(merged, {}, globalPtr), expr).widen(); };
  const Function entry = mkFn(
      "kernel", {Arg(input, {})}, Type::Unit0(),
      {Var(value, std::optional<Expr::Any>{}, true).widen(), Var(merged, std::optional<Expr::Any>{}, true).widen(),
       Stmt::Cond(
           Term::Bool1Const(true).widen(), {assign(Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen())},
           {assign(Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(), Region::Opaque())
                       .widen())})
           .widen(),
       Mut(Term::Select(value, {}, Type::IntS32()), Expr::Alias(Term::IntS32Const(7).widen()).widen()).widen(),
       Var(result, Expr::Alias(Term::Select(merged, {PathStep::Deref().widen()}, Type::IntS32()).widen()).widen(), false).widen(),
       Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  REQUIRE_THROWS_WITH(polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0),
                      Catch::Matchers::ContainsSubstring("cross-address-space pointer merge escapes read-only use"));
}

TEST_CASE("C source traces reads from address-space-specialised fields", "[backend]") {
  polyregion::compiler::initialise();

  const auto boxSym = Sym({"Box"});
  const auto box = Type::Struct(boxSym, {}).widen();
  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const StructDef boxDef(boxSym, {}, {Named("ptr", globalPtr)}, {}, false);
  const Named input("input", globalPtr), value("value", Type::IntS32()), globalBox("globalBox", box), privateBox("privateBox", box),
      loaded("loaded", globalPtr);
  const auto member = [&](const Named &owner) { return Term::Select(owner, {PathStep::Field("ptr").widen()}, globalPtr); };
  const Function entry = mkFn(
      "kernel", {Arg(input, {})}, Type::Unit0(),
      {Var(value, std::optional<Expr::Any>{}, true).widen(), Var(globalBox, Expr::Alias(Term::Poison(box).widen()).widen(), true).widen(),
       Mut(member(globalBox), Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen()).widen(),
       Var(privateBox, Expr::Alias(Term::Poison(box).widen()).widen(), true).widen(),
       Mut(member(privateBox),
           Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(), Region::Opaque()).widen())
           .widen(),
       Var(loaded, Expr::Alias(member(privateBox).widen()).widen(), false).widen(),
       Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {boxDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("private int* _v4 = _v3.ptr;"));
}

TEST_CASE("C source distinguishes struct specialisations by complete field signature", "[backend]") {
  polyregion::compiler::initialise();

  const auto pairSym = Sym({"Pair"});
  const auto pair = Type::Struct(pairSym, {}).widen();
  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const StructDef pairDef(pairSym, {}, {Named("a", globalPtr), Named("b", globalPtr)}, {}, false);
  const Named input("input", globalPtr), x("x", Type::IntS32()), y("y", Type::IntS32()), base("base", pair), left("left", pair),
      right("right", pair);
  const auto member = [&](const Named &owner, const std::string &name) {
    return Term::Select(owner, {PathStep::Field(name).widen()}, globalPtr);
  };
  const auto privateRef = [&](const Named &value) {
    return Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(), Region::Opaque()).widen();
  };
  const auto poison = Expr::Alias(Term::Poison(pair).widen()).widen();
  const Function entry = mkFn(
      "kernel", {Arg(input, {})}, Type::Unit0(),
      {Var(x, std::optional<Expr::Any>{}, true).widen(), Var(y, std::optional<Expr::Any>{}, true).widen(), Var(base, poison, true).widen(),
       Mut(member(base, "a"), Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen()).widen(),
       Mut(member(base, "b"), Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen()).widen(), Var(left, poison, true).widen(),
       Mut(member(left, "a"), privateRef(x)).widen(), Var(right, poison, true).widen(), Mut(member(right, "b"), privateRef(y)).widen(),
       Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {pairDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("typedef struct Pair_aspg Pair_aspg;"));
  CHECK(source ^ contains_slice("typedef struct Pair_asgp Pair_asgp;"));
  CHECK(source ^ contains_slice("Pair_aspg _v4;"));
  CHECK(source ^ contains_slice("Pair_asgp _v5;"));
}

TEST_CASE("C source traces pointer fields through fixed array indices", "[backend]") {
  polyregion::compiler::initialise();

  const auto boxSym = Sym({"Box"});
  const auto box = Type::Struct(boxSym, {}).widen();
  const auto boxesTpe = Type::Arr(box, 1, TypeSpace::Private()).widen();
  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const StructDef boxDef(boxSym, {}, {Named("ptr", globalPtr)}, {}, false);
  const Named value("value", Type::IntS32()), boxes("boxes", boxesTpe);
  const Term::Select member(boxes, {PathStep::Index(0).widen(), PathStep::Field("ptr").widen()}, globalPtr);
  const Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {Var(value, std::optional<Expr::Any>{}, true).widen(), Var(boxes, std::optional<Expr::Any>{}, true).widen(),
       Mut(member,
           Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(), Region::Opaque()).widen())
           .widen(),
       Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {boxDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("private int* ptr;"));
}

TEST_CASE("C source specialises pointer fields through fixed array indices", "[backend]") {
  polyregion::compiler::initialise();

  const auto boxSym = Sym({"Box"});
  const auto box = Type::Struct(boxSym, {}).widen();
  const auto boxesTpe = Type::Arr(box, 1, TypeSpace::Private()).widen();
  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const StructDef boxDef(boxSym, {}, {Named("ptr", globalPtr)}, {}, false);
  const Named input("input", globalPtr), value("value", Type::IntS32()), globalBox("globalBox", box), boxes("boxes", boxesTpe);
  const Term::Select direct(globalBox, {PathStep::Field("ptr").widen()}, globalPtr);
  const Term::Select indexed(boxes, {PathStep::Index(0).widen(), PathStep::Field("ptr").widen()}, globalPtr);
  const Function entry = mkFn(
      "kernel", {Arg(input, {})}, Type::Unit0(),
      {Var(value, std::optional<Expr::Any>{}, true).widen(), Var(globalBox, Expr::Alias(Term::Poison(box).widen()).widen(), true).widen(),
       Mut(direct, Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen()).widen(),
       Var(boxes, std::optional<Expr::Any>{}, true).widen(),
       Mut(indexed,
           Expr::RefTo(Term::Select(value, {}, Type::IntS32()).widen(), {}, Type::IntS32(), TypeSpace::Private(), Region::Opaque()).widen())
           .widen(),
       Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {boxDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary);
  const std::string source(c.binary->begin(), c.binary->end());
  CHECK(source ^ contains_slice("private int* ptr;"));
}

TEST_CASE("C source keeps constant and global struct pointer fields distinct", "[backend]") {
  polyregion::compiler::initialise();

  const auto boxSym = Sym({"Box"});
  const auto box = Type::Struct(boxSym, {}).widen();
  const auto globalPtr = Type::Ptr(Type::IntS8(), TypeSpace::Global()).widen();
  const StructDef boxDef(boxSym, {}, {Named("ptr", globalPtr)}, {}, false);
  const Named input("input", globalPtr), globalBox("globalBox", box), constantBox("constantBox", box);
  const auto member = [&](const Named &owner) { return Term::Select(owner, {PathStep::Field("ptr").widen()}, globalPtr); };
  const auto poison = Expr::Alias(Term::Poison(box).widen()).widen();
  const Function entry =
      mkFn("kernel", {Arg(input, {})}, Type::Unit0(),
           {Var(globalBox, poison, true).widen(),
            Mut(member(globalBox), Expr::Alias(Term::Select(input, {}, globalPtr).widen()).widen()).widen(),
            Var(constantBox, poison, true).widen(), Mut(member(constantBox), Expr::Alias(Term::StringConst("x").widen()).widen()).widen(),
            Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {boxDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("typedef struct Box_asc Box_asc;"));
  CHECK(source ^ contains_slice("constant char* ptr;"));
}

TEST_CASE("C source isolates struct specialisations between overloaded functions", "[backend]") {
  polyregion::compiler::initialise();

  const auto boxSym = Sym({"Box"});
  const auto box = Type::Struct(boxSym, {}).widen();
  const auto globalPtr = Type::Ptr(Type::IntS8(), TypeSpace::Global()).widen();
  const StructDef boxDef(boxSym, {}, {Named("ptr", globalPtr)}, {}, false);
  const auto worker = Sym({"worker"});
  const auto makeWorker = [&](const Type::Any &argTpe, const Expr::Any &value) {
    const Named arg("arg", argTpe), storage("storage", Type::IntS8()), slot("slot", box);
    const Term::Select member(slot, {PathStep::Field("ptr").widen()}, globalPtr);
    return mkFn(fqcn(worker), {Arg(arg, {})}, globalPtr,
                {Var(storage, std::optional<Expr::Any>{}, true).widen(),
                 Var(slot, Expr::Alias(Term::Poison(box).widen()).widen(), true).widen(), Mut(member, value).widen(),
                 Return(value).widen()});
  };
  const auto constantWorker = makeWorker(Type::IntS32(), Expr::Alias(Term::StringConst("x").widen()).widen());
  const Named privateStorage("storage", Type::IntS8());
  const auto privateWorker = makeWorker(Type::IntS64(), Expr::RefTo(Term::Select(privateStorage, {}, Type::IntS8()).widen(), {},
                                                                    Type::IntS8(), TypeSpace::Private(), Region::Opaque())
                                                            .widen());
  const Function entry = mkFn("kernel", {}, Type::Unit0(), {Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {constantWorker, privateWorker}, {boxDef}, PassPhase::Initial(), {}), opts,
                                               OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("Box_asc _v2;"));
  CHECK(source ^ contains_slice("Box_asp _v2;"));
}

TEST_CASE("MSL lowers 32-bit atomic read-modify-write operations", "[backend][metal][atomic]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto compile = [&](const AtomicOp::Any &op, const MemOrder::Any &order, const Type::Any &tpe, const TypeSpace::Any &space) {
    const auto ptrTpe = Type::Ptr(tpe, space).widen();
    const Named ptr("ptr", ptrTpe), result("result", tpe);
    const auto value = tpe.template is<Type::IntU32>() ? Term::IntU32Const(1).widen() : Term::IntS32Const(1).widen();
    const Function entry = mkFn(
        "kernel", {Arg(ptr, {})}, Type::Unit0(),
        {Var(result, Expr::SpecOp(Spec::GpuAtomicRMW(op, selectNamed(ptr), value, MemScope::Device(), order, tpe)).widen(), false).widen(),
         Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
    opts.pipelineSpec = "Mirror";
    return polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  };

  const std::vector<std::pair<AtomicOp::Any, std::string>> operations{
      {AtomicOp::Xchg(), "atomic_exchange_explicit"}, {AtomicOp::Add(), "atomic_fetch_add_explicit"},
      {AtomicOp::Sub(), "atomic_fetch_sub_explicit"}, {AtomicOp::And(), "atomic_fetch_and_explicit"},
      {AtomicOp::Or(), "atomic_fetch_or_explicit"},   {AtomicOp::Xor(), "atomic_fetch_xor_explicit"},
      {AtomicOp::Min(), "atomic_fetch_min_explicit"}, {AtomicOp::Max(), "atomic_fetch_max_explicit"},
  };
  for (const auto &[op, name] : operations) {
    const auto c = compile(op, MemOrder::Relaxed(), Type::IntS32(), TypeSpace::Global());
    INFO(repr(c));
    REQUIRE(c.binary);
    const std::string source(c.binary->begin(), c.binary->end());
    CHECK(source ^ contains_slice("metal::" + name + "((device metal::atomic_int*)"));
  }

  const auto local = compile(AtomicOp::Add(), MemOrder::Relaxed(), Type::IntU32(), TypeSpace::Local());
  INFO(repr(local));
  REQUIRE(local.binary);
  const std::string source(local.binary->begin(), local.binary->end());
  CHECK(source ^ contains_slice("metal::atomic_fetch_add_explicit((threadgroup metal::atomic_uint*)"));
  CHECK(source ^ contains_slice("metal::memory_order_relaxed"));
  for (const auto &order : std::vector<MemOrder::Any>{MemOrder::Acquire(), MemOrder::Release(), MemOrder::AcqRel(), MemOrder::SeqCst()})
    REQUIRE_THROWS_WITH(compile(AtomicOp::Add(), order, Type::IntU32(), TypeSpace::Local()),
                        Catch::Matchers::ContainsSubstring("MSL atomic RMW supports only relaxed ordering"));
}

TEST_CASE("C source dialects lower 32-bit atomic compare-exchange", "[backend][atomic]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto compile = [&](const Target target, const TypeSpace::Any &space) {
    const auto ptrTpe = Type::Ptr(Type::IntS32(), space).widen();
    const Named ptr("ptr", ptrTpe), result("result", Type::IntS32());
    const Function entry =
        mkFn("kernel", {Arg(ptr, {})}, Type::Unit0(),
             {Var(result,
                  Expr::SpecOp(Spec::GpuAtomicCAS(selectNamed(ptr), Term::IntS32Const(1).widen(), Term::IntS32Const(2).widen(),
                                                  MemScope::Device(), MemOrder::Relaxed(), Type::IntS32()))
                      .widen(),
                  false)
                  .widen(),
              Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
             FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    polyregion::compiler::Options opts{target, ""};
    opts.pipelineSpec = "Mirror";
    const auto c = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
    INFO(repr(c));
    REQUIRE(c.binary);
    return std::string(c.binary->begin(), c.binary->end());
  };

  CHECK(compile(Target::Source_C_OpenCL1_1, TypeSpace::Global()) ^ contains_slice("atomic_cmpxchg((volatile global int*)"));
  CHECK(compile(Target::Source_C_OpenCL1_1, TypeSpace::Local()) ^ contains_slice("atomic_cmpxchg((volatile local int*)"));
  const auto metal = compile(Target::Source_C_Metal1_0, TypeSpace::Global());
  CHECK(metal ^ contains_slice("metal::atomic_compare_exchange_weak_explicit"));
  CHECK(metal ^ contains_slice("(device metal::atomic_int*)"));
  CHECK(compile(Target::Source_C_C11, TypeSpace::Global()) ^ contains_slice("atomic_compare_exchange_strong_explicit"));
}

TEST_CASE("OpenCL C lowers 64-bit atomics through the int64 atomic extensions", "[backend][atomic]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto ptrTpe = Type::Ptr(Type::IntU64(), TypeSpace::Global()).widen();
  const Named ptr("ptr", ptrTpe), added("added", Type::IntU64()), least("least", Type::IntU64()), swapped("swapped", Type::IntU64());
  const auto one = Term::IntU64Const(1).widen();
  const Function entry = mkFn(
      "kernel", {Arg(ptr, {})}, Type::Unit0(),
      {Var(added,
           Expr::SpecOp(Spec::GpuAtomicRMW(AtomicOp::Add(), selectNamed(ptr), one, MemScope::Device(), MemOrder::Relaxed(), Type::IntU64()))
               .widen(),
           false)
           .widen(),
       Var(least,
           Expr::SpecOp(Spec::GpuAtomicRMW(AtomicOp::Min(), selectNamed(ptr), one, MemScope::Device(), MemOrder::Relaxed(), Type::IntU64()))
               .widen(),
           false)
           .widen(),
       Var(swapped,
           Expr::SpecOp(Spec::GpuAtomicCAS(selectNamed(ptr), one, Term::IntU64Const(2).widen(), MemScope::Device(), MemOrder::Relaxed(),
                                           Type::IntU64()))
               .widen(),
           false)
           .widen(),
       Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary);
  const std::string source(c.binary->begin(), c.binary->end());
  CHECK(source ^ contains_slice("#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable"));
  CHECK(source ^ contains_slice("#pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable"));
  CHECK(source ^ contains_slice("atom_add((volatile global ulong*)"));
  CHECK(source ^ contains_slice("atom_min((volatile global ulong*)"));
  CHECK(source ^ contains_slice("atom_cmpxchg((volatile global ulong*)"));
  CHECK(c.features ^ contains(std::string("int64")));
}

TEST_CASE("MSL qualifies min and max intrinsics", "[backend][metal][intrinsic]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named x("x", Type::IntS32()), y("y", Type::IntS32()), minimum("minimum", Type::IntS32()), maximum("maximum", Type::IntS32());
  const Function entry = mkFn("kernel", {Arg(x, {}), Arg(y, {})}, Type::Unit0(),
                              {Var(minimum, Expr::IntrOp(Intr::Min(selectNamed(x), selectNamed(y), Type::IntS32())).widen(), false).widen(),
                               Var(maximum, Expr::IntrOp(Intr::Max(selectNamed(x), selectNamed(y), Type::IntS32())).widen(), false).widen(),
                               Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary);
  const std::string source(c.binary->begin(), c.binary->end());
  CHECK(source ^ contains_slice("metal::min("));
  CHECK(source ^ contains_slice("metal::max("));
}

TEST_CASE("MSL lowers a mutable flag loop through a constant condition", "[backend][metal]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named limit("limit", Type::IntS32(), Origin(SourcePosition("loop.cpp", 1, 1), std::string("limit"), Sym({"limit"})));
  const Named skip("skip", Type::Bool1(), Origin(SourcePosition("loop.cpp", 1, 6), std::string("skip"), Sym({"skip"})));
  const Named flag("flag", Type::Bool1(), Origin(SourcePosition("loop.cpp", 2, 3), std::string("flag"), Sym({"flag"})));
  const Function entry = mkFn(
      "kernel", {Arg(limit, {}), Arg(skip, {})}, Type::Unit0(),
      {
          Var(flag, Expr::IntrOp(LogicGt(selectNamed(limit), Term::IntS32Const(0).widen())).widen(), true).widen(),
          Stmt::While(selectNamed(flag).widen(), {Stmt::Cond(selectNamed(skip).widen(), {Stmt::Cont().widen()}, {}).widen(),
                                                  Mut(selectNamed(flag), Expr::Alias(Term::Bool1Const(false).widen()).widen()).widen()})
              .widen(),
          ret(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});
  const ScopedEnv verbose(polyregion::env::PolycVerboseNames, std::string("1"));

  const auto source = [&](const Target target) {
    polyregion::compiler::Options opts{target, ""};
    opts.pipelineSpec = "Mirror";
    const auto c = polyregion::compiler::compile(program, opts, OptLevel::O0);
    INFO(repr(c));
    REQUIRE(c.binary);
    return std::string(c.binary->begin(), c.binary->end());
  };

  const auto metal = source(Target::Source_C_Metal1_0);
  CHECK(metal ^ contains_slice("while(true) {"));
  CHECK(metal ^ contains_slice("if (!(polyregion_opaque(flag))) break;"));
  CHECK(metal ^ contains_slice("continue;"));
  CHECK_FALSE(metal ^ contains_slice("while(flag)"));

  const auto opencl = source(Target::Source_C_OpenCL1_1);
  CHECK(opencl ^ contains_slice("while(flag)"));
  CHECK_FALSE(opencl ^ contains_slice("while(true) {"));
}

TEST_CASE("MSL routes variable loop bounds through the opaque helper", "[backend][metal]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto named = [](const std::string &name, const int col) {
    return Named(name, Type::IntS64(), Origin(SourcePosition("loop.cpp", 1, col), name, Sym({name})));
  };
  const Named n = named("n", 1), acc = named("acc", 2), i = named("i", 3), j = named("j", 4);
  const auto sum = [&](const Named &ind) {
    return Mut(selectNamed(acc), Expr::IntrOp(Add(selectNamed(acc), selectNamed(ind), Type::IntS64())).widen()).widen();
  };
  const Function entry =
      mkFn("kernel", {Arg(n, {})}, Type::Unit0(),
           {Var(acc, Expr::Alias(Term::IntS64Const(0).widen()).widen(), true).widen(),
            ForRange(i, Term::IntS64Const(0).widen(), selectNamed(n).widen(), Term::IntS64Const(1).widen(), {sum(i)}).widen(),
            ForRange(j, Term::IntS64Const(0).widen(), Term::IntS64Const(4).widen(), Term::IntS64Const(1).widen(), {sum(j)}).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});
  const ScopedEnv verbose(polyregion::env::PolycVerboseNames, std::string("1"));
  const auto source = [&](const Target target) {
    polyregion::compiler::Options opts{target, ""};
    opts.pipelineSpec = "Mirror";
    const auto c = polyregion::compiler::compile(program, opts, OptLevel::O0);
    INFO(repr(c));
    REQUIRE(c.binary);
    return std::string(c.binary->begin(), c.binary->end());
  };

  const auto metal = source(Target::Source_C_Metal1_0);
  CHECK(metal ^ contains_slice("static inline T polyregion_opaque(T x) { volatile T v = x; return v; }"));
  CHECK(metal ^ contains_slice("i < polyregion_opaque(n);"));
  CHECK(metal ^ contains_slice("j < 4l;"));
  CHECK_FALSE(metal ^ contains_slice("polyregion_opaque(4l)"));

  const auto opencl = source(Target::Source_C_OpenCL1_1);
  CHECK_FALSE(opencl ^ contains_slice("polyregion_opaque"));
}

TEST_CASE("MSL rejects unsupported atomic types", "[backend][metal][atomic]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto compile = [&](const Type::Any &tpe, const Term::Any &value, const TypeSpace::Any &space = TypeSpace::Global().widen()) {
    const auto ptrTpe = Type::Ptr(tpe, space).widen();
    const Named ptr("ptr", ptrTpe), result("result", tpe);
    const Function entry =
        mkFn("kernel", {Arg(ptr, {})}, Type::Unit0(),
             {Var(result,
                  Expr::SpecOp(Spec::GpuAtomicRMW(AtomicOp::Add(), selectNamed(ptr), value, MemScope::Device(), MemOrder::Relaxed(), tpe))
                      .widen(),
                  false)
                  .widen(),
              Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
             FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
    opts.pipelineSpec = "Mirror";
    return polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  };

  REQUIRE_THROWS_WITH(compile(Type::IntS64(), Term::IntS64Const(1).widen()),
                      Catch::Matchers::ContainsSubstring("MSL supports only 32-bit integer atomic RMW"));
  REQUIRE_THROWS_WITH(compile(Type::Float32(), Term::Float32Const(1).widen()),
                      Catch::Matchers::ContainsSubstring("MSL supports only 32-bit integer atomic RMW"));
  REQUIRE_THROWS_WITH(compile(Type::IntS32(), Term::IntS32Const(1).widen(), TypeSpace::Private()),
                      Catch::Matchers::ContainsSubstring("MSL atomic RMW requires device or threadgroup storage"));
}

TEST_CASE("MSL lowers volatile aggregate access memberwise", "[backend][metal][volatile]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym innerName({"Inner"}), outerName({"Outer"});
  const auto inner = Type::Struct(innerName, {}).widen();
  const auto outer = Type::Struct(outerName, {}).widen();
  const StructDef innerDef(innerName, {}, {Named("x", Type::IntS32())}, {}, false);
  const StructDef outerDef(outerName, {}, {Named("inner", inner), Named("values", Type::Arr(Type::IntU16(), 2, TypeSpace::Private()))}, {},
                           false);
  const auto makeFnFor = [&](const std::string &name, const TypeSpace::Any &space) {
    const auto ptrTpe = Type::Ptr(outer, space).widen();
    const Named ptr("ptr", ptrTpe), loaded("loaded", outer), loadedAgain("loadedAgain", outer), stored("stored", Type::Unit0()),
        storedAgain("storedAgain", Type::Unit0());
    return mkFn(name, {Arg(ptr, {})}, Type::Unit0(),
                {Var(loaded, Expr::SpecOp(Spec::GpuVolatileLoad(selectNamed(ptr), outer)).widen(), false).widen(),
                 Var(stored, Expr::SpecOp(Spec::GpuVolatileStore(selectNamed(ptr), selectNamed(loaded))).widen(), false).widen(),
                 Var(loadedAgain, Expr::SpecOp(Spec::GpuVolatileLoad(selectNamed(ptr), outer)).widen(), false).widen(),
                 Var(storedAgain, Expr::SpecOp(Spec::GpuVolatileStore(selectNamed(ptr), selectNamed(loadedAgain))).widen(), false).widen(),
                 Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()});
  };
  const Function entry = mkFn("kernel", {}, Type::Unit0(), {Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto global = makeFnFor("global_access", TypeSpace::Global());
  const auto local = makeFnFor("local_access", TypeSpace::Local());
  const auto priv = makeFnFor("private_access", TypeSpace::Private());
  polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {global, local, priv}, {innerDef, outerDef}, PassPhase::Initial(), {}), opts,
                                               OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary);
  const std::string source(c.binary->begin(), c.binary->end());
  for (const auto &space : {"device", "threadgroup", "thread"}) {
    CHECK(source ^ contains_slice("_pr_vld_" + std::string(space) + "_Outer"));
    CHECK(source ^ contains_slice("_pr_vst_" + std::string(space) + "_Outer"));
  }
  CHECK(source ^ contains_slice("r.inner.x = (*p).inner.x;"));
  CHECK(source ^ contains_slice("for (int _vc1 = 0; _vc1 < 2; _vc1++)"));
  CHECK(source ^ contains_slice("(*p).values[_vc1] = v.values[_vc1];"));
  const auto loadNeedle = std::string("Outer _pr_vld_device_Outer(");
  const auto storeNeedle = std::string("void _pr_vst_device_Outer(");
  const auto loadDefinition = source ^ index_of_slice(loadNeedle);
  const auto storeDefinition = source ^ index_of_slice(storeNeedle);
  REQUIRE(loadDefinition >= 0);
  REQUIRE(storeDefinition >= 0);
  CHECK_FALSE((source | drop(loadDefinition + 1) | contains_slice(loadNeedle)));
  CHECK_FALSE((source | drop(storeDefinition + 1) | contains_slice(storeNeedle)));
  const auto again = polyregion::compiler::compile(Program(entry, {global, local, priv}, {innerDef, outerDef}, PassPhase::Initial(), {}),
                                                   opts, OptLevel::O0);
  REQUIRE(again.binary);
  CHECK(source == std::string(again.binary->begin(), again.binary->end()));
}

TEST_CASE("LLVM GPU targets lower volatile access", "[backend][volatile]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto ptrTpe = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named ptr("ptr", ptrTpe), loaded("loaded", Type::IntS32()), stored("stored", Type::Unit0());
  const Function entry =
      mkFn("kernel", {Arg(ptr, {})}, Type::Unit0(),
           {Var(loaded, Expr::SpecOp(Spec::GpuVolatileLoad(selectNamed(ptr), Type::IntS32())).widen(), false).widen(),
            Var(stored, Expr::SpecOp(Spec::GpuVolatileStore(selectNamed(ptr), selectNamed(loaded))).widen(), false).widen(),
            Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});

  for (const auto &[target, arch] : std::vector<std::pair<Target, std::string>>{
           {Target::Object_LLVM_NVPTX64, "sm_35"},
           {Target::Object_LLVM_AMDGCN, "gfx906"},
           {Target::Object_LLVM_SPIRV64_Kernel, ""},
       }) {
    INFO(arch);
    auto compiled = polyregion::compiler::compile(program, {target, arch}, OptLevel::O0);
    CHECK(compiled.messages == "");
    CHECK(compiled.binary != std::nullopt);
  }
}

static Program indexStoreProgram(const Type::Any &indexTpe) {
  using namespace polyregion::polyast::dsl;
  const auto ptrTpe = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named ptr("ptr", ptrTpe), idx("idx", indexTpe);
  return Program(
      mkFn("store", {Arg(ptr, {}), Arg(idx, {})}, Type::Unit0(),
           {Update(Term::Select(ptr, {}, ptrTpe), Term::Select(idx, {}, indexTpe), Term::IntS32Const(42).widen()).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true),
      {}, {}, PassPhase::Initial(), {});
}

static std::set<llvm::Instruction::CastOps> gepIndexCasts(const std::string &ir) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(ir, diagnostic, context);
  REQUIRE(module);
  std::set<llvm::Instruction::CastOps> casts;
  for (const auto &F : *module)
    for (const auto &I : llvm::instructions(F))
      if (const auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I))
        for (const auto &index : gep->indices())
          if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(index.get());
              cast && cast->getSrcTy()->isIntegerTy(32) && cast->getDestTy()->isIntegerTy(64))
            casts.insert(cast->getOpcode());
  return casts;
}

TEST_CASE("indices widen by their signedness on LLVM targets", "[backend][index]") {
  polyregion::compiler::initialise();
  const auto unsignedProgram = indexStoreProgram(Type::IntU32().widen());
  const auto signedProgram = indexStoreProgram(Type::IntS32().widen());

  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto castsOf = [&](const Program &program, const Target target, const std::string &arch) {
    const auto compiled = polyregion::compiler::compile(program, {target, arch}, OptLevel::O0);
    REQUIRE(compiled.binary);
    return gepIndexCasts(llvmIrOf(compiled));
  };
  for (const auto &[target, arch] : std::vector<std::pair<Target, std::string>>{
           {Target::Object_LLVM_HOST, "native"},
           {Target::Object_LLVM_NVPTX64, "sm_35"},
           {Target::Object_LLVM_AMDGCN, "gfx906"},
       }) {
    INFO(arch);
    CHECK(castsOf(unsignedProgram, target, arch) == std::set{llvm::Instruction::ZExt});
    CHECK(castsOf(signedProgram, target, arch) == std::set{llvm::Instruction::SExt});
  }
}

TEST_CASE("glcompute keeps indices out of 64-bit GEPs", "[backend][index][spirv][vulkan]") {
  polyregion::compiler::initialise();

  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  for (const auto &program : {indexStoreProgram(Type::IntU32().widen()), indexStoreProgram(Type::IntS32().widen())}) {
    const auto compiled = polyregion::compiler::compile(program, {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
    REQUIRE(compiled.binary);
    CHECK(gepIndexCasts(eventDataOf(compiled, "llvm_to_spirv_ir")).empty());
  }
}

TEST_CASE("SPIR-V targets lower workgroup collectives", "[backend][group][spirv]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto tpe = Type::IntS32().widen();
  const Named value("value", tpe), predicate("predicate", Type::Bool1());
  const auto collective = [&](const std::string &name, const Spec::Any &op) {
    return Var(Named(name, tpe), Expr::SpecOp(op).widen(), false).widen();
  };
  const Function entry = mkFn("kernel", {Arg(value, {}), Arg(predicate, {})}, Type::Unit0(),
                              {collective("reduce", Spec::GpuGroupReduce(AtomicOp::Add(), selectNamed(value), tpe)),
                               collective("inclusive", Spec::GpuGroupInclusiveScan(AtomicOp::Min(), selectNamed(value), tpe)),
                               collective("exclusive", Spec::GpuGroupExclusiveScan(AtomicOp::Max(), selectNamed(value), tpe)),
                               Var(Named("any", Type::Bool1()),
                                   Expr::SpecOp(Spec::GpuGroupReduce(AtomicOp::Or(), selectNamed(predicate), Type::Bool1())).widen(), false)
                                   .widen(),
                               ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));

  CHECK_THROWS_WITH(polyregion::compiler::compile(program, {Target::Object_LLVM_SPIRV64_Kernel, "1_1"}, OptLevel::O0),
                    Catch::Matchers::ContainsSubstring("SubgroupLower must lower it"));
  const auto compiled = polyregion::compiler::compile(program, {Target::Object_LLVM_SPIRV64_Kernel, "2_0"}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("work_group_reduce_add"));
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("work_group_scan_inclusive_min"));
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("work_group_scan_exclusive_max"));
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("work_group_any"));
  CHECK_THROWS_WITH(polyregion::compiler::compile(program, {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0),
                    Catch::Matchers::ContainsSubstring("Spec::GpuGroupReduce requires SubgroupLower for SPIRV-Vulkan"));
}

TEST_CASE("MSL rejects subgroup-only implementations for workgroup collectives", "[backend][group][metal]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto tpe = Type::IntS32().widen();
  const Named value("value", tpe), result("result", tpe);
  const auto compile = [&](const Spec::Any &op) {
    const Function entry = mkFn("kernel", {Arg(value, {})}, Type::Unit0(), {Var(result, Expr::SpecOp(op).widen(), false).widen(), ret()},
                                FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
    opts.pipelineSpec = "Mirror";
    return polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  };

  CHECK_THROWS_WITH(compile(Spec::GpuGroupReduce(AtomicOp::Add(), selectNamed(value), tpe)),
                    Catch::Matchers::ContainsSubstring("Spec::GpuGroupReduce lowering is not available"));
  CHECK_THROWS_WITH(compile(Spec::GpuGroupInclusiveScan(AtomicOp::Add(), selectNamed(value), tpe)),
                    Catch::Matchers::ContainsSubstring("Spec::GpuGroupInclusiveScan lowering is not available"));
  CHECK_THROWS_WITH(compile(Spec::GpuGroupExclusiveScan(AtomicOp::Add(), selectNamed(value), tpe)),
                    Catch::Matchers::ContainsSubstring("Spec::GpuGroupExclusiveScan lowering is not available"));
}

TEST_CASE("OpenCL C rejects unavailable workgroup collectives", "[backend][group][opencl]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto tpe = Type::IntS32().widen();
  const Named value("value", tpe), result("result", tpe);
  const auto compile = [&](const Spec::Any &op) {
    const Function entry = mkFn("kernel", {Arg(value, {})}, Type::Unit0(), {Var(result, Expr::SpecOp(op).widen(), false).widen(), ret()},
                                FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
    opts.pipelineSpec = "Mirror";
    return polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  };

  CHECK_THROWS_WITH(compile(Spec::GpuGroupReduce(AtomicOp::Add(), selectNamed(value), tpe)),
                    Catch::Matchers::ContainsSubstring("Spec::GpuGroupReduce lowering is not available"));
  CHECK_THROWS_WITH(compile(Spec::GpuGroupInclusiveScan(AtomicOp::Add(), selectNamed(value), tpe)),
                    Catch::Matchers::ContainsSubstring("Spec::GpuGroupInclusiveScan lowering is not available"));
  CHECK_THROWS_WITH(compile(Spec::GpuGroupExclusiveScan(AtomicOp::Add(), selectNamed(value), tpe)),
                    Catch::Matchers::ContainsSubstring("Spec::GpuGroupExclusiveScan lowering is not available"));
}

TEST_CASE("LLVM GPU workgroup collectives report target-specific support", "[backend][group]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto tpe = Type::IntS32().widen();
  const Named value("value", tpe), result("result", tpe);
  const auto program = [&](const Spec::Any &op) {
    const Function entry = mkFn("kernel", {Arg(value, {})}, Type::Unit0(), {Var(result, Expr::SpecOp(op).widen(), false).widen(), ret()},
                                FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    return Program(entry, {}, {}, PassPhase::Initial(), {});
  };

  const auto nvptxReduce = polyregion::compiler::compile(program(Spec::GpuGroupReduce(AtomicOp::Add(), selectNamed(value), tpe)),
                                                         {Target::Object_LLVM_NVPTX64, "sm_70"}, OptLevel::O0);
  INFO(repr(nvptxReduce));
  REQUIRE(nvptxReduce.binary);
  for (const auto &op : {AtomicOp::Any(AtomicOp::Sub()), AtomicOp::Any(AtomicOp::Xchg())})
    CHECK_THROWS_WITH(polyregion::compiler::compile(program(Spec::GpuGroupReduce(op, selectNamed(value), tpe)),
                                                    {Target::Object_LLVM_NVPTX64, "sm_70"}, OptLevel::O0),
                      Catch::Matchers::ContainsSubstring("SubgroupLower must lower it"));
  for (const auto &op : {Spec::Any(Spec::GpuGroupInclusiveScan(AtomicOp::Add(), selectNamed(value), tpe)),
                         Spec::Any(Spec::GpuGroupExclusiveScan(AtomicOp::Add(), selectNamed(value), tpe))})
    CHECK_THROWS_WITH(polyregion::compiler::compile(program(op), {Target::Object_LLVM_NVPTX64, "sm_70"}, OptLevel::O0),
                      Catch::Matchers::ContainsSubstring("lowering not yet implemented"));

  for (const auto &op : {Spec::Any(Spec::GpuGroupReduce(AtomicOp::Add(), selectNamed(value), tpe)),
                         Spec::Any(Spec::GpuGroupInclusiveScan(AtomicOp::Add(), selectNamed(value), tpe)),
                         Spec::Any(Spec::GpuGroupExclusiveScan(AtomicOp::Add(), selectNamed(value), tpe))})
    CHECK_THROWS_WITH(polyregion::compiler::compile(program(op), {Target::Object_LLVM_AMDGCN, "gfx906"}, OptLevel::O0),
                      Catch::Matchers::ContainsSubstring("lowering not yet implemented"));
}

TEST_CASE("native group collective predicate drives the lowering arguments", "[backend][group]") {
  using namespace polyregion::compiletime;
  CHECK(groupNative(Target::Object_LLVM_NVPTX64, "sm_70", GroupKind::Reduce, "Add", "F32"));
  CHECK(groupNative(Target::Object_LLVM_NVPTX64, "sm_70", GroupKind::Reduce, "Xor", "U64"));
  CHECK_FALSE(groupNative(Target::Object_LLVM_NVPTX64, "sm_70", GroupKind::Reduce, "Xor", "F32"));
  CHECK_FALSE(groupNative(Target::Object_LLVM_NVPTX64, "sm_70", GroupKind::Inclusive, "Add", "I32"));
  CHECK_FALSE(groupNative(Target::Object_LLVM_AMDGCN, "gfx906", GroupKind::Reduce, "Add", "I32"));
  CHECK(groupNative(Target::Source_C_OpenCL2_0, "", GroupKind::Exclusive, "Max", "I64"));
  CHECK(groupNative(Target::Source_C_OpenCL2_0, "", GroupKind::Reduce, "Or", "Bool1"));
  CHECK_FALSE(groupNative(Target::Source_C_OpenCL2_0, "", GroupKind::Reduce, "Or", "I32"));
  CHECK_FALSE(groupNative(Target::Source_C_OpenCL2_0, "", GroupKind::Inclusive, "And", "I32"));
  CHECK(groupNative(Target::Object_LLVM_SPIRV64_Kernel, "2_0", GroupKind::Reduce, "Min", "F64"));
  CHECK_FALSE(groupNative(Target::Object_LLVM_SPIRV64_Kernel, "1_1", GroupKind::Reduce, "Min", "F64"));
  for (const auto target : {Target::Source_C_OpenCL1_1, Target::Source_C_Metal1_0, Target::Object_LLVM_SPIRV_GLCompute,
                            Target::Object_LLVM_HOST, Target::Object_LLVM_AMDGCN})
    CHECK(groupLowerArgs(target, "") == "lowerGroups=true");
  CHECK(groupLowerArgs(Target::Object_LLVM_SPIRV64_Kernel, "1_1") == "lowerGroups=true");
  CHECK(groupLowerArgs(Target::Object_LLVM_NVPTX64, "sm_70").find("nativeGroups=reduce.Add.I32") != std::string::npos);
}

TEST_CASE("OpenCL C 2.0 names address spaces only at the kernel boundary", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto globalPtr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named out("out", globalPtr), alias("alias", globalPtr);
  const Function entry = mkFn("kernel", {Arg(out, {})}, Type::Unit0(),
                              {Var(alias, Expr::Alias(selectNamed(out)).widen(), false).widen(),
                               Update(selectNamed(alias), Term::IntS64Const(0).widen(), Term::IntS32Const(7).widen()).widen(), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto source = [&](Target target) {
    const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), {target, ""}, OptLevel::O0);
    INFO(repr(compiled));
    REQUIRE(compiled.binary);
    return std::string(compiled.binary->begin(), compiled.binary->end());
  };
  const auto generic = source(Target::Source_C_OpenCL2_0);
  CHECK(generic ^ contains_slice("kernel void _kernel(global int* _polyregion_arg_base_0"));
  CHECK(generic ^ contains_slice("  int* _v"));
  CHECK_FALSE(generic ^ contains_slice("  global int* _v"));
  CHECK(source(Target::Source_C_OpenCL1_1) ^ contains_slice("  global int* _v"));
}

TEST_CASE("OpenCL C 2.0 keeps work-group collectives native and requires generic devices", "[backend][group]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto tpe = Type::IntS32().widen();
  const Named value("value", tpe), sum("sum", tpe), least("least", tpe), prefix("prefix", tpe), any("any", Type::Bool1());
  const auto group = [&](const Named &name, const Spec::Any &op) { return Var(name, Expr::SpecOp(op).widen(), false).widen(); };
  const Function entry = mkFn("kernel", {Arg(value, {})}, Type::Unit0(),
                              {group(sum, Spec::GpuGroupReduce(AtomicOp::Add(), selectNamed(value), tpe)),
                               group(least, Spec::GpuGroupReduce(AtomicOp::Min(), selectNamed(value), tpe)),
                               group(prefix, Spec::GpuGroupInclusiveScan(AtomicOp::Add(), selectNamed(value), tpe)),
                               group(any, Spec::GpuGroupReduce(AtomicOp::Or(), Term::Bool1Const(true).widen(), Type::Bool1())), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto compiled =
      polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), {Target::Source_C_OpenCL2_0, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  const std::string code(compiled.binary->begin(), compiled.binary->end());
  CHECK(code ^ contains_slice("work_group_reduce_add("));
  CHECK(code ^ contains_slice("work_group_reduce_min("));
  CHECK(code ^ contains_slice("work_group_scan_inclusive_add("));
  CHECK(code ^ contains_slice("work_group_any("));
  CHECK(code ^ contains_slice("POLYREGION_OPENCL_C_VERSION 200"));
  CHECK(compiled.features ^ contains(std::string("generic_address_space")));
  CHECK(compiled.features ^ contains(std::string("work_group_collectives")));
}

TEST_CASE("package entry pipelines lower workgroup collectives on non-native routes", "[backend][group]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto tpe = Type::IntS32().widen();
  const Named value("value", tpe), result("result", tpe), inclusive("inclusive", tpe), exclusive("exclusive", tpe);
  const Function entry = mkFn(
      "kernel", {Arg(value, {})}, Type::Unit0(),
      {Var(result, Expr::SpecOp(Spec::GpuGroupReduce(AtomicOp::Add(), selectNamed(value), tpe)).widen(), false).widen(),
       Var(inclusive, Expr::SpecOp(Spec::GpuGroupInclusiveScan(AtomicOp::Add(), selectNamed(value), tpe)).widen(), false).widen(),
       Var(exclusive, Expr::SpecOp(Spec::GpuGroupExclusiveScan(AtomicOp::Add(), selectNamed(value), tpe)).widen(), false).widen(), ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});

  struct Route {
    Target target;
    const char *arch;
    const char *pipeline;
  };
  const std::vector<Route> routes{
      {Target::Source_C_OpenCL1_1, "", "SubgroupLower(lowerGroups=true);StructuredExit;RegionRespace;ArenaLower"},
      {Target::Source_C_Metal1_0, "", "SubgroupLower(lowerGroups=true);StructuredExit;RegionRespace;ArenaLower"},
      {Target::Object_LLVM_SPIRV_GLCompute, "",
       "SubgroupLower(lowerGroups=true);StructuredExit;PartialEval(canonicaliseAddresses=true);ArenaView;RegionRespace;VerifyAnchors("
       "strict=true)"},
      {Target::Object_LLVM_SPIRV64_Kernel, "",
       "SubgroupLower(lowerSubgroups=false,lowerGroups=true);StructuredExit;RegionRespace;ArenaLower"},
      {Target::Object_LLVM_NVPTX64, "sm_70", "SubgroupLower(lowerSubgroups=false,lowerGroups=true);StructuredExit"},
      {Target::Object_LLVM_AMDGCN, "gfx906", "SubgroupLower(lowerSubgroups=false,lowerGroups=true);StructuredExit"},
      {Target::Object_LLVM_HOST, "native", "SubgroupLower(lowerSubgroups=false,lowerGroups=true);StructuredExit"},
  };
  for (const auto &[target, arch, pipeline] : routes) {
    INFO(arch);
    polyregion::compiler::Options opts{target, arch};
    opts.pipelineSpec = pipeline;
    const auto compiled = polyregion::compiler::compile(program, opts, OptLevel::O0);
    INFO(repr(compiled));
    REQUIRE(compiled.binary);
  }
}

TEST_CASE("LLVM aggregate volatile access uses its natural transaction alignment", "[backend][volatile]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym pairName({"Pair"});
  const auto pairType = Type::Struct(pairName, {}).widen();
  const StructDef pair(pairName, {}, {Named("x", Type::IntS32()), Named("y", Type::IntS32())}, {}, false);
  const Named ptr("ptr", Type::Ptr(pairType, TypeSpace::Global())), loaded("loaded", pairType), stored("stored", Type::Unit0());
  const Function entry =
      mkFn("kernel", {Arg(ptr, {})}, Type::Unit0(),
           {Var(loaded, Expr::SpecOp(Spec::GpuVolatileLoad(selectNamed(ptr), pairType)).widen(), false).widen(),
            Var(stored, Expr::SpecOp(Spec::GpuVolatileStore(selectNamed(ptr), selectNamed(loaded))).widen(), false).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  for (const auto &[target, arch] :
       std::vector<std::pair<Target, std::string>>{{Target::Object_LLVM_NVPTX64, "sm_60"}, {Target::Object_LLVM_SPIRV64_Kernel, ""}}) {
    INFO(arch);
    const auto compiled = polyregion::compiler::compile(Program(entry, {}, {pair}, PassPhase::Initial(), {}), {target, arch}, OptLevel::O0);
    REQUIRE(compiled.binary);
    CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("load volatile i64, ptr"));
    CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("store volatile i64"));
    CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring(", align 8"));
  }
}

TEST_CASE("Vulkan preserves typed aggregate volatile access", "[backend][volatile][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym pairName({"Pair"});
  const auto pairType = Type::Struct(pairName, {}).widen();
  const StructDef pair(pairName, {}, {Named("x", Type::IntS32()), Named("y", Type::IntS32())}, {}, false);
  const Named value("value", pairType), ptr("ptr", Type::Ptr(pairType, TypeSpace::Private())), loaded("loaded", pairType),
      stored("stored", Type::Unit0());
  const Function entry =
      mkFn("kernel", {}, Type::Unit0(),
           {Var(value, std::optional<Expr::Any>{}, true).widen(),
            Var(ptr, Expr::RefTo(selectNamed(value).widen(), {}, pairType, TypeSpace::Private(), Region::Opaque()).widen(), false).widen(),
            Var(loaded, Expr::SpecOp(Spec::GpuVolatileLoad(selectNamed(ptr), pairType)).widen(), false).widen(),
            Var(stored, Expr::SpecOp(Spec::GpuVolatileStore(selectNamed(ptr), selectNamed(loaded))).widen(), false).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {pair}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("load volatile %Pair"));
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("store volatile %Pair"));
  CHECK_THAT(llvmIrOf(compiled), !Catch::Matchers::ContainsSubstring("load volatile i64"));
  CHECK_THAT(llvmIrOf(compiled), !Catch::Matchers::ContainsSubstring("store volatile i64"));
}

TEST_CASE("AMDGPU backs dynamic local arrays with the launch-sized LDS", "[backend][amdgpu]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto dynTpe = Type::Arr(Type::IntS32(), 0, TypeSpace::Local());
  const Named first("first", dynTpe), second("second", dynTpe), loaded("loaded", Type::IntS32());
  const Function entry =
      mkFn("kernel", {}, Type::Unit0(),
           {Var(first, std::optional<Expr::Any>{}, true).widen(), Var(second, std::optional<Expr::Any>{}, true).widen(),
            Update(selectNamed(first), Term::IntU32Const(3).widen(), Term::IntS32Const(7).widen()).widen(),
            Var(loaded, Expr::Index(selectNamed(second), Term::IntU32Const(3).widen(), Type::IntS32()).widen(), false).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_AMDGCN, "gfx1036"}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  const auto ir = llvmIrOf(compiled);
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("external addrspace(3) global [0 x i8]"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("@first_wg"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("@second_wg"));
}

TEST_CASE("AMDGPU widens a local pointer field to a generic pointer through an address-space cast", "[backend][amdgpu]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym holderSym({"LocalHolder"});
  const auto holderTpe = Type::Struct(holderSym, {}).widen();
  const auto localPtr = Type::Ptr(Type::IntS16(), TypeSpace::Local()).widen();
  const auto genericPtr = Type::Ptr(Type::IntS16(), TypeSpace::Global()).widen();
  const StructDef holderDef(holderSym, {}, {Named("p", localPtr)}, {}, false);
  const Named storage("storage", Type::Arr(Type::IntS16(), 16, TypeSpace::Local())), holder("holder", holderTpe),
      generic("generic", genericPtr);
  const Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {Var(storage, std::optional<Expr::Any>{}, true).widen(), Var(holder, std::optional<Expr::Any>{}, true).widen(),
       Mut(Term::Select(holder, {PathStep::Field("p").widen()}, localPtr),
           Expr::RefTo(selectNamed(storage), Term::IntS64Const(0).widen(), Type::IntS16(), TypeSpace::Local(), Region::Opaque()).widen())
           .widen(),
       Var(generic, Expr::Cast(Term::Select(holder, {PathStep::Field("p").widen()}, localPtr).widen(), genericPtr).widen(), false).widen(),
       Update(selectNamed(generic), Term::IntS64Const(0).widen(), Term::IntS16Const(5).widen()).widen(), ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {holderDef}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_AMDGCN, "gfx1036"}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  const auto ir = llvmIrOf(compiled);
  CHECK(ir ^ contains_slice("load ptr addrspace(3)"));
  CHECK(ir ^ contains_slice("addrspacecast ptr addrspace(3)"));
}

TEST_CASE("Vulkan backs dynamic local arrays with one typed workgroup global", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto dynTpe = Type::Arr(Type::IntS32(), 0, TypeSpace::Local());
  const Named first("first", dynTpe), second("second", dynTpe), loaded("loaded", Type::IntS32());
  const Function entry =
      mkFn("kernel", {}, Type::Unit0(),
           {Var(first, std::optional<Expr::Any>{}, true).widen(), Var(second, std::optional<Expr::Any>{}, true).widen(),
            Update(selectNamed(first), Term::IntU32Const(3).widen(), Term::IntS32Const(7).widen()).widen(),
            Var(loaded, Expr::Index(selectNamed(second), Term::IntU32Const(3).widen(), Type::IntS32()).widen(), false).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  const auto ir = llvmIrOf(compiled);
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("alloca [0 x"));
  CHECK(llvm::Regex("internal addrspace\\(3\\) global \\[[1-9][0-9]* x i32\\]").match(ir));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("@first_wg"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("@second_wg"));
}

TEST_CASE("Vulkan addresses a pointer walking a workgroup array through the array", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto localPtr = Type::Ptr(Type::IntS32(), TypeSpace::Local());
  const Named shared("shared", Type::Arr(Type::IntS32(), 0, TypeSpace::Local())), cursor("cursor", localPtr), next("next", localPtr),
      i("i", Type::IntS64());
  const Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {Var(shared, std::optional<Expr::Any>{}, true).widen(),
       Var(cursor,
           Expr::RefTo(selectNamed(shared), Term::IntS64Const(1).widen(), Type::IntS32(), TypeSpace::Local(), Region::Opaque()).widen(),
           true)
           .widen(),
       ForRange(i, Term::IntS64Const(0).widen(), Term::IntS64Const(4).widen(), Term::IntS64Const(1).widen(),
                {Update(selectNamed(cursor), Term::IntS64Const(0).widen(), Term::IntS32Const(7).widen()).widen(),
                 Var(next,
                     Expr::RefTo(selectNamed(cursor), Term::IntS64Const(1).widen(), Type::IntS32(), TypeSpace::Local(), Region::Opaque())
                         .widen(),
                     false)
                     .widen(),
                 Mut(selectNamed(cursor), Expr::Alias(selectNamed(next)).widen()).widen()})
           .widen(),
       ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
}

TEST_CASE("Vulkan copies a poison aggregate into a struct field as a no-op", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym pairSym({"Pair"}), outerSym({"Outer"});
  const auto pair = Type::Struct(pairSym, {}).widen();
  const auto outer = Type::Struct(outerSym, {}).widen();
  const StructDef pairDef(pairSym, {}, {Named("a", Type::IntS32()), Named("b", Type::IntS32())}, {}, false);
  const StructDef outerDef(outerSym, {}, {Named("tag", Type::IntS32()), Named("inner", pair)}, {}, false);
  const Named holder("holder", outer);
  const Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {Var(holder, std::optional<Expr::Any>{}, true).widen(),
       Mut(Term::Select(holder, {PathStep::Field("inner").widen()}, pair), Expr::Alias(Term::Poison(pair).widen()).widen()).widen(), ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {pairDef, outerDef}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
}

TEST_CASE("Vulkan addresses a struct's first member through an explicit access chain", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym innerSym({"Inner"}), outerSym({"Outer"});
  const auto inner = Type::Struct(innerSym, {}).widen();
  const auto outer = Type::Struct(outerSym, {}).widen();
  const StructDef innerDef(innerSym, {}, {Named("a", Type::IntS32()), Named("b", Type::IntS32()), Named("c", Type::IntS32())}, {}, false);
  const StructDef outerDef(outerSym, {}, {Named("first", inner), Named("tag", Type::IntS32())}, {}, false);
  const Named out("out", Type::Ptr(outer, TypeSpace::Global())), source("source", inner);
  const Function entry = mkFn(
      "kernel", {Arg(out, {})}, Type::Unit0(),
      {Var(source, std::optional<Expr::Any>{}, true).widen(),
       Mut(Term::Select(source, {PathStep::Field("b").widen()}, Type::IntS32()), Expr::Alias(Term::IntS32Const(5).widen()).widen()).widen(),
       Mut(Term::Select(out, {PathStep::Field("first").widen()}, inner), Expr::Alias(Term::Select(source, {}, inner).widen()).widen())
           .widen(),
       ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {innerDef, outerDef}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(eventDataOf(compiled, "llvm_to_spirv_ir"), diagnostic, context);
  REQUIRE(module);
  const auto pointee = [](const llvm::Value *v) -> llvm::Type * {
    if (const auto *gep = llvm::dyn_cast<llvm::GEPOperator>(v)) return gep->getResultElementType();
    if (const auto *call = llvm::dyn_cast<llvm::CallInst>(v); call && call->arg_size() > 0)
      if (const auto *handle = llvm::dyn_cast<llvm::TargetExtType>(call->getArgOperand(0)->getType());
          handle && handle->getNumTypeParameters() > 0)
        if (const auto *runtime = llvm::dyn_cast<llvm::ArrayType>(handle->getTypeParameter(0))) return runtime->getElementType();
    return nullptr;
  };
  for (const llvm::Function &F : *module)
    for (const llvm::Instruction &I : llvm::instructions(F))
      if (const auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I); gep && gep->getSourceElementType()->isStructTy())
        if (auto *base = pointee(gep->getPointerOperand())) CHECK(base == gep->getSourceElementType());
}

TEST_CASE("Vulkan loads a pointer chosen between two buffers in each branch", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto i32Ptr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named lhs("lhs", i32Ptr), rhs("rhs", i32Ptr), out("out", i32Ptr), flag("flag", Type::Bool1()), chosen("chosen", i32Ptr),
      value("value", Type::IntS32());
  const Function entry = mkFn(
      "kernel", {Arg(lhs, {}), Arg(rhs, {}), Arg(out, {}), Arg(flag, {})}, Type::Unit0(),
      {Var(chosen, std::optional<Expr::Any>{}, true).widen(),
       Cond(Term::Select(flag, {}, Type::Bool1()).widen(),
            {Mut(Term::Select(chosen, {}, i32Ptr), Expr::Alias(Term::Select(lhs, {}, i32Ptr).widen()).widen()).widen()},
            {Mut(Term::Select(chosen, {}, i32Ptr), Expr::Alias(Term::Select(rhs, {}, i32Ptr).widen()).widen()).widen()})
           .widen(),
       Var(value, Expr::Index(Term::Select(chosen, {}, i32Ptr).widen(), Term::IntS64Const(0).widen(), Type::IntS32()).widen(), false)
           .widen(),
       Update(Term::Select(out, {}, i32Ptr), Term::IntS64Const(0).widen(), Term::Select(value, {}, Type::IntS32()).widen()).widen(), ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(eventDataOf(compiled, "llvm_to_spirv_ir"), !Catch::Matchers::ContainsSubstring("phi ptr"));
}

TEST_CASE("Vulkan loads struct fields of a pointer chosen between two buffers in each branch", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym tripleSym({"Triple"});
  const auto triple = Type::Struct(tripleSym, {}).widen();
  const StructDef tripleDef(tripleSym, {}, {Named("a", Type::IntS32()), Named("b", Type::IntS32()), Named("c", Type::IntS32())}, {}, false);
  const auto triplePtr = Type::Ptr(triple, TypeSpace::Global()).widen();
  const Named lhs("lhs", triplePtr), rhs("rhs", triplePtr), out("out", triplePtr), flag("flag", Type::Bool1()), chosen("chosen", triplePtr);
  const Function entry =
      mkFn("kernel", {Arg(lhs, {}), Arg(rhs, {}), Arg(out, {}), Arg(flag, {})}, Type::Unit0(),
           {Var(chosen, std::optional<Expr::Any>{}, true).widen(),
            Cond(Term::Select(flag, {}, Type::Bool1()).widen(),
                 {Mut(Term::Select(chosen, {}, triplePtr), Expr::Alias(Term::Select(lhs, {}, triplePtr).widen()).widen()).widen()},
                 {Mut(Term::Select(chosen, {}, triplePtr), Expr::Alias(Term::Select(rhs, {}, triplePtr).widen()).widen()).widen()})
                .widen(),
            Var(Named("a", Type::IntS32()),
                Expr::Alias(Term::Select(chosen, {PathStep::Field("a").widen()}, Type::IntS32()).widen()).widen(), false)
                .widen(),
            Var(Named("c", Type::IntS32()),
                Expr::Alias(Term::Select(chosen, {PathStep::Field("c").widen()}, Type::IntS32()).widen()).widen(), false)
                .widen(),
            Mut(Term::Select(out, {PathStep::Field("a").widen()}, Type::IntS32()),
                Expr::Alias(Term::Select(Named("a", Type::IntS32()), {}, Type::IntS32()).widen()).widen())
                .widen(),
            Mut(Term::Select(out, {PathStep::Field("c").widen()}, Type::IntS32()),
                Expr::Alias(Term::Select(Named("c", Type::IntS32()), {}, Type::IntS32()).widen()).widen())
                .widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {tripleDef}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(eventDataOf(compiled, "llvm_to_spirv_ir"), !Catch::Matchers::ContainsSubstring("phi ptr"));
}

TEST_CASE("Vulkan binds a by-value struct argument as a storage buffer in argument order", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym cfgSym({"Cfg"});
  const auto cfg = Type::Struct(cfgSym, {}).widen();
  const StructDef cfgDef(cfgSym, {}, {Named("scale", Type::IntS32()), Named("data", Type::Ptr(Type::IntS32(), TypeSpace::Global()))}, {},
                         false);
  const auto i32Ptr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named functor("functor", cfg), out("out", i32Ptr), copy("copy", cfg);
  const Function entry = mkFn("kernel", {Arg(functor, {}), Arg(out, {})}, Type::Unit0(),
                              {Var(copy, Expr::Alias(Term::Select(functor, {}, cfg).widen()).widen(), true).widen(),
                               Update(Term::Select(out, {}, i32Ptr), Term::IntS64Const(0).widen(),
                                      Term::Select(copy, {PathStep::Field("scale").widen()}, Type::IntS32()).widen())
                                   .widen(),
                               ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {cfgDef}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  const auto ir = eventDataOf(compiled, "llvm_to_spirv_ir");
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("i32 0, i32 1, i32 1, i32 0, ptr @.out"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("_scalars"));
}

TEST_CASE("Vulkan takes the address of a scalar argument", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto i64 = Type::IntS64().widen();
  const auto i64Ptr = Type::Ptr(i64, TypeSpace::Private()).widen();
  const auto outPtr = Type::Ptr(i64, TypeSpace::Global()).widen();
  const Named out("out", outPtr), bound("bound", i64), limit("limit", i64), boundRef("boundRef", i64Ptr), limitRef("limitRef", i64Ptr),
      less("less", Type::Bool1()), chosen("chosen", i64);
  const auto refTo = [&](const Named &n) {
    return Expr::RefTo(Term::Select(n, {}, i64).widen(), {}, i64, TypeSpace::Private(), Region::Opaque()).widen();
  };
  const auto load = [&](const Named &n) {
    return Expr::Index(Term::Select(n, {}, i64Ptr).widen(), Term::IntS64Const(0).widen(), i64).widen();
  };
  const Function entry = mkFn(
      "kernel", {Arg(out, {}), Arg(bound, {}), Arg(limit, {})}, Type::Unit0(),
      {Var(boundRef, refTo(bound), false).widen(), Var(limitRef, refTo(limit), false).widen(),
       Var(chosen, std::optional<Expr::Any>{}, true).widen(),
       Var(less, Expr::IntrOp(Intr::LogicLt(Term::Select(bound, {}, i64).widen(), Term::Select(limit, {}, i64).widen())).widen(), false)
           .widen(),
       Cond(Term::Select(less, {}, Type::Bool1()).widen(), {Mut(Term::Select(chosen, {}, i64), load(boundRef)).widen()},
            {Mut(Term::Select(chosen, {}, i64), load(limitRef)).widen()})
           .widen(),
       Update(Term::Select(out, {}, outPtr), Term::IntS64Const(0).widen(), Term::Select(chosen, {}, i64).widen()).widen(), ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, "", "ArenaView;RegionRespace"}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
}

TEST_CASE("SPIR-V kernel feature levels choose between concrete and generic address spaces", "[backend][spirv]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto i32Ptr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named out("out", i32Ptr), alias("alias", i32Ptr);
  const Function entry = mkFn("kernel", {Arg(out, {})}, Type::Unit0(),
                              {Var(alias, Expr::Alias(selectNamed(out)).widen(), false).widen(),
                               Update(selectNamed(alias), Term::IntS64Const(0).widen(), Term::IntS32Const(7).widen()).widen(), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compileAt = [&](const std::string &level) {
    return polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), {Target::Object_LLVM_SPIRV64_Kernel, level},
                                         OptLevel::O0);
  };
  for (const auto &level : {"", "1_1"}) {
    INFO(level);
    const auto compiled = compileAt(level);
    INFO(repr(compiled));
    REQUIRE(compiled.binary);
    CHECK_THAT(llvmIrOf(compiled), !Catch::Matchers::ContainsSubstring("addrspace(4)"));
    CHECK_FALSE(compiled.features ^ contains(std::string("generic_address_space")));
    CHECK_FALSE(compiled.features ^ contains(std::string("1_1")));
  }
  const auto generic = compileAt("2_0");
  INFO(repr(generic));
  REQUIRE(generic.binary);
  CHECK_THAT(llvmIrOf(generic), Catch::Matchers::ContainsSubstring("addrspace(4)"));
  CHECK(generic.features ^ contains(std::string("generic_address_space")));
  CHECK(generic.features ^ contains(std::string("work_group_collectives")));
  CHECK_FALSE(generic.features ^ contains(std::string("2_0")));
}

TEST_CASE("SPIR-V records where the arena views start among the bound arguments", "[backend][spirv]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto i32Ptr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named out("out", i32Ptr);
  const auto views = std::vector<Type::Any>{Type::IntS8(),   Type::IntS16(),  Type::IntS32(), Type::IntS64(),
                                            Type::Float32(), Type::Float64(), Type::Float16()}
                     ^ zip_with_index() ^ map([](const auto &tpe, const auto index) {
                         return Named(fmt::format("#av{}", index), Type::Ptr(tpe, TypeSpace::Global()).widen());
                       });
  const auto args = std::vector{Arg(out, {})} ^ concat(views ^ map([](const auto &view) { return Arg(view, {}); }));
  const Function entry =
      mkFn("kernel", args, Type::Unit0(),
           {Update(Term::Select(views[2], {}, i32Ptr), Term::IntS64Const(0).widen(), Term::IntS32Const(7).widen()).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  for (const auto target : {Target::Object_LLVM_SPIRV64_Kernel, Target::Object_LLVM_SPIRV_GLCompute}) {
    const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), {target, ""}, OptLevel::O0);
    INFO(repr(compiled));
    REQUIRE(compiled.binary);
    const std::string spv(compiled.binary->begin(), compiled.binary->end());
    CHECK_THAT(spv, Catch::Matchers::ContainsSubstring("polyregion.arena-view-start=1"));
  }
}

TEST_CASE("Vulkan folds a null check of a buffer pointer", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym pairSym({"Pair"});
  const auto pair = Type::Struct(pairSym, {}).widen();
  const StructDef pairDef(pairSym, {}, {Named("a", Type::IntS32()), Named("b", Type::IntS64())}, {}, false);
  const auto pairPtr = Type::Ptr(pair, TypeSpace::Global()).widen();
  const Named out("out", pairPtr), chosen("chosen", pairPtr), present("present", Type::Bool1());
  const Function entry = mkFn(
      "kernel", {Arg(out, {})}, Type::Unit0(),
      {Var(chosen, std::optional<Expr::Any>{}, true).widen(),
       Var(present,
           Expr::IntrOp(Intr::LogicNeq(Term::Select(out, {}, pairPtr).widen(),
                                       Term::NullPtrConst(pair, TypeSpace::Global(), Region::Opaque()).widen()))
               .widen(),
           false)
           .widen(),
       Cond(Term::Select(present, {}, Type::Bool1()).widen(),
            {Mut(Term::Select(chosen, {}, pairPtr), Expr::Alias(Term::Select(out, {}, pairPtr).widen()).widen()).widen()},
            {Mut(Term::Select(chosen, {}, pairPtr),
                 Expr::Alias(Term::NullPtrConst(pair, TypeSpace::Global(), Region::Opaque()).widen()).widen())
                 .widen()})
           .widen(),
       Mut(Term::Select(chosen, {PathStep::Field("b").widen()}, Type::IntS64()), Expr::Alias(Term::IntS64Const(9).widen()).widen()).widen(),
       Mut(Term::Select(chosen, {PathStep::Field("a").widen()}, Type::IntS32()), Expr::Alias(Term::IntS32Const(7).widen()).widen()).widen(),
       ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {pairDef}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
}

TEST_CASE("Vulkan lowers atomic compare-exchange on a buffer", "[backend][vulkan][atomic]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto u32Ptr = Type::Ptr(Type::IntU32(), TypeSpace::Global()).widen();
  const Named counter("counter", u32Ptr), observed("observed", Type::IntU32());
  const Function entry =
      mkFn("kernel", {Arg(counter, {})}, Type::Unit0(),
           {Var(observed,
                Expr::SpecOp(Spec::GpuAtomicCAS(selectNamed(counter), Term::IntU32Const(0).widen(), Term::IntU32Const(1).widen(),
                                                MemScope::Device(), MemOrder::Relaxed(), Type::IntU32()))
                    .widen(),
                false)
                .widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
}

TEST_CASE("Vulkan lowers subgroup barriers to workgroup barriers", "[backend][subgroup][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {Var(Named("sync", Type::Unit0()), Expr::SpecOp(Spec::GpuSubgroupBarrier(Term::IntU32Const(0xFFFFFFFFu))).widen(), false).widen(),
       ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("@_Z22__spirv_ControlBarrierjjj(i32 2, i32 2, i32 264)"));
}

TEST_CASE("Vulkan uses byte-backed workgroup booleans", "[backend][subgroup][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto scratchTpe = Type::Arr(Type::Bool1(), 32, TypeSpace::Local());
  const Named scratch("scratch", scratchTpe), loaded("loaded", Type::Bool1());
  const Function entry =
      mkFn("kernel", {}, Type::Unit0(),
           {Var(scratch, std::optional<Expr::Any>{}, true).widen(),
            Update(selectNamed(scratch), Term::IntU32Const(0).widen(), Term::Bool1Const(true).widen()).widen(),
            Var(loaded, Expr::Index(selectNamed(scratch), Term::IntU32Const(0).widen(), Type::Bool1()).widen(), false).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("@scratch_wg = internal addrspace(3) global [32 x i8]"));
  CHECK_THAT(llvmIrOf(compiled), !Catch::Matchers::ContainsSubstring("alloca [32 x i8]"));
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("load i8"));
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("store i8"));
}

TEST_CASE("Vulkan zeroes Boolean struct fields through their byte storage", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym flagName({"Flag"});
  const auto flagTpe = Type::Struct(flagName, {}).widen();
  const StructDef flag(flagName, {}, {Named("set", Type::Bool1())}, {}, false);
  const Named value("value", flagTpe);
  const Function entry = mkFn("kernel", {}, Type::Unit0(), {Var(value, std::optional<Expr::Any>{}, true).widen(), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);

  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  polyregion::compiler::Options opts{Target::Object_LLVM_SPIRV_GLCompute, ""};
  opts.pipelineSpec = "StructuredExit";
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {flag}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("store i8 0"));
  CHECK_THAT(llvmIrOf(compiled), !Catch::Matchers::ContainsSubstring("store %Flag zeroinitializer"));
}

TEST_CASE("Vulkan consistently accesses live Boolean struct fields through byte storage", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym flagName({"Flag"});
  const auto flagTpe = Type::Struct(flagName, {}).widen();
  const StructDef flag(flagName, {}, {Named("set", Type::Bool1())}, {}, false);
  const Named value("value", flagTpe), loaded("loaded", Type::Bool1()), output("output", Type::Ptr(Type::Bool1(), TypeSpace::Global()));
  const Term::Select field(value, {PathStep::Field("set").widen()}, Type::Bool1());
  const Function entry =
      mkFn("kernel", {Arg(output, {})}, Type::Unit0(),
           {Var(value, std::optional<Expr::Any>{}, true).widen(), Mut(field, Expr::Alias(Term::Bool1Const(true).widen()).widen()).widen(),
            Var(loaded, Expr::Alias(field.widen()).widen(), false).widen(),
            Update(selectNamed(output), Term::IntU32Const(0).widen(), selectNamed(loaded)).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);

  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {flag}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("store i8 1"));
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("load i8"));
}

TEST_CASE("Vulkan retains multidimensional workgroup-array strides", "[backend][subgroup][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto rowTpe = Type::Arr(Type::IntU32(), 8, TypeSpace::Local());
  const auto scratchTpe = Type::Arr(rowTpe, 4, TypeSpace::Local());
  const Named scratch("scratch", scratchTpe), loaded("loaded", Type::IntU32());
  const Term::Select row(scratch, {PathStep::IndexDyn(Term::IntU32Const(2).widen()).widen()}, rowTpe);
  const Function entry = mkFn("kernel", {}, Type::Unit0(),
                              {Var(scratch, std::optional<Expr::Any>{}, true).widen(),
                               Update(row, Term::IntU32Const(3).widen(), Term::IntU32Const(42).widen()).widen(),
                               Var(loaded, Expr::Index(row, Term::IntU32Const(3).widen(), Type::IntU32()).widen(), false).widen(), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O3);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("@scratch_wg = internal addrspace(3) global [32 x i32]"));
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("i64 19"));
}

TEST_CASE("Vulkan retains multidimensional private-array strides", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto rowTpe = Type::Arr(Type::IntU32(), 8, TypeSpace::Private());
  const auto scratchTpe = Type::Arr(rowTpe, 4, TypeSpace::Private());
  const Named scratch("scratch", scratchTpe), loaded("loaded", Type::IntU32());
  const Term::Select row(scratch, {PathStep::IndexDyn(Term::IntU32Const(2).widen()).widen()}, rowTpe);
  const Function entry = mkFn("kernel", {}, Type::Unit0(),
                              {Var(scratch, std::optional<Expr::Any>{}, true).widen(),
                               Update(row, Term::IntU32Const(3).widen(), Term::IntU32Const(42).widen()).widen(),
                               Var(loaded, Expr::Index(row, Term::IntU32Const(3).widen(), Type::IntU32()).widen(), false).widen(), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV_GLCompute, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("alloca [32 x i32]"));
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("i64 19"));
}

TEST_CASE("LLVM GPU targets lower subgroup votes", "[backend][subgroup]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto mask = Term::IntU32Const(-1).widen();
  const auto predicate = Term::Bool1Const(true).widen();
  const Function entry = mkFn("kernel", {}, Type::Unit0(),
                              {Var(Named("ballot", Type::IntU32()), Expr::SpecOp(Spec::GpuBallot(mask, predicate)).widen(), false).widen(),
                               Var(Named("any", Type::Bool1()), Expr::SpecOp(Spec::GpuVoteAny(mask, predicate)).widen(), false).widen(),
                               Var(Named("all", Type::Bool1()), Expr::SpecOp(Spec::GpuVoteAll(mask, predicate)).widen(), false).widen(),
                               Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});

  for (const auto &[target, arch] : std::vector<std::pair<Target, std::string>>{
           {Target::Object_LLVM_NVPTX64, "sm_35"},
           {Target::Object_LLVM_AMDGCN, "gfx906"},
           {Target::Object_LLVM_SPIRV_GLCompute, ""},
       }) {
    INFO(arch);
    auto compiled = polyregion::compiler::compile(program, {target, arch}, OptLevel::O0);
    CHECK(compiled.messages == "");
    CHECK(compiled.binary != std::nullopt);
  }
}

TEST_CASE("LLVM GPU targets lower subgroup votes on integer predicates", "[backend][subgroup]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto mask = Term::IntU32Const(-1).widen();
  const Named flag("flag", Type::IntS32());
  const auto predicate = Term::Select(flag, {}, Type::IntS32()).widen();
  const Function entry = mkFn("kernel", {Arg(flag, {})}, Type::Unit0(),
                              {Var(Named("ballot", Type::IntU32()), Expr::SpecOp(Spec::GpuBallot(mask, predicate)).widen(), false).widen(),
                               Var(Named("any", Type::Bool1()), Expr::SpecOp(Spec::GpuVoteAny(mask, predicate)).widen(), false).widen(),
                               Var(Named("all", Type::Bool1()), Expr::SpecOp(Spec::GpuVoteAll(mask, predicate)).widen(), false).widen(),
                               Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});

  for (const auto &[target, arch] : std::vector<std::pair<Target, std::string>>{
           {Target::Object_LLVM_NVPTX64, "sm_35"},
           {Target::Object_LLVM_AMDGCN, "gfx906"},
           {Target::Object_LLVM_AMDGCN, "gfx1036"},
       }) {
    INFO(arch);
    auto compiled = polyregion::compiler::compile(program, {target, arch}, OptLevel::O0);
    CHECK(compiled.messages == "");
    CHECK(compiled.binary != std::nullopt);
  }
}

TEST_CASE("NVPTX reconverges lanes that leave a loop before a subgroup collective", "[backend][subgroup]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto i32 = Type::IntS32().widen();
  const auto flagPtr = Type::Ptr(i32, TypeSpace::Global()).widen();
  const Named flags("flags", flagPtr), flag("flag", i32), spinning("spinning", Type::Bool1()), votes("votes", Type::IntU32());
  const auto load = Expr::SpecOp(Spec::GpuVolatileLoad(Term::Select(flags, {}, flagPtr), i32)).widen();
  const auto program = [&](const std::vector<Stmt::Any> &body) {
    const Function entry = mkFn(
        "kernel", {Arg(flags, {})}, Type::Unit0(),
        {Var(flag, load, true).widen(),
         Var(spinning, Expr::IntrOp(Intr::LogicEq(selectNamed(flag), Term::IntS32Const(0).widen())).widen(), true).widen(),
         While(selectNamed(spinning), body).widen(),
         Var(votes, Expr::SpecOp(Spec::GpuBallot(Term::IntU32Const(0xffffffffu).widen(), selectNamed(spinning))).widen(), false).widen(),
         ret()},
        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    return Program(entry, {}, {}, PassPhase::Initial(), {});
  };
  const std::vector<Stmt::Any> spin{
      Mut(Term::Select(flag, {}, i32), load).widen(),
      Mut(Term::Select(spinning, {}, Type::Bool1()), Expr::IntrOp(Intr::LogicEq(selectNamed(flag), Term::IntS32Const(0).widen())).widen())
          .widen()};
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto spinning_ = polyregion::compiler::compile(program(spin), {Target::Object_LLVM_NVPTX64, "sm_70"}, OptLevel::O0);
  INFO(repr(spinning_));
  REQUIRE(spinning_.binary);
  CHECK_THAT(llvmIrOf(spinning_), Catch::Matchers::ContainsSubstring("llvm.nvvm.bar.warp.sync"));

  auto returning = spin;
  returning.emplace_back(ret());
  const auto leaving = polyregion::compiler::compile(program(returning), {Target::Object_LLVM_NVPTX64, "sm_70"}, OptLevel::O0);
  INFO(repr(leaving));
  REQUIRE(leaving.binary);
  CHECK_THAT(llvmIrOf(leaving), !Catch::Matchers::ContainsSubstring("llvm.nvvm.bar.warp.sync"));
}

TEST_CASE("an entry's by-value struct argument is private to each work-item", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym rangeSym({"Range"});
  const auto range = Type::Struct(rangeSym, {}).widen();
  const StructDef rangeDef(rangeSym, {}, {Named("begin", Type::IntS32()), Named("end", Type::IntS32())}, {}, false);
  const Named share("share", range);
  const Function entry =
      mkFn("kernel", {Arg(share, {})}, Type::Unit0(),
           {Mut(Term::Select(share, {PathStep::Field("begin").widen()}, Type::IntS32()), Expr::Alias(Term::IntS32Const(1).widen()).widen())
                .widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  for (const auto &[target, arch] : std::vector<std::pair<Target, std::string>>{
           {Target::Object_LLVM_NVPTX64, "sm_70"},
           {Target::Object_LLVM_AMDGCN, "gfx1036"},
       }) {
    INFO(arch);
    const auto compiled =
        polyregion::compiler::compile(Program(entry, {}, {rangeDef}, PassPhase::Initial(), {}), {target, arch}, OptLevel::O0);
    INFO(repr(compiled));
    REQUIRE(compiled.binary);
    CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("llvm.memcpy"));
  }
}

TEST_CASE("an entry's struct capture stays the launch's shared object", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym counterSym({"Counter"});
  const auto counter = Type::Struct(counterSym, {}).widen();
  const StructDef counterDef(counterSym, {}, {Named("value", Type::IntS32())}, {}, false);
  const Named captured("captured", counter);
  const Function entry(
      FunctionDecl(Sym({"kernel"}), {}, std::optional<Arg>{}, {}, {}, {Arg(captured, {})}, Type::Unit0(), FunctionAffinity::Offload()),
      {Mut(Term::Select(captured, {PathStep::Field("value").widen()}, Type::IntS32()), Expr::Alias(Term::IntS32Const(1).widen()).widen())
           .widen(),
       ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {counterDef}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_NVPTX64, "sm_70"}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), !Catch::Matchers::ContainsSubstring("llvm.memcpy"));
}

TEST_CASE("OpenCL C binds a by-value struct argument through its mirrored buffer", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym viewSym({"View"});
  const auto view = Type::Struct(viewSym, {}).widen();
  const auto i32Ptr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const StructDef viewDef(viewSym, {}, {Named("data", i32Ptr), Named("size", Type::IntS32())}, {}, false);
  const Named functor("functor", view), out("out", i32Ptr);
  const Function entry = mkFn("kernel", {Arg(functor, {}), Arg(out, {})}, Type::Unit0(),
                              {Update(Term::Select(out, {}, i32Ptr), Term::IntS64Const(0).widen(),
                                      Term::Select(functor, {PathStep::Field("size").widen()}, Type::IntS32()).widen())
                                   .widen(),
                               ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {viewDef}, PassPhase::Initial(), {}),
                                                      {Target::Source_C_OpenCL1_1, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  const std::string source(compiled.binary->begin(), compiled.binary->end());
  INFO(source);
  CHECK(source ^ contains_slice("_polyregion_arg_base_0"));
  CHECK(source ^ contains_slice("_polyregion_arg_byte_offset_0"));
}

TEST_CASE("C source erases function reference struct members", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym agentSym({"Agent"});
  const auto agent = Type::Struct(agentSym, {}).widen();
  const auto compare = Type::FnRef(Sym({"less"})).widen();
  const StructDef agentDef(
      agentSym, {},
      {Named("compare", compare), Named("compareRef", Type::Ptr(compare, TypeSpace::Private())), Named("count", Type::IntS32())}, {},
      false);
  const auto i32Ptr = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named state("state", agent), out("out", i32Ptr);
  const Function entry =
      mkFn("kernel", {Arg(out, {})}, Type::Unit0(),
           {Var(state, std::optional<Expr::Any>{}, true).widen(),
            Mut(Term::Select(state, {PathStep::Field("count").widen()}, Type::IntS32()), Expr::Alias(Term::IntS32Const(3).widen()).widen())
                .widen(),
            Update(Term::Select(out, {}, i32Ptr), Term::IntS64Const(0).widen(),
                   Term::Select(state, {PathStep::Field("count").widen()}, Type::IntS32()).widen())
                .widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  for (const auto target : {Target::Source_C_OpenCL1_1, Target::Source_C_Metal1_0, Target::Source_C_C11}) {
    INFO(static_cast<int>(target));
    const auto compiled =
        polyregion::compiler::compile(Program(entry, {}, {agentDef}, PassPhase::Initial(), {}), {target, ""}, OptLevel::O0);
    INFO(repr(compiled));
    REQUIRE(compiled.binary);
  }
}

TEST_CASE("SPIR-V OpenCL lowers full-mask subgroup votes natively", "[backend][subgroup][spirv]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto mask = Term::IntU32Const(-1).widen();
  const auto predicate = Term::Bool1Const(true).widen();
  const Function entry =
      mkFn("kernel", {}, Type::Unit0(),
           {Var(Named("any", Type::Bool1()), Expr::SpecOp(Spec::GpuVoteAny(mask, predicate)).widen(), false).widen(),
            Var(Named("all", Type::Bool1()), Expr::SpecOp(Spec::GpuVoteAll(mask, predicate)).widen(), false).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_SPIRV64_Kernel, ""}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("sub_group_any"));
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("sub_group_all"));
}

TEST_CASE("NVPTX subgroup barriers support legacy and synchronised warps", "[backend][subgroup]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {Var(Named("barrier", Type::Unit0()), Expr::SpecOp(Spec::GpuSubgroupBarrier(Term::IntU32Const(-1).widen())).widen(), false).widen(),
       ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));

  const auto legacy = polyregion::compiler::compile(program, {Target::Object_LLVM_NVPTX64, "sm_35"}, OptLevel::O0);
  REQUIRE(legacy.binary);
  CHECK_THAT(llvmIrOf(legacy), Catch::Matchers::ContainsSubstring("llvm.nvvm.membar.cta"));
  CHECK_THAT(llvmIrOf(legacy), !Catch::Matchers::ContainsSubstring("llvm.nvvm.bar.warp.sync"));

  const auto synchronised = polyregion::compiler::compile(program, {Target::Object_LLVM_NVPTX64, "sm_70"}, OptLevel::O0);
  REQUIRE(synchronised.binary);
  CHECK_THAT(llvmIrOf(synchronised), Catch::Matchers::ContainsSubstring("llvm.nvvm.bar.warp.sync"));

  const Function maskedEntry =
      mkFn("masked_kernel", {}, Type::Unit0(),
           {Var(Named("barrier", Type::Unit0()), Expr::SpecOp(Spec::GpuSubgroupBarrier(Term::IntU32Const(0xFFFF).widen())).widen(), false)
                .widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program maskedProgram(maskedEntry, {}, {}, PassPhase::Initial(), {});
  CHECK_THROWS_WITH(polyregion::compiler::compile(maskedProgram, {Target::Object_LLVM_NVPTX64, "sm_35"}, OptLevel::O0),
                    Catch::Matchers::ContainsSubstring("Masked subgroup barriers require sm_70 or newer"));
  const auto maskedSynchronised = polyregion::compiler::compile(maskedProgram, {Target::Object_LLVM_NVPTX64, "sm_70"}, OptLevel::O0);
  REQUIRE(maskedSynchronised.binary);
  CHECK_THAT(llvmIrOf(maskedSynchronised), Catch::Matchers::ContainsSubstring("i32 65535"));
  CHECK_THROWS_WITH(polyregion::compiler::compile(maskedProgram, {Target::Object_LLVM_AMDGCN, "gfx906"}, OptLevel::O0),
                    Catch::Matchers::ContainsSubstring("Masked subgroup barriers are unsupported for AMDGPU"));
  CHECK_THROWS_WITH(polyregion::compiler::compile(maskedProgram, {Target::Object_LLVM_SPIRV64_Kernel, ""}, OptLevel::O0),
                    Catch::Matchers::ContainsSubstring("Masked subgroup barriers are unsupported for SPIRV-OpenCL"));
}

TEST_CASE("LLVM GPU shuffles pad narrow values without widening the result", "[backend][subgroup]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named value("value", Type::IntU8()), shuffled("shuffled", Type::IntU8());
  const Function entry =
      mkFn("kernel", {Arg(value, {})}, Type::Unit0(),
           {Var(shuffled,
                Expr::SpecOp(Spec::GpuShuffleDown(selectNamed(value).widen(), Term::IntU32Const(1).widen(), Term::IntU32Const(31).widen(),
                                                  Term::IntU32Const(-1).widen(), Type::IntU8()))
                    .widen(),
                false)
                .widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});

  for (const auto &[target, arch] : std::vector<std::pair<Target, std::string>>{
           {Target::Object_LLVM_NVPTX64, "sm_60"},
           {Target::Object_LLVM_AMDGCN, "gfx906"},
           {Target::Object_LLVM_SPIRV64_Kernel, ""},
           {Target::Object_LLVM_SPIRV_GLCompute, ""},
       }) {
    INFO(arch);
    const auto compiled = polyregion::compiler::compile(program, {target, arch}, OptLevel::O0);
    CHECK(compiled.messages == "");
    CHECK(compiled.binary != std::nullopt);
    if (target == Target::Object_LLVM_SPIRV64_Kernel && compiled.binary) {
      REQUIRE(compiled.binary->size() >= 2 * sizeof(uint32_t));
      uint32_t spirvVersion = 0;
      std::memcpy(&spirvVersion, compiled.binary->data() + sizeof(uint32_t), sizeof(uint32_t));
      CHECK(spirvVersion == 0x00010300u);
    }
  }
}

TEST_CASE("LLVM GPU shuffles honour lane masks and physical subgroup bounds", "[backend][subgroup]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named value("value", Type::IntU32()), mask("mask", Type::IntU32()), shuffled("shuffled", Type::IntU32()),
      shuffledUp("shuffledUp", Type::IntU32());
  const Function entry =
      mkFn("kernel", {Arg(value, {}), Arg(mask, {})}, Type::Unit0(),
           {Var(shuffled,
                Expr::SpecOp(Spec::GpuShuffleIdx(selectNamed(value).widen(), Term::IntU32Const(0).widen(), Term::IntU32Const(7).widen(),
                                                 selectNamed(mask).widen(), Type::IntU32()))
                    .widen(),
                false)
                .widen(),
            Var(shuffledUp,
                Expr::SpecOp(Spec::GpuShuffleUp(selectNamed(value).widen(), Term::IntU32Const(1).widen(), Term::IntU32Const(7).widen(),
                                                selectNamed(mask).widen(), Type::IntU32()))
                    .widen(),
                false)
                .widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));

  const auto amd = polyregion::compiler::compile(program, {Target::Object_LLVM_AMDGCN, "gfx906"}, OptLevel::O0);
  REQUIRE(amd.binary);
  CHECK_THAT(llvmIrOf(amd), Catch::Matchers::ContainsSubstring("icmp ult i32"));
  CHECK_THAT(llvmIrOf(amd), Catch::Matchers::ContainsSubstring("and i32"));
  CHECK_THAT(llvmIrOf(amd), Catch::Matchers::ContainsSubstring("llvm.amdgcn.wavefrontsize"));

  const auto spirv = polyregion::compiler::compile(program, {Target::Object_LLVM_SPIRV64_Kernel, ""}, OptLevel::O0);
  REQUIRE(spirv.binary);
  CHECK_THAT(llvmIrOf(spirv), Catch::Matchers::ContainsSubstring("get_sub_group_size"));
  CHECK_THAT(llvmIrOf(spirv), Catch::Matchers::ContainsSubstring("icmp ult i32"));

  const auto nvLegacy = polyregion::compiler::compile(program, {Target::Object_LLVM_NVPTX64, "sm_60"}, OptLevel::O0);
  REQUIRE(nvLegacy.binary);
  CHECK_THAT(llvmIrOf(nvLegacy), Catch::Matchers::ContainsSubstring("vote.ballot.b32"));
  CHECK_THAT(llvmIrOf(nvLegacy), !Catch::Matchers::ContainsSubstring("vote.sync.ballot.b32"));
  CHECK_THAT(llvmIrOf(nvLegacy), !Catch::Matchers::ContainsSubstring("activemask.b32"));
  CHECK_THAT(llvmIrOf(nvLegacy), Catch::Matchers::ContainsSubstring("llvm.nvvm.shfl.idx.i32"));
  CHECK_THAT(llvmIrOf(nvLegacy), Catch::Matchers::ContainsSubstring("llvm.nvvm.shfl.up.i32"));
  CHECK_THAT(llvmIrOf(nvLegacy), Catch::Matchers::ContainsSubstring("i32 6151"));
  CHECK_THAT(llvmIrOf(nvLegacy), Catch::Matchers::ContainsSubstring("i32 6144"));

  const auto nvSync = polyregion::compiler::compile(program, {Target::Object_LLVM_NVPTX64, "sm_70"}, OptLevel::O0);
  REQUIRE(nvSync.binary);
  CHECK_THAT(llvmIrOf(nvSync), Catch::Matchers::ContainsSubstring("llvm.nvvm.shfl.sync.idx.i32"));
  CHECK_THAT(llvmIrOf(nvSync), Catch::Matchers::ContainsSubstring("llvm.nvvm.shfl.sync.up.i32"));
  CHECK_THAT(llvmIrOf(nvSync), Catch::Matchers::ContainsSubstring("activemask.b32"));
  CHECK_THAT(llvmIrOf(nvSync), Catch::Matchers::ContainsSubstring("i32 6151"));
  CHECK_THAT(llvmIrOf(nvSync), Catch::Matchers::ContainsSubstring("i32 6144"));
}

TEST_CASE("AMDGPU fences remain non-blocking memory fences", "[backend][volatile]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Function entry = mkFn("kernel", {}, Type::Unit0(),
                              {Var(Named("global", Type::Unit0()), Expr::SpecOp(Spec::GpuFenceGlobal()).widen(), false).widen(),
                               Var(Named("local", Type::Unit0()), Expr::SpecOp(Spec::GpuFenceLocal()).widen(), false).widen(),
                               Var(Named("all", Type::Unit0()), Expr::SpecOp(Spec::GpuFenceAll()).widen(), false).widen(), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled =
      polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), {Target::Object_LLVM_AMDGCN, "gfx906"}, OptLevel::O0);
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("fence syncscope(\"agent\") seq_cst"));
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("fence syncscope(\"workgroup\") seq_cst"));
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("fence seq_cst"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("llvm.amdgcn.s.barrier"));
}

TEST_CASE("AMDGPU isolates vendor reuse unions and clamps the affected optimisation", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym discontinuityName({"rocprim_block_discontinuity"});
  const auto discontinuityType = Type::Struct(discontinuityName, {}).widen();
  const StructDef discontinuity(discontinuityName, {}, {Named("tail", Type::IntU32())}, {}, false);
  const Sym reuseName({"rocprim_partition_kernel_impl_storage"});
  const auto reuseType = Type::Struct(reuseName, {}).widen();
  const StructDef reuse(reuseName, {}, {Named("exchange", Type::IntU32()), Named("flags", discontinuityType)}, {}, true);
  const auto localStorage = Type::Arr(reuseType, 1, TypeSpace::Local()).widen();
  const Named storage("storage", localStorage), temporary("temporary", Type::IntS32());
  const Function entry = mkFn("kernel", {}, Type::Unit0(),
                              {Var(storage, std::optional<Expr::Any>{}, true).widen(),
                               Var(temporary, Expr::Alias(Term::IntS32Const(1).widen()).widen(), false).widen(), ret()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  polyregion::backend::LLVMBackend backend({.target = polyregion::backend::LLVMBackend::Target::AMDGCN, .arch = "gfx906"});
  const auto compiled = backend.compileProgram(Program(entry, {}, {discontinuity, reuse}, PassPhase::Initial(), {}), OptLevel::O3);
  REQUIRE(compiled.binary);
  const auto layout = compiled.layouts ^ find_cref([&](const auto &x) { return x.name == fqcn(reuseName); });
  REQUIRE(layout);
  REQUIRE(layout->get().members.size() == 2);
  CHECK(layout->get().members[0].offsetInBytes == 0);
  CHECK(layout->get().members[1].offsetInBytes > 0);
  CHECK_THAT(eventDataOf(compiled, "llvm_to_obj_opt"), Catch::Matchers::ContainsSubstring("alloca i32"));
}

TEST_CASE("NVPTX compaction workaround matches only canonical CCCL agent owners", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named temporary("temporary", Type::IntS32());
  const auto agent = [&](const std::string &name) {
    return mkFn(name, {}, Type::Unit0(), {Var(temporary, Expr::Alias(Term::IntS32Const(1).widen()).widen(), true).widen(), ret()},
                FunctionVisibility::Internal());
  };
  const auto entry = mkFn("kernel", {}, Type::Unit0(), {ret()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  polyregion::backend::LLVMBackend backend({.target = polyregion::backend::LLVMBackend::Target::NVPTX64, .arch = "sm_70"});

  const auto canonical = backend.compileProgram(
      Program(entry, {agent("thrust::cuda_cub::__copy_if::CopyIfAgent<int>::run")}, {}, PassPhase::Initial(), {}), OptLevel::O3);
  REQUIRE(canonical.binary);
  CHECK(eventDataOf(canonical, "llvm_to_obj_opt") ^ contains_slice("alloca i32"));

  const auto nearMiss = backend.compileProgram(
      Program(entry, {agent("my_thrust::cuda_cub::__copy_if::CopyIfAgentDiagnostic")}, {}, PassPhase::Initial(), {}), OptLevel::O3);
  REQUIRE(nearMiss.binary);
  CHECK_FALSE(eventDataOf(nearMiss, "llvm_to_obj_opt") ^ contains_slice("alloca i32"));
}

TEST_CASE("LLVM GPU kernels accept stateless callable parameters", "[backend][callable]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named callable("callable", Type::FnRef(Sym({"predicate"})));
  const Function entry =
      mkFn("kernel", {Arg(callable, {})}, Type::Unit0(), {Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});

  for (const auto &[target, arch] : std::vector<std::pair<Target, std::string>>{
           {Target::Object_LLVM_NVPTX64, "sm_60"},
           {Target::Object_LLVM_AMDGCN, "gfx906"},
       }) {
    INFO(arch);
    const auto compiled = polyregion::compiler::compile(program, {target, arch}, OptLevel::O0);
    CHECK(compiled.messages == "");
    CHECK(compiled.binary != std::nullopt);
  }
}

TEST_CASE("LLVM forwards stateless callable parameters", "[backend][callable]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto callableType = Type::FnRef(Sym({"predicate"})).widen();
  const Named callable("callable", callableType);
  const Function sink = mkFn("sink", {Arg(callable, {})}, Type::Unit0(), {ret()}, FunctionVisibility::Internal());
  const Function forward = mkFn("forward", {Arg(callable, {})}, Type::Unit0(),
                                {ret(Expr::Invoke(Type::FnRef(sink.decl.name), {}, {}, {selectNamed(callable)}, Type::Unit0()).widen())},
                                FunctionVisibility::Internal());
  const Function entry =
      mkFn("entry", {}, Type::Unit0(),
           {ret(Expr::Invoke(Type::FnRef(forward.decl.name), {}, {}, {Term::Poison(callableType)}, Type::Unit0()).widen())},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {forward, sink}, {}, PassPhase::Initial(), {});

  const auto compiled = polyregion::compiler::compile(program, {Target::Object_LLVM_HOST, "native"}, OptLevel::O0);
  CHECK(compiled.messages == "");
  CHECK(compiled.binary != std::nullopt);
}

TEST_CASE("C source drops stateless callable parameters", "[backend][callable]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto callableType = Type::FnRef(Sym({"predicate"})).widen();
  const Named callable("callable", callableType);
  const Function sink = mkFn("sink", {Arg(callable, {})}, Type::Unit0(), {ret()}, FunctionVisibility::Internal());
  const Function forward = mkFn("forward", {Arg(callable, {})}, Type::Unit0(),
                                {ret(Expr::Invoke(Type::FnRef(sink.decl.name), {}, {}, {selectNamed(callable)}, Type::Unit0()).widen())},
                                FunctionVisibility::Internal());
  const Function entry =
      mkFn("entry", {}, Type::Unit0(),
           {ret(Expr::Invoke(Type::FnRef(forward.decl.name), {}, {}, {Term::Poison(callableType)}, Type::Unit0()).widen())},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {forward, sink}, {}, PassPhase::Initial(), {});

  for (const auto target : {Target::Source_C_OpenCL1_1, Target::Source_C_Metal1_0, Target::Source_C_C11}) {
    INFO(static_cast<int>(target));
    const auto compiled = polyregion::compiler::compile(program, {target, ""}, OptLevel::O0);
    INFO(repr(compiled));
    CHECK(compiled.binary != std::nullopt);
  }
}

TEST_CASE("LLVM evaluates Unit0 return expressions", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Function entry = mkFn("entry", {}, Type::Unit0(), {ret(Expr::ForeignCall("unit_effect", {}, Type::Unit0()).widen())},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled =
      polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), {Target::Object_LLVM_HOST, "native"}, OptLevel::O0);
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("call void @unit_effect"));
}

TEST_CASE("LLVM internal functions do not shadow foreign symbols", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named bytes("bytes", Type::IntU64());
  const auto ptrType = Type::Ptr(Type::Unit0(), TypeSpace::Global()).widen();
  const Function wrapper = mkFn("malloc", {Arg(bytes, {})}, ptrType,
                                {ret(Expr::ForeignCall("malloc", {selectNamed(bytes)}, ptrType).widen())}, FunctionVisibility::Internal());
  const Function entry = mkFn("entry", {}, Type::Unit0(), {ret()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);

  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  polyregion::backend::details::CodeGen cg(llvmHostOptions(), "foreign_collision");
  const auto [error, ir] = cg.transform(Program(entry, {wrapper}, {}, PassPhase::Initial(), {}), {});
  REQUIRE_FALSE(error);
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("define internal ptr @polyregion_internal_malloc"));
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("call ptr @malloc"));
}

TEST_CASE("NVPTX accepts device malloc and free while other targets refuse them", "[backend][nvptx]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named bytes("bytes", Type::IntU64());
  const auto ptrTpe = Type::Ptr(Type::IntS8(), TypeSpace::Global());
  const Named ptr("ptr", ptrTpe);
  const Function kernel =
      mkFn("kernel", {Arg(bytes, {})}, Type::Unit0(),
           {Var(ptr, Expr::Alloc(Type::IntS8(), selectNamed(bytes).widen(), TypeSpace::Global(), Region::Opaque()).widen(), false).widen(),
            ret(Expr::ForeignCall("free", {selectNamed(ptr).widen()}, Type::Unit0()).widen())},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program p(kernel, {}, {}, PassPhase::Initial(), {});

  const auto nvptx = polyregion::compiler::compile(p, {Target::Object_LLVM_NVPTX64, "sm_89"}, OptLevel::O0);
  INFO(repr(nvptx));
  REQUIRE(nvptx.binary);
  const auto &ptx = eventDataOf(nvptx, "llvm_to_ptx");
  CHECK_THAT(ptx, Catch::Matchers::ContainsSubstring(".extern .func  (.param .b64 func_retval0) malloc"));
  CHECK_THAT(ptx, Catch::Matchers::ContainsSubstring(".extern .func free"));
  CHECK_THAT(ptx, !Catch::Matchers::ContainsSubstring("trap;"));
  CHECK_THAT(ptx, Catch::Matchers::ContainsSubstring("1129073729"));

  CHECK_THROWS_WITH(polyregion::compiler::compile(p, {Target::Object_LLVM_AMDGCN, "gfx1036"}, OptLevel::O0),
                    Catch::Matchers::ContainsSubstring("unresolved kernel-side symbols for amdgpu-amd-amdhsa")
                        && Catch::Matchers::ContainsSubstring("malloc") && Catch::Matchers::ContainsSubstring("free"));
  const Function foreign = mkFn("foreign", {Arg(bytes, {})}, Type::Unit0(),
                                {Var(ptr, Expr::ForeignCall("malloc", {selectNamed(bytes).widen()}, ptrTpe).widen(), false).widen(),
                                 ret(Expr::ForeignCall("free", {selectNamed(ptr).widen()}, Type::Unit0()).widen())},
                                FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  CHECK_THROWS_WITH(polyregion::compiler::compile(Program(foreign, {}, {}, PassPhase::Initial(), {}),
                                                  {Target::Object_LLVM_SPIRV64_Kernel, ""}, OptLevel::O0),
                    Catch::Matchers::ContainsSubstring("unresolved kernel-side symbols") && Catch::Matchers::ContainsSubstring("malloc")
                        && Catch::Matchers::ContainsSubstring("free"));
}

TEST_CASE("LLVM gives stored callable references addressable bytes", "[backend][callable]") {
  polyregion::compiler::initialise();
  const auto callableType = Type::FnRef(Sym({"predicate"})).widen();
  const auto boxType = Type::Struct(Sym({"CallableBox"}), {}).widen();
  const StructDef box(Sym({"CallableBox"}), {}, {Named("callable", callableType)}, {}, false);
  const StructDef iterator(Sym({"Iterator"}), {}, {Named("input", Type::Ptr(Type::IntU8(), TypeSpace::Global())), Named("op", boxType)}, {},
                           false);
  const auto layouts = polyregion::backend::LLVMBackend(llvmHostOptions()).resolveLayouts({box, iterator});
  const auto boxLayout = layouts ^ find_cref([](const auto &x) { return x.name == "CallableBox"; });
  const auto iteratorLayout = layouts ^ find_cref([](const auto &x) { return x.name == "Iterator"; });
  REQUIRE(boxLayout);
  REQUIRE(iteratorLayout);
  CHECK(boxLayout->get().sizeInBytes == 1);
  CHECK(boxLayout->get().members[0].sizeInBytes == 1);
  REQUIRE(iteratorLayout->get().members.size() == 2);
  const auto pointerBytes = iteratorLayout->get().members[0].sizeInBytes;
  CHECK(pointerBytes == sizeof(void *));
  CHECK(iteratorLayout->get().sizeInBytes == pointerBytes * 2);
  CHECK(iteratorLayout->get().members[1].offsetInBytes == pointerBytes);
}

TEST_CASE("LLVM stores no bytes for stateless callable fields", "[backend][callable]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto callableType = Type::FnRef(Sym({"predicate"})).widen();
  const auto boxSym = Sym({"CallableBox"});
  const auto boxType = Type::Struct(boxSym, {}).widen();
  const StructDef box(boxSym, {}, {Named("callable", callableType), Named("tail", Type::IntS32())}, {}, false);
  const Named count("count", Type::IntS32()), value("value", boxType), callable("callable", callableType);
  const Function predicate = mkFn("predicate", {}, Type::Unit0(), {ret()}, FunctionVisibility::Internal());
  const auto field = Term::Select(value, {PathStep::Field("callable").widen()}, callableType);
  const Function forward =
      mkFn("forward", {Arg(callable, {})}, Type::Unit0(),
           {Var(value, std::optional<Expr::Any>{}, true).widen(), Mut(field, Expr::Alias(selectNamed(callable)).widen()).widen(), ret()},
           FunctionVisibility::Internal());
  const Function entry = mkFn(
      "entry", {Arg(count, {})}, Type::IntS32(),
      {Var(value, std::optional<Expr::Any>{}, true).widen(), Mut(field, Expr::Alias(Term::Poison(callableType).widen()).widen()).widen(),
       Var(Named("forwarded", Type::Unit0()),
           Expr::Invoke(Type::FnRef(forward.decl.name), {}, {}, {Term::Poison(callableType)}, Type::Unit0()).widen(), false)
           .widen(),
       ret(selectNamed(count))},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled = polyregion::compiler::compile(Program(entry, {forward, predicate}, {box}, PassPhase::Initial(), {}),
                                                      {Target::Object_LLVM_HOST, "native"}, OptLevel::O0);
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("getelementptr"));
  CHECK_THAT(ir, !Catch::Matchers::ContainsSubstring("store ptr"));
}

TEST_CASE("LLVM stops emitting a function body after terminal branches", "[backend][control-flow]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Function entry = mkFn(
      "entry", {}, Type::IntS32(),
      {Stmt::Cond(Term::Bool1Const(true), {ret(Term::IntS32Const(1))}, {ret(Term::IntS32Const(2))}).widen(), ret(Term::IntS32Const(0))},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});

  const auto compiled = polyregion::compiler::compile(program, {Target::Object_LLVM_HOST, "native"}, OptLevel::O0);
  CHECK(compiled.messages == "");
  CHECK(compiled.binary != std::nullopt);
}

TEST_CASE("volatile access respects C source address spaces", "[backend][metal][volatile]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym recordName({"Record"});
  const auto record = Type::Struct(recordName, {}).widen();
  const StructDef recordDef(recordName, {}, {Named("value", Type::IntS32())}, {}, false);
  const auto makeProgram = [&](const TypeSpace::Any &space, const bool store, const Type::Any &tpe = Type::IntS32().widen()) {
    const auto ptrTpe = Type::Ptr(tpe, space).widen();
    const Named ptr("ptr", ptrTpe), result("result", store ? Type::Unit0().widen() : tpe);
    const auto value = tpe.template is<Type::Struct>() ? Term::Poison(tpe).widen() : Term::IntS32Const(1).widen();
    const auto op = store ? Expr::SpecOp(Spec::GpuVolatileStore(selectNamed(ptr), value)).widen()
                          : Expr::SpecOp(Spec::GpuVolatileLoad(selectNamed(ptr), tpe)).widen();
    const Function entry = mkFn("kernel", {Arg(ptr, {})}, Type::Unit0(),
                                {Var(result, op, false).widen(), Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                                FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    return Program(entry, {}, {recordDef}, PassPhase::Initial(), {});
  };
  const auto emit = [&](const Target target, const Program &program) {
    polyregion::compiler::Options opts{target, ""};
    opts.pipelineSpec = "Mirror";
    const auto c = polyregion::compiler::compile(program, opts, OptLevel::O0);
    REQUIRE(c.binary);
    return std::string(c.binary->begin(), c.binary->end());
  };

  const auto scalar = emit(Target::Source_C_Metal1_0, makeProgram(TypeSpace::Global(), false));
  CHECK(scalar ^ contains_slice("volatile device int32_t*"));
  CHECK_FALSE(scalar ^ contains_slice("_pr_vld_"));

  const auto constant = emit(Target::Source_C_Metal1_0, makeProgram(TypeSpace::Constant(), false, record));
  CHECK(constant ^ contains_slice("_pr_vld_constant_Record"));
  REQUIRE_THROWS_WITH(emit(Target::Source_C_Metal1_0, makeProgram(TypeSpace::Constant(), true, record)),
                      Catch::Matchers::ContainsSubstring("volatile store to constant storage is unsupported for MSL"));

  const auto opencl = emit(Target::Source_C_OpenCL1_1, makeProgram(TypeSpace::Global(), false, record));
  CHECK(opencl ^ contains_slice("volatile global Record*"));
  CHECK_FALSE(opencl ^ contains_slice("_pr_vld_"));
  const auto c11 = emit(Target::Source_C_C11, makeProgram(TypeSpace::Global(), false, record));
  CHECK(c11 ^ contains_slice("volatile Record*"));
  CHECK_FALSE(c11 ^ contains_slice("_pr_vld_"));
}

TEST_CASE("MSL rejects volatile union access", "[backend][metal][volatile]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym unionName({"Either"});
  const auto either = Type::Struct(unionName, {}).widen();
  const StructDef unionDef(unionName, {}, {Named("i", Type::IntS32()), Named("f", Type::Float32())}, {}, true);
  const auto ptrTpe = Type::Ptr(either, TypeSpace::Global()).widen();
  const Named ptr("ptr", ptrTpe), loaded("loaded", either);
  const Function entry = mkFn("kernel", {Arg(ptr, {})}, Type::Unit0(),
                              {Var(loaded, Expr::SpecOp(Spec::GpuVolatileLoad(selectNamed(ptr), either)).widen(), false).widen(),
                               Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
  opts.pipelineSpec = "Mirror";
  REQUIRE_THROWS_WITH(polyregion::compiler::compile(Program(entry, {}, {unionDef}, PassPhase::Initial(), {}), opts, OptLevel::O0),
                      Catch::Matchers::ContainsSubstring("volatile access to union Either is unsupported for MSL"));
}

template <typename P> static void assertCompilationSucceeded(const P &p) {
  INFO(repr(p));
  auto c = polyregion::compiler::compile(p, polyregion::compiler::Options{Target::Object_LLVM_HOST, "native"}, OptLevel::O3);
  fmt::print("{}\n", repr(c));
  CHECK(c.messages == "");
  CHECK(c.binary != std::nullopt);
}

TEST_CASE("run", "[backend]") {
  polyregion::compiler::initialise();

  using namespace polyregion::polyast::dsl;
  const Named aN("a", Type::IntS32());
  const Named bN("b", Type::IntS32());
  Function fn =
      mkFn("foo", {}, Type::Unit0(),
           {
               Var(aN, Expr::Alias(Term::IntS32Const(42)).widen(), /*isMutable*/ false).widen(),
               Var(bN, Expr::Alias(Term::IntS32Const(42)).widen(), /*isMutable*/ false).widen(),
               Var(Named("c", Type::IntS32()), Expr::IntrOp(Add(selectNamed(aN), selectNamed(bN), Type::IntS32()).widen()).widen(),
                   /*isMutable*/ false)
                   .widen(),
               Return(Expr::Alias(Term::Unit0Const()).widen()).widen(),
           });

  Program p(fn, {}, {}, PassPhase::Initial(), {});
  INFO(repr(p));
  auto c = polyregion::compiler::compile(p, {Target::Object_LLVM_AMDGCN, "gfx906"}, OptLevel::O3);
  INFO(repr(c));
  CHECK(c.messages == "");
  CHECK(c.binary != std::nullopt);

  c = polyregion::compiler::compile(p, {Target::Object_LLVM_AMDGCN, "gfx803"}, OptLevel::O3);
  INFO(repr(c));
  CHECK(c.messages == "");
  CHECK(c.binary != std::nullopt);

  c = polyregion::compiler::compile(p, {Target::Object_LLVM_NVPTX64, "sm_35"}, OptLevel::O3);
  INFO(repr(c));
  CHECK(c.messages == "");
  CHECK(c.binary != std::nullopt);
}

TEST_CASE("host prelude with foreign calls compiles to host object", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto bytePtr = Type::Ptr(Type::IntS8(), TypeSpace::Global());
  const Named capture("capture", bytePtr);
  const Named size("size", Type::IntU64());
  const Named remote("remote", Type::IntU64());

  std::vector<Term::Any> allocArgs{selectNamed(capture).widen(), selectNamed(size).widen(), Term::IntS32Const(0).widen()};
  Function prelude(FunctionDecl(Sym({"__polyregion_mirror_prelude"}), {}, std::optional<Arg>{}, {Arg(capture, {}), Arg(size, {})}, {}, {},
                                Type::IntU64(), FunctionAffinity::Host()),
                   {
                       Var(remote, Expr::ForeignCall("polyrt_sma_alloc", allocArgs, Type::IntU64()).widen(), false).widen(),
                       Return(Expr::Alias(selectNamed(remote).widen()).widen()).widen(),
                   },
                   FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());

  Program p(prelude, {}, {}, PassPhase::Initial(), {});
  INFO(repr(p));
  auto c = polyregion::compiler::compile(p, {Target::Object_LLVM_HOST, "native"}, OptLevel::O3);
  INFO(repr(c));
  CHECK(c.messages == "");
  CHECK(c.binary != std::nullopt);
}

TEST_CASE("HostThreaded topology uses the task id and launch size", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named globalIdx("global_idx", Type::IntU32());
  const Named helperIdx("helper_idx", Type::IntU32());
  const Named globalSize("global_size", Type::IntU32());
  const auto dimension = Term::IntU32Const(0).widen();
  const Function helper = mkFn("index_helper", {}, Type::IntU32(),
                               {
                                   Var(globalIdx, Expr::SpecOp(Spec::GpuGlobalIdx(dimension)).widen(), false).widen(),
                                   Return(Expr::Alias(selectNamed(globalIdx).widen()).widen()).widen(),
                               },
                               FunctionVisibility::Internal(), FunctionFpMode::Relaxed(), false);
  const Function entry = mkFn(
      "kernel", {}, Type::IntU32(),
      {
          Var(helperIdx, Expr::Invoke(Type::FnRef(helper.decl.name), {}, std::optional<Term::Any>{}, {}, Type::IntU32()).widen(), false)
              .widen(),
          Var(globalSize, Expr::SpecOp(Spec::GpuGlobalSize(dimension)).widen(), false).widen(),
          Return(Expr::IntrOp(Add(selectNamed(helperIdx).widen(), selectNamed(globalSize).widen(), Type::IntU32())).widen()).widen(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  polyregion::backend::details::CodeGen codegen(llvmHostOptions(), "host_thread_topology");
  const auto [error, ir] = codegen.transform(Program(entry, {helper}, {}, PassPhase::Initial(), {}), {});
  REQUIRE_FALSE(error);
  CHECK(ir ^ contains_slice("@__polyregion_host_thread_global_idx"));
  CHECK(ir ^ contains_slice("@__polyregion_host_thread_global_size"));
  CHECK(ir ^ contains_slice("define internal i32 @polyregion_internal_index_helper()"));
  CHECK(ir ^ contains_slice("define i32 @kernel(i64"));
}

TEST_CASE("host lowering emits remote launches through the context ABI", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto contextType = Type::Ptr(Type::IntU8(), TypeSpace::Global()).widen();
  const Named context("context", contextType);
  const Sym payloadName({"Payload"});
  const Type::Struct payloadType(payloadName, {});
  const StructDef payload(payloadName, {}, {Named("value", Type::IntS32())}, {}, false);
  const Sym pointerPayloadName({"PointerPayload"});
  const Type::Struct pointerPayloadType(pointerPayloadName, {});
  const StructDef pointerPayload(pointerPayloadName, {}, {Named("value", Type::Ptr(Type::IntS32(), TypeSpace::Global()))}, {}, false);
  const Named remote("remote", Type::Ptr(payloadType, TypeSpace::Global()));
  const Named closure("closure", payloadType);
  const auto payloadPointerType = Type::Ptr(payloadType, TypeSpace::Private()).widen();
  const auto payloadArrayType = Type::Arr(payloadType, 2, TypeSpace::Private()).widen();
  const auto pointerPayloadPointerType = Type::Ptr(pointerPayloadType, TypeSpace::Private()).widen();
  const auto payloadPointerSlotType = Type::Ptr(payloadPointerType, TypeSpace::Private()).widen();
  const Named localPayload("localPayload", payloadType), localPayloadPointer("localPayloadPointer", payloadPointerType),
      localPayloadArray("localPayloadArray", payloadArrayType), onePastPayloadPointer("onePastPayloadPointer", payloadPointerType),
      localPointerPayload("localPointerPayload", pointerPayloadType),
      localPointerPayloadPointer("localPointerPayloadPointer", pointerPayloadPointerType), escapedPayload("escapedPayload", payloadType),
      escapedPayloadPointer("escapedPayloadPointer", payloadPointerType),
      escapedPayloadPointerSlot("escapedPayloadPointerSlot", payloadPointerSlotType), rebased("rebased", Type::Unit0());
  const auto kernel = mkFn("remote.kernel",
                           {Arg(Named("remote", remote.tpe), {}), Arg(Named("closure", closure.tpe), {}),
                            Arg(Named("local", payloadPointerType), {}), Arg(Named("onePast", payloadPointerType), {}),
                            Arg(Named("pointerBearing", pointerPayloadPointerType), {}), Arg(Named("escaped", payloadPointerType), {})},
                           Type::Unit0(), {ret()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto one = Term::IntU32Const(1).widen();
  const auto zero = Term::IntU32Const(0).widen();
  const auto launch = Spec::RemoteLaunch(/*context*/ selectNamed(context).widen(),
                                         /*kernel*/ Term::Poison(Type::FnRef(kernel.decl.name)).widen(),
                                         /*tpeArgs*/ {},
                                         /*gridX*/ one,
                                         /*gridY*/ one,
                                         /*gridZ*/ one,
                                         /*blockX*/ one,
                                         /*blockY*/ one,
                                         /*blockZ*/ one,
                                         /*shmem*/ zero,
                                         /*args*/
                                         {selectNamed(remote).widen(), selectNamed(closure).widen(),
                                          selectNamed(localPayloadPointer).widen(), selectNamed(onePastPayloadPointer).widen(),
                                          selectNamed(localPointerPayloadPointer).widen(), selectNamed(escapedPayloadPointer).widen()});
  const Named launched("launched", Type::Unit0());
  const Function driver(
      FunctionDecl(Sym({"driver"}), {}, {}, {Arg(context, {}), Arg(remote, {}), Arg(closure, {})}, {}, {}, Type::Unit0(),
                   FunctionAffinity::Host()),
      {Var(localPayload, std::optional<Expr::Any>{}, true).widen(),
       Var(localPayloadPointer,
           Expr::RefTo(selectNamed(localPayload).widen(), {}, payloadType, TypeSpace::Private(), Region::Opaque()).widen(), false)
           .widen(),
       Var(localPayloadArray, std::optional<Expr::Any>{}, true).widen(),
       Var(onePastPayloadPointer,
           Expr::RefTo(selectNamed(localPayloadArray).widen(), Term::IntS32Const(1).widen(), payloadType, TypeSpace::Private(),
                       Region::Opaque())
               .widen(),
           false)
           .widen(),
       Var(localPointerPayload, std::optional<Expr::Any>{}, true).widen(),
       Var(localPointerPayloadPointer,
           Expr::RefTo(selectNamed(localPointerPayload).widen(), {}, pointerPayloadType, TypeSpace::Private(), Region::Opaque()).widen(),
           false)
           .widen(),
       Var(escapedPayload, std::optional<Expr::Any>{}, true).widen(),
       Var(escapedPayloadPointer,
           Expr::RefTo(selectNamed(escapedPayload).widen(), {}, payloadType, TypeSpace::Private(), Region::Opaque()).widen(), false)
           .widen(),
       Var(escapedPayloadPointerSlot,
           Expr::RefTo(selectNamed(escapedPayloadPointer).widen(), {}, payloadPointerType, TypeSpace::Private(), Region::Opaque()).widen(),
           false)
           .widen(),
       Var(rebased, Expr::ForeignCall("rebase_payload", {selectNamed(escapedPayloadPointerSlot)}, Type::Unit0()).widen(), false).widen(),
       Var(launched, Expr::SpecOp(launch).widen(), false).widen(), ret()},
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::RegularCall());
  const Program program(driver, {kernel}, {payload, pointerPayload}, PassPhase::Initial(), {});
  polyregion::compiler::Options options{Target::Object_LLVM_HOST, "native"};
  options.pipelineSpec = "FullOpt(level=0)";

  const auto compiled = polyregion::compiler::compile(program, options, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  INFO(ir);
  CHECK(ir ^ contains_slice("polyrt_remote_launch_marshalled"));
  const auto callCount = [&](const std::string &callee) {
    const auto needle = "@" + callee + "(";
    const auto lines = ir ^ split('\n');
    return lines ^ count([&](const auto &line) { return (line ^ contains_slice("call ")) && (line ^ contains_slice(needle)); });
  };
  // By-value aggregates are always mirrored. Pointer arguments are copied as aggregates only when they resolve to the start
  // of a pointer-free, unescaped local aggregate; remote, interior, pointer-bearing, and escaped values are left to the runtime.
  CHECK(callCount("polyrt_remote_launch_marshalled") == 1);
  CHECK(callCount("polyrt_remote_malloc") == 0);
  CHECK(callCount("polyrt_remote_memcpy") == 0);
  CHECK(ir ^ contains_slice("store i" + std::to_string(sizeof(size_t) * 8) + " 4"));
  CHECK(ir ^ contains_slice("store i8 1, ptr"));
  const auto mirrorKindStores = [&](const char *kind) {
    return ir ^ split('\n') ^ count([&](const auto &line) { return line ^ contains_slice(fmt::format("store i8 {}, ptr", kind)); });
  };
  CHECK(mirrorKindStores("2") == 1);
  CHECK(mirrorKindStores("3") == 4);
}

TEST_CASE("host lowering marks a remote argument read-only when any link of its path is", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto context = Named("context", Type::Ptr(Type::IntU8(), TypeSpace::Global()));
  const auto pointerType = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Sym envName({"Env"}), closureName({"Closure"});
  const Type::Struct envType(envName, {}), closureType(closureName, {});
  const auto env = StructDef(envName, {}, {Named("xs", pointerType), Named("out", pointerType)}, {}, false).withReadOnlyMembers({"xs"});
  const auto closureDef =
      StructDef(closureName, {}, {Named("owned", envType), Named("borrowed", Type::Ptr(envType, TypeSpace::Global()))}, {}, false)
          .withReadOnlyMembers({"owned"});
  const Named closure("closure", closureType);
  const auto member = [&](const std::string &link, const std::string &leaf) {
    std::vector<PathStep::Any> steps{PathStep::Field(link)};
    if (link == "borrowed") steps.emplace_back(PathStep::Deref());
    steps.emplace_back(PathStep::Field(leaf));
    return Term::Select(closure, steps, pointerType).widen();
  };
  const auto kernel =
      mkFn("remote.kernel", {Arg(Named("a", pointerType), {}), Arg(Named("b", pointerType), {}), Arg(Named("c", pointerType), {})},
           Type::Unit0(), {ret()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto one = Term::IntU32Const(1).widen();
  const auto launch =
      Spec::RemoteLaunch(selectNamed(context).widen(), Term::Poison(Type::FnRef(kernel.decl.name)).widen(), {}, one, one, one, one, one,
                         one, Term::IntU32Const(0).widen(), {member("owned", "out"), member("borrowed", "xs"), member("borrowed", "out")});
  const Function driver(
      FunctionDecl(Sym({"driver"}), {}, {}, {Arg(context, {}), Arg(closure, {})}, {}, {}, Type::Unit0(), FunctionAffinity::Host()),
      {Var(Named("launched", Type::Unit0()), Expr::SpecOp(launch).widen(), false).widen(), ret()}, FunctionVisibility::Exported(),
      FunctionFpMode::Relaxed(), CallConvention::RegularCall());
  const Program program(driver, {kernel}, {env, closureDef}, PassPhase::Initial(), {});
  polyregion::compiler::Options options{Target::Object_LLVM_HOST, "native"};
  options.pipelineSpec = "FullOpt(level=0)";

  const auto compiled = polyregion::compiler::compile(program, options, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  INFO(ir);
  const auto mirrorKindStores = [&](const char *kind) {
    return ir ^ split('\n') ^ count([&](const auto &line) { return line ^ contains_slice(fmt::format("store i8 {}, ptr", kind)); });
  };
  CHECK(mirrorKindStores("4") == 2);
  CHECK(mirrorKindStores("3") == 1);
}

TEST_CASE("host capture layout describes nested arrays of pointer-bearing structs", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto contextType = Type::Ptr(Type::IntU8(), TypeSpace::Global()).widen();
  const Named context("context", contextType);
  const Sym slotName({"Slot"});
  const Type::Struct slotType(slotName, {});
  const StructDef slot(slotName, {}, {Named("data", Type::Ptr(Type::IntS32(), TypeSpace::Global()))}, {}, false);
  const Sym gridName({"Grid"});
  const Type::Struct gridType(gridName, {});
  const StructDef grid(gridName, {}, {Named("grid", Type::Arr(Type::Arr(slotType, 2, TypeSpace::Private()), 2, TypeSpace::Private()))}, {},
                       false);
  const Named closure("closure", gridType);
  const auto kernel = mkFn("remote.grid.kernel", {Arg(closure, {})}, Type::Unit0(), {ret()}, FunctionVisibility::Exported(),
                           FunctionFpMode::Relaxed(), true);
  const auto one = Term::IntU32Const(1).widen();
  const auto zero = Term::IntU32Const(0).widen();
  const auto launch = Spec::RemoteLaunch(selectNamed(context).widen(), Term::Poison(Type::FnRef(kernel.decl.name)).widen(), {}, one, one,
                                         one, one, one, one, zero, {selectNamed(closure).widen()});
  const Named launched("launched", Type::Unit0());
  const Function driver(
      FunctionDecl(Sym({"driver"}), {}, {}, {Arg(context, {}), Arg(closure, {})}, {}, {}, Type::Unit0(), FunctionAffinity::Host()),
      {Var(launched, Expr::SpecOp(launch).widen(), false).widen(), ret()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(),
      CallConvention::RegularCall());
  const Program program(driver, {kernel}, {slot, grid}, PassPhase::Initial(), {});
  polyregion::compiler::Options options{Target::Object_LLVM_HOST, "native"};
  options.pipelineSpec = "FullOpt(level=0)";

  const auto compiled = polyregion::compiler::compile(program, options, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  INFO(ir);
  constexpr size_t slotCount = 2 * 2;
  const auto pointerBytes = sizeof(void *);
  const auto sizeType = fmt::format("i{}", pointerBytes * 8);
  const auto member = [&](const char *owner) {
    return fmt::format("{} {}, {} 0, {} {}, ptr {}", sizeType, slotCount * pointerBytes, sizeType, sizeType, pointerBytes, owner);
  };
  CHECK_FALSE(ir ^ contains_slice(member("null")));
  CHECK(ir ^ contains_slice(member("@capture_layout")));
}

TEST_CASE("host lowering transports stateless callable kernel slots as one byte", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto contextType = Type::Ptr(Type::IntU8(), TypeSpace::Global()).widen();
  const auto callableType = Type::FnRef(Sym({"predicate"})).widen();
  const Named context("context", contextType);
  const Named callable("callable", callableType);
  const Named count("count", Type::IntS32());
  const auto kernel = mkFn("remote.callable.kernel", {Arg(callable, {}), Arg(count, {})}, Type::Unit0(), {ret()},
                           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const auto one = Term::IntU32Const(1).widen();
  const auto zero = Term::IntU32Const(0).widen();
  const auto launch = Spec::RemoteLaunch(/*context*/ selectNamed(context).widen(),
                                         /*kernel*/ Term::Poison(Type::FnRef(kernel.decl.name)).widen(),
                                         /*tpeArgs*/ {},
                                         /*gridX*/ one,
                                         /*gridY*/ one,
                                         /*gridZ*/ one,
                                         /*blockX*/ one,
                                         /*blockY*/ one,
                                         /*blockZ*/ one,
                                         /*shmem*/ zero,
                                         /*args*/ {Term::Poison(callableType).widen(), selectNamed(count).widen()});
  const Named launched("launched", Type::Unit0());
  const Function driver(
      FunctionDecl(Sym({"driver"}), {}, {}, {Arg(context, {}), Arg(count, {})}, {}, {}, Type::Unit0(), FunctionAffinity::Host()),
      {Var(launched, Expr::SpecOp(launch).widen(), false).widen(), ret()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(),
      CallConvention::RegularCall());
  const Program program(driver, {kernel}, {}, PassPhase::Initial(), {});
  polyregion::compiler::Options options{Target::Object_LLVM_HOST, "native"};
  options.pipelineSpec = "FullOpt(level=0)";

  const auto compiled = polyregion::compiler::compile(program, options, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  const auto &ir = llvmIrOf(compiled);
  INFO(ir);
  CHECK(ir ^ contains_slice("store i8 3, ptr"));
  CHECK(ir ^ contains_slice("store i8 9, ptr"));
  CHECK(ir ^ contains_slice("i" + std::to_string(sizeof(size_t) * 8) + " 2, ptr"));
}

TEST_CASE("glcompute arena views do not demand fp16 for a float-only kernel", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named xField("x", Type::Float32());
  const StructDef capDef(Sym({"Cap"}), {}, {xField}, {}, false);
  const Type::Struct capTpe(Sym({"Cap"}), {});
  const Named capture("#capture", Type::Ptr(capTpe, TypeSpace::Global()));

  std::vector<Stmt::Any> body{
      Stmt::Mut(Select({capture}, xField), Expr::Alias(Term::Float32Const(1.0f)).widen()).widen(),
      Stmt::Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
  };
  Function entry(
      FunctionDecl(Sym({"kernel"}), {}, std::optional<Arg>{}, {Arg(capture, {})}, {}, {}, Type::Unit0(), FunctionAffinity::Offload()), body,
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());
  Program p(entry, {}, {capDef}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_SPIRV_GLCompute, ""};
  opts.pipelineSpec = "FullOpt;PartialEval(canonicaliseAddresses=true);ArenaView;VerifyAnchors(strict=true)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O3);
  INFO(repr(c));
  CHECK(c.messages == "");
  REQUIRE(c.binary != std::nullopt);
  CHECK(!(c.features ^ contains("fp16")));
}

TEST_CASE("by-value array initialisation copies contents on by-pointer targets", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto arrTpe = Type::Arr(Type::IntS32(), 3, TypeSpace::Global());
  const Named src("src", arrTpe);
  const Named dst("dst", arrTpe);
  const Named readBack("readBack", Type::IntS32());

  std::vector<Stmt::Any> body{
      Stmt::Var(src, std::optional<Expr::Any>{}, true).widen(),
      Stmt::Update(Select({}, src), Term::IntS32Const(0).widen(), Term::IntS32Const(7).widen()).widen(),
      Stmt::Var(dst, Expr::Alias(Select({}, src).widen()).widen(), false).widen(),
      Stmt::Var(readBack, Expr::Index(Select({}, dst).widen(), Term::IntS32Const(0).widen(), Type::IntS32()).widen(), false).widen(),
      Stmt::Update(Select({}, src), Term::IntS32Const(1).widen(), selectNamed(readBack).widen()).widen(),
      Stmt::Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
  };
  Function entry(FunctionDecl(Sym({"kernel"}), {}, std::optional<Arg>{}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Offload()), body,
                 FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());
  Program p(entry, {}, {}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_SPIRV64_Kernel, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  CHECK(c.messages == "");

  CHECK(llvmIrOf(c) ^ contains_slice("llvm.memcpy"));
}

TEST_CASE("immutable SPIR-V array aliases keep the selected storage", "[backend][spirv]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto values = Named("values", Type::Arr(Type::IntS64(), 4, TypeSpace::Global()));
  const StructDef capDef(Sym({"Cap"}), {}, {values}, {}, false);
  const Type::Struct capTpe(Sym({"Cap"}), {});
  const Named capture("#capture", Type::Ptr(capTpe, TypeSpace::Global()));
  const Named view("view", values.tpe);
  const Named readBack("readBack", Type::IntS64());

  std::vector<Stmt::Any> body{
      Var(view, Expr::Alias(Select({capture}, values).widen()).widen(), false).widen(),
      Var(readBack, Expr::Index(Select({}, view).widen(), Term::IntS32Const(0).widen(), Type::IntS64()).widen(), false).widen(),
      Update(Select({capture}, values), Term::IntS32Const(0).widen(), selectNamed(readBack).widen()).widen(),
      ret(),
  };
  const Function entry =
      mkFn("kernel", {Arg(capture, {})}, Type::Unit0(), body, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program p(entry, {}, {capDef}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_SPIRV64_Kernel, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  const auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary);
  const auto &ir = llvmIrOf(c);
  INFO(ir);
  CHECK_FALSE(ir ^ contains_slice("llvm.memcpy"));
  CHECK_FALSE(ir ^ contains_slice("view_stack_ptr"));
}

TEST_CASE("ArenaView preserves immutable SPIR-V array aliases", "[backend][spirv]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto values = Named("values", Type::Arr(Type::IntS64(), 4, TypeSpace::Global()));
  const StructDef capDef(Sym({"Cap"}), {}, {values}, {}, false);
  const Type::Struct capTpe(Sym({"Cap"}), {});
  const Named capture("#capture", Type::Ptr(capTpe, TypeSpace::Global()));
  const Named view("view", values.tpe);
  const Named readBack("readBack", Type::IntS64());
  const Function entry =
      mkFn("kernel", {Arg(capture, {})}, Type::Unit0(),
           {Var(view, Expr::Alias(Select({capture}, values).widen()).widen(), false).widen(),
            Var(readBack, Expr::Index(Select({}, view).widen(), Term::IntS32Const(0).widen(), Type::IntS64()).widen(), false).widen(),
            Update(Select({capture}, values), Term::IntS32Const(0).widen(), selectNamed(readBack).widen()).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program p(entry, {}, {capDef}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_SPIRV64_Kernel, ""};
  opts.pipelineSpec = "FullOpt;PartialEval(canonicaliseAddresses=true);ArenaView;RegionRespace;VerifyAnchors(strict=true)";
  const auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary);
  const auto &ir = llvmIrOf(c);
  INFO(ir);
  CHECK_FALSE(ir ^ contains_slice("llvm.memcpy"));
  CHECK_FALSE(ir ^ contains_slice("view_stack_ptr"));
}

TEST_CASE("NVPTX materialises indeterminate private integers without widening the workaround", "[backend][nvptx]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const Named integer("integer", Type::IntS32());
  const Named floating("floating", Type::Float32());
  Function entry = mkFn("kernel", {}, Type::Unit0(),
                        {
                            Stmt::Var(integer, std::optional<Expr::Any>{}, true).widen(),
                            Stmt::Var(floating, std::optional<Expr::Any>{}, true).widen(),
                            ret(),
                        },
                        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program program(entry, {}, {}, PassPhase::Initial(), {});

  polyregion::compiler::Options options{Target::Object_LLVM_NVPTX64, "sm_70"};
  options.pipelineSpec = "StructuredExit";
  const auto compiled = polyregion::compiler::compile(program, options, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);
  CHECK_THAT(llvmIrOf(compiled), Catch::Matchers::ContainsSubstring("store i32 0"));
  CHECK_THAT(llvmIrOf(compiled), !Catch::Matchers::ContainsSubstring("store float"));
}

TEST_CASE("SPIR-V dynamic workgroup views do not initialise shared storage", "[backend][spirv]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto dynamic = Type::Arr(Type::IntS8(), 0, TypeSpace::Local());
  const auto fixed = Type::Arr(Type::IntS8(), 16, TypeSpace::Local());
  const Named first("first", dynamic), second("second", dynamic), reserved("reserved", fixed);
  Function entry = mkFn("kernel", {}, Type::Unit0(),
                        {
                            Var(reserved, Expr::Alias(Term::Poison(fixed).widen()).widen(), true).widen(),
                            Var(first, Expr::Alias(Term::Poison(dynamic).widen()).widen(), true).widen(),
                            Var(second, Expr::Alias(Term::Poison(dynamic).widen()).widen(), true).widen(),
                            Update(selectNamed(first), Term::IntS32Const(0).widen(), Term::IntS8Const(7).widen()).widen(),
                            ret(),
                        },
                        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_SPIRV64_Kernel, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  opts.workgroupMemoryBytes = 64;
  const auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary);
  const auto &ir = llvmIrOf(c);
  CHECK(ir ^ contains_slice("@polyc_dyn_shared"));
  CHECK(ir ^ contains_slice("[48 x i8]"));
  CHECK(ir ^ contains_slice("store i8 7"));
  CHECK_FALSE(ir ^ contains_slice("store i8 poison"));
  REQUIRE(c.binary->size() >= 2 * sizeof(uint32_t));
  uint32_t spirvVersion = 0;
  std::memcpy(&spirvVersion, c.binary->data() + sizeof(uint32_t), sizeof(uint32_t));
  CHECK(spirvVersion == 0x00010200u);
}

TEST_CASE("LLVM GPU targets reject fixed workgroup storage beyond configured capacity", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto oversized = Type::Arr(Type::IntU8(), 129, TypeSpace::Local()).widen();
  const Function entry =
      mkFn("kernel", {}, Type::Unit0(), {Var(Named("storage", oversized), std::optional<Expr::Any>{}, false).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const Program program(entry, {}, {}, PassPhase::Initial(), {});
  for (const auto &[target, arch] : std::vector<std::pair<Target, std::string>>{
           {Target::Object_LLVM_NVPTX64, "sm_60"},
           {Target::Object_LLVM_AMDGCN, "gfx906"},
           {Target::Object_LLVM_SPIRV64_Kernel, ""},
       }) {
    INFO(arch);
    polyregion::compiler::Options options{target, arch};
    options.pipelineSpec = "FullOpt(level=0)";
    options.workgroupMemoryBytes = 128;
    REQUIRE_THROWS_WITH(polyregion::compiler::compile(program, options, OptLevel::O0),
                        Catch::Matchers::ContainsSubstring("workgroup storage exceeds configured capacity of 128 bytes"));
  }
}

TEST_CASE("LLVM workgroup accounting includes reachable helper storage", "[backend][spirv]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto helperCall = [](const Function &helper) {
    return Expr::Invoke(Type::FnRef(helper.decl.name), {}, std::optional<Term::Any>{}, {}, Type::Unit0()).widen();
  };
  const auto local = [](const std::string &name, uint32_t bytes) {
    return Var(Named(name, Type::Arr(Type::IntU8(), bytes, TypeSpace::Local())), std::optional<Expr::Any>{}, false).widen();
  };

  const Function tooLargeHelper =
      mkFn("too_large_helper", {}, Type::Unit0(), {local("helper_storage", 80), ret()}, FunctionVisibility::Internal());
  const Function tooLargeEntry = mkFn("too_large_kernel", {}, Type::Unit0(), {local("entry_storage", 80), ret(helperCall(tooLargeHelper))},
                                      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::backend::LLVMBackend constrained(
      {.target = polyregion::backend::LLVMBackend::Target::SPIRV64_Kernel, .arch = "", .workgroupMemoryBytes = 128});
  REQUIRE_THROWS_WITH(constrained.compileProgram(Program(tooLargeEntry, {tooLargeHelper}, {}, PassPhase::Initial(), {}), OptLevel::O0),
                      Catch::Matchers::ContainsSubstring("workgroup storage exceeds configured capacity of 128 bytes"));

  const Function dynamicHelper = mkFn("dynamic_helper", {}, Type::Unit0(), {local("dynamic", 0), ret()}, FunctionVisibility::Internal());
  const Function boundedEntry = mkFn("bounded_kernel", {}, Type::Unit0(), {local("reserved", 48), ret(helperCall(dynamicHelper))},
                                     FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  polyregion::backend::details::CodeGen codegen(
      {.target = polyregion::backend::LLVMBackend::Target::SPIRV64_Kernel, .arch = "", .workgroupMemoryBytes = 64}, "workgroup_accounting");
  const auto [error, ir] = codegen.transform(Program(boundedEntry, {dynamicHelper}, {}, PassPhase::Initial(), {}), {});
  REQUIRE_FALSE(error);
  CHECK_THAT(ir, Catch::Matchers::ContainsSubstring("[16 x i8]"));

  const std::string overloadName = "overloaded_helper";
  const Function dynamicOverload = mkFn(overloadName, {Arg(Named("value", Type::IntS32()), {})}, Type::Unit0(), {local("view", 0), ret()},
                                        FunctionVisibility::Internal());
  const Function unusedFixedOverload = mkFn(overloadName, {Arg(Named("value", Type::Float32()), {})}, Type::Unit0(),
                                            {local("unused_storage", 64), ret()}, FunctionVisibility::Internal());
  const auto invokeDynamic =
      Expr::Invoke(Type::FnRef(Sym({overloadName})), {}, std::optional<Term::Any>{}, {Term::IntS32Const(1).widen()}, Type::Unit0()).widen();
  const Function overloadEntry =
      mkFn("overload_kernel", {}, Type::Unit0(), {ret(invokeDynamic)}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::backend::details::CodeGen overloadCodegen(
      {.target = polyregion::backend::LLVMBackend::Target::SPIRV64_Kernel, .arch = "", .workgroupMemoryBytes = 128}, "overload_accounting");
  const auto [overloadError, overloadIr] =
      overloadCodegen.transform(Program(overloadEntry, {dynamicOverload, unusedFixedOverload}, {}, PassPhase::Initial(), {}), {});
  REQUIRE_FALSE(overloadError);
  CHECK_THAT(overloadIr, Catch::Matchers::ContainsSubstring("[128 x i8]"));
}

TEST_CASE("opencl source keeps scalar arena offset casts in the target pointer space", "[backend]") {
  polyregion::compiler::initialise();

  const Program p = arenaOffsetCastProgram();
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("global char* _v1 = ((global char*) _v0);"));
  CHECK_FALSE(source ^ contains_slice("private char* _v1"));
}

TEST_CASE("C source zero-initialises struct locals", "[backend]") {
  polyregion::compiler::initialise();

  const auto stateSym = Sym({"State"});
  const auto stateTpe = Type::Struct(stateSym, {});
  const StructDef state(stateSym, {}, {Named("x", Type::IntS32()), Named("y", Type::IntS32())}, {}, false);
  const Named value("value", stateTpe);
  Function entry =
      mkFn("kernel", {}, Type::Unit0(),
           {Var(value, std::optional<Expr::Any>{}, true).widen(), Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  Program p(entry, {}, {state}, PassPhase::Initial(), {});

  for (const auto &[target, expected] : std::vector<std::pair<Target, std::string>>{
           {Target::Source_C_OpenCL1_1, "State _v0 = {0};"},
           {Target::Source_C_Metal1_0, "State _v0 = {};"},
       }) {
    polyregion::compiler::Options opts{target, ""};
    opts.pipelineSpec = "FullOpt(level=0)";
    const auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
    INFO(repr(c));
    REQUIRE(c.binary != std::nullopt);
    const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
    CHECK(source ^ contains_slice(expected));
  }
}

TEST_CASE("C source preserves erased callable member storage", "[backend][callable]") {
  polyregion::compiler::initialise();

  const auto sourceOf = [](const Program &p) {
    polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
    opts.pipelineSpec = "FullOpt(level=0)";
    const auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
    INFO(repr(c));
    REQUIRE(c.binary != std::nullopt);
    return std::string(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  };

  SECTION("function references") {
    const auto fnTpe = Type::FnRef(Sym({"dead"})).widen();
    const auto boxSym = Sym({"Box"});
    const auto boxTpe = Type::Struct(boxSym, {}).widen();
    const StructDef box(boxSym, {}, {Named("value", Type::IntS32()), Named("fn", fnTpe)}, {}, false);
    const Named fn("fn", fnTpe);
    const Named value("value", boxTpe);
    const auto poison = Expr::Alias(Term::Poison(fnTpe).widen()).widen();
    const Function entry = mkFn("kernel", {}, Type::Unit0(),
                                {Var(fn, poison, false).widen(), Var(value, std::optional<Expr::Any>{}, true).widen(),
                                 Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                                FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    const auto source = sourceOf(Program(entry, {}, {box}, PassPhase::Initial(), {}));
    CHECK(source ^ contains_slice("int value;"));
    CHECK(source ^ contains_slice("uchar fn;"));
    // A standalone function reference is still a compile-time-only value and has no C declaration.
    CHECK_FALSE(source ^ contains_slice("dead _v"));
  }

  SECTION("aggregate poison") {
    const auto boxSym = Sym({"Box"});
    const auto boxTpe = Type::Struct(boxSym, {}).widen();
    const auto arrTpe = Type::Arr(Type::IntS32(), 2, TypeSpace::Global()).widen();
    const StructDef box(boxSym, {}, {Named("value", Type::IntS32())}, {}, false);
    const Named record("record", boxTpe);
    const Named values("values", arrTpe);
    const auto recordPoison = Expr::Alias(Term::Poison(boxTpe).widen()).widen();
    const auto valuesPoison = Expr::Alias(Term::Poison(arrTpe).widen()).widen();
    const Function entry = mkFn("kernel", {}, Type::Unit0(),
                                {Var(record, recordPoison, true).widen(), Mut(selectNamed(record), recordPoison).widen(),
                                 Var(values, valuesPoison, true).widen(), Mut(selectNamed(values), valuesPoison).widen(),
                                 Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()},
                                FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
    const auto source = sourceOf(Program(entry, {}, {box}, PassPhase::Initial(), {}));
    CHECK(source ^ contains_slice("Box _v0;"));
    CHECK(source ^ contains_slice("int _v1[2];"));
    CHECK_FALSE(source ^ contains_slice("poison"));
  }
}

TEST_CASE("C source emits every entry function", "[backend]") {
  polyregion::compiler::initialise();

  const auto body = std::vector<Stmt::Any>{Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()};
  Function first = mkFn("first_kernel", {}, Type::Unit0(), body, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  Function second = mkFn("second_kernel", {}, Type::Unit0(), body, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  Program p(first, {second}, {}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  const auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("first_kernel"));
  CHECK(source ^ contains_slice("second_kernel"));
}

TEST_CASE("metal source does not emit zero-size empty marker members", "[backend]") {
  polyregion::compiler::initialise();

  const auto emptySym = Sym({"#empty"});
  const auto nestedSym = Sym({"#nested"});
  const auto middleSym = Sym({"#middle"});
  const auto ownerSym = Sym({"Owner"});
  const auto derivedSym = Sym({"Derived"});
  const StructDef empty(emptySym, {}, {}, {}, false);
  const StructDef nested(nestedSym, {}, {Named("inner", Type::Struct(emptySym, {}))}, {}, false);
  const StructDef middle(middleSym, {}, {Named("#base_nested", Type::Struct(nestedSym, {}))}, {Type::Struct(nestedSym, {})}, false);
  const StructDef owner(ownerSym, {},
                        {
                            Named("bytes", Type::Arr(Type::IntS8(), 23, TypeSpace::Global())),
                            Named("pad", Type::Struct(emptySym, {})),
                            Named("nest", Type::Struct(nestedSym, {})),
                            Named("tail", Type::IntU8()),
                        },
                        {}, false);
  const StructDef derived(derivedSym, {}, {Named("#base_middle", Type::Struct(middleSym, {}))},
                          {Type::Struct(middleSym, {}), Type::Struct(nestedSym, {})}, false);
  const Named value("value", Type::Struct(derivedSym, {}));
  const Named base("base", Type::Ptr(Type::Struct(nestedSym, {}), TypeSpace::Private()));
  Function entry(FunctionDecl(Sym({"kernel"}), {}, std::optional<Arg>{}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Offload()),
                 {
                     Var(value, std::optional<Expr::Any>{}, true).widen(),
                     Var(base,
                         Expr::RefTo(Term::Select(value, {PathStep::Field("#base_middle"), PathStep::Field("#base_nested")},
                                                  Type::Struct(nestedSym, {}))
                                         .widen(),
                                     {}, Type::Struct(nestedSym, {}), TypeSpace::Private(), Region::Opaque())
                             .widen(),
                         false)
                         .widen(),
                     Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
                 },
                 FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());
  Program p(entry, {}, {empty, nested, middle, owner, derived}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK_FALSE(source ^ contains_slice("_empty pad"));
  CHECK_FALSE(source ^ contains_slice("_nested nest"));
  CHECK_FALSE(source ^ contains_slice("_v0._base_middle"));
  CHECK(source ^ contains_slice("thread Derived* _v1 = &(_v0"));
  CHECK(source ^ contains_slice("thread _nested* _v2 = ((thread _nested*) _v1)"));
  CHECK(source ^ contains_slice("uint8_t tail;"));
}

TEST_CASE("metal source drops zero-length array members and keeps the host layout", "[backend][metal]") {
  polyregion::compiler::initialise();

  const auto slotSym = Sym({"Slot"});
  const auto slotsSym = Sym({"Slots"});
  const auto tailSym = Sym({"Tail"});
  const auto middleSym = Sym({"Middle"});
  const auto gridSym = Sym({"Grid"});
  const auto choiceSym = Sym({"Choice"});
  const auto holderSym = Sym({"Holder"});
  const auto allZeroSym = Sym({"AllZero"});
  const auto shiftedSym = Sym({"Shifted"});
  const auto slot = Type::Struct(slotSym, {}).widen();
  const StructDef slotDef(slotSym, {}, {Named("data", Type::Ptr(Type::IntS32(), TypeSpace::Global()))}, {}, false);
  const StructDef slotsDef(slotsSym, {},
                           {
                               Named("tail", Type::IntS32()),
                               Named("slot", Type::Arr(slot, 2, TypeSpace::Private())),
                               Named("empty", Type::Arr(slot, 0, TypeSpace::Private())),
                           },
                           {}, false);
  const StructDef tailDef(tailSym, {},
                          {
                              Named("tail", Type::IntS32()),
                              Named("empty", Type::Arr(Type::IntS64(), 0, TypeSpace::Private())),
                          },
                          {}, false);
  const StructDef middleDef(middleSym, {},
                            {
                                Named("head", Type::IntS32()),
                                Named("empty", Type::Arr(Type::IntS64(), 0, TypeSpace::Private())),
                                Named("next", Type::IntS32()),
                            },
                            {}, false);
  const StructDef gridDef(gridSym, {},
                          {
                              Named("head", Type::IntS32()),
                              Named("grid", Type::Arr(Type::Arr(Type::IntS64(), 0, TypeSpace::Private()), 3, TypeSpace::Private())),
                          },
                          {}, false);
  const StructDef choiceDef(choiceSym, {},
                            {
                                Named("tag", Type::IntS32()),
                                Named("empty", Type::Arr(slot, 0, TypeSpace::Private())),
                            },
                            {}, true);
  const StructDef holderDef(holderSym, {}, {Named("slots", Type::Ptr(Type::Struct(slotsSym, {}), TypeSpace::Global()))}, {}, false);
  const StructDef allZeroDef(allZeroSym, {}, {Named("x", Type::Arr(Type::IntS64(), 0, TypeSpace::Private()))}, {}, false);
  const StructDef shiftedDef(shiftedSym, {},
                             {
                                 Named("a", Type::IntS32()),
                                 Named("x", Type::Struct(allZeroSym, {})),
                                 Named("b", Type::IntS32()),
                             },
                             {}, false);
  const Named local("local", Type::Arr(Type::IntS32(), 0, TypeSpace::Private()));
  const Named slots("slots", Type::Struct(slotsSym, {}));
  const Named emptyRef("emptyRef", Type::Ptr(slot, TypeSpace::Private()));
  const Named emptySize("emptySize", Type::IntU64());
  const Named holder("holder", Type::Struct(holderSym, {}));
  const Named nestedRef("nestedRef", Type::Ptr(slot, TypeSpace::Global()));
  const Named gridLocal("gridLocal", Type::Struct(gridSym, {}));
  const Named gridElem("gridElem", Type::Ptr(Type::IntS64(), TypeSpace::Private()));
  const Named tg("tg", Type::Arr(Type::Struct(slotsSym, {}), 2, TypeSpace::Local()));
  const Named tgRef("tgRef", Type::Ptr(slot, TypeSpace::Local()));
  const Named slotsPtrA("slotsPtrA", Type::Ptr(Type::Struct(slotsSym, {}), TypeSpace::Private()));
  const Named derefRef("derefRef", Type::Ptr(slot, TypeSpace::Private()));
  const Named slotsPtrB("slotsPtrB", Type::Ptr(Type::Struct(slotsSym, {}), TypeSpace::Private()));
  const Named implicitRef("implicitRef", Type::Ptr(slot, TypeSpace::Private()));
  const Named emptyStructSize("emptyStructSize", Type::IntU64());
  const Named shiftedLocal("shiftedLocal", Type::Struct(shiftedSym, {}));
  const Named shiftedPtr("shiftedPtr", Type::Ptr(Type::Struct(allZeroSym, {}), TypeSpace::Private()));
  const Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {
          Var(local, Expr::Alias(Term::Poison(local.tpe).widen()).widen(), true).widen(),
          Var(slots, Expr::Alias(Term::Poison(slots.tpe).widen()).widen(), true).widen(),
          Var(emptyRef,
              Expr::RefTo(Term::Select(slots, {PathStep::Field("empty")}, Type::Arr(slot, 0, TypeSpace::Private())).widen(), {}, slot,
                          TypeSpace::Private(), Region::Opaque())
                  .widen(),
              false)
              .widen(),
          Var(emptySize, Expr::SizeOf(Type::Arr(slot, 0, TypeSpace::Private())).widen(), true).widen(),
          Var(holder, Expr::Alias(Term::Poison(holder.tpe).widen()).widen(), true).widen(),
          Var(nestedRef,
              Expr::RefTo(Term::Select(holder, {PathStep::Field("slots"), PathStep::Index(0), PathStep::Field("empty")},
                                       Type::Arr(slot, 0, TypeSpace::Private()))
                              .widen(),
                          {}, slot, TypeSpace::Global(), Region::Opaque())
                  .widen(),
              false)
              .widen(),
          Var(gridLocal, Expr::Alias(Term::Poison(gridLocal.tpe).widen()).widen(), true).widen(),
          Var(gridElem,
              Expr::RefTo(
                  Term::Select(gridLocal, {PathStep::Field("grid"), PathStep::Index(1), PathStep::Index(0)}, Type::IntS64()).widen(), {},
                  Type::IntS64(), TypeSpace::Private(), Region::Opaque())
                  .widen(),
              false)
              .widen(),
          Var(tg, std::optional<Expr::Any>{}, true).widen(),
          Var(tgRef,
              Expr::RefTo(
                  Term::Select(tg, {PathStep::Index(0), PathStep::Field("empty")}, Type::Arr(slot, 0, TypeSpace::Private())).widen(), {},
                  slot, TypeSpace::Local(), Region::Opaque())
                  .widen(),
              false)
              .widen(),
          Var(slotsPtrA,
              Expr::RefTo(Term::Select(slots, {}, slots.tpe).widen(), {}, slots.tpe, TypeSpace::Private(), Region::Opaque()).widen(), false)
              .widen(),
          Var(derefRef,
              Expr::RefTo(
                  Term::Select(slotsPtrA, {PathStep::Deref(), PathStep::Field("empty")}, Type::Arr(slot, 0, TypeSpace::Private())).widen(),
                  {}, slot, TypeSpace::Private(), Region::Opaque())
                  .widen(),
              false)
              .widen(),
          Var(slotsPtrB,
              Expr::RefTo(Term::Select(slots, {}, slots.tpe).widen(), {}, slots.tpe, TypeSpace::Private(), Region::Opaque()).widen(), false)
              .widen(),
          Var(implicitRef,
              Expr::RefTo(Term::Select(slotsPtrB, {PathStep::Field("empty")}, Type::Arr(slot, 0, TypeSpace::Private())).widen(), {}, slot,
                          TypeSpace::Private(), Region::Opaque())
                  .widen(),
              false)
              .widen(),
          Var(emptyStructSize, Expr::SizeOf(Type::Struct(allZeroSym, {})).widen(), true).widen(),
          Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  const auto c = polyregion::compiler::compile(
      Program(entry, {}, {slotDef, slotsDef, tailDef, middleDef, gridDef, choiceDef, holderDef, allZeroDef, shiftedDef},
              PassPhase::Initial(), {}),
      opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("struct Slots {\n  int32_t tail;\n  Slot slot[2];\n};"));
  CHECK(source ^ contains_slice("struct Tail {\n  int32_t tail;\n} __attribute__((aligned(8)));"));
  CHECK(source
        ^ contains_slice(
            "struct Middle {\n  int32_t head;\n  uint8_t _polyregion_layout_pad_0[4];\n  int32_t next;\n} __attribute__((aligned(8)));"));
  CHECK(source ^ contains_slice("struct Grid {\n  int32_t head;\n} __attribute__((aligned(8)));"));
  CHECK(source ^ contains_slice("union Choice {\n  int32_t tag;\n} __attribute__((aligned(8)));"));
  CHECK_FALSE(source ^ contains_slice("empty[0]"));
  CHECK_FALSE(source ^ contains_slice("grid[3][0]"));
  CHECK(source ^ contains_slice("int32_t _v0[1];"));
  CHECK(source ^ contains_slice("(*(thread Slot (*)[1]) ((thread uint8_t*) &(_v1) + 24))"));
  CHECK(source ^ contains_slice("uint64_t _v3 = 0ul;"));
  CHECK(source ^ contains_slice("(*(device Slot (*)[1]) ((device uint8_t*) &(_v4.slots[0]) + 24))"));
  CHECK(source ^ contains_slice("(*(thread int64_t*) ((thread uint8_t*) &(_v6) + 8))"));
  CHECK(source ^ contains_slice("(*(threadgroup Slot (*)[1]) ((threadgroup uint8_t*) &(_v8[0]) + 24))"));
  CHECK(source ^ contains_slice("struct AllZero {\n\n} __attribute__((aligned(8)));"));
  CHECK(source
        ^ contains_slice(
            "struct Shifted {\n  int32_t a;\n  uint8_t _polyregion_layout_pad_0[4];\n  int32_t b;\n} __attribute__((aligned(8)));"));
  CHECK(source ^ contains_slice("(*(thread Slot (*)[1]) ((thread uint8_t*) &((*_va)) + 24))"));
  CHECK(source ^ contains_slice("(*(thread Slot (*)[1]) ((thread uint8_t*) &((*_vc)) + 24))"));
  CHECK(source ^ contains_slice("uint64_t _ve = 0ul;"));

  const Function badEntry =
      mkFn("kernel", {}, Type::Unit0(),
           {
               Var(shiftedLocal, Expr::Alias(Term::Poison(shiftedLocal.tpe).widen()).widen(), true).widen(),
               Var(shiftedPtr,
                   Expr::RefTo(Term::Select(shiftedLocal, {PathStep::Field("x")}, Type::Struct(allZeroSym, {})).widen(), {},
                               Type::Struct(allZeroSym, {}), TypeSpace::Private(), Region::Opaque())
                       .widen(),
                   false)
                   .widen(),
               Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
           },
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  REQUIRE_THROWS_WITH(
      polyregion::compiler::compile(Program(badEntry, {}, {allZeroDef, shiftedDef}, PassPhase::Initial(), {}), opts, OptLevel::O0),
      Catch::Matchers::ContainsSubstring("zero-size member x"));

  const Named gridBad("gridBad", Type::Ptr(Type::Arr(Type::IntS64(), 0, TypeSpace::Private()), TypeSpace::Private()));
  const Function badIndexEntry =
      mkFn("kernel", {}, Type::Unit0(),
           {
               Var(gridLocal, Expr::Alias(Term::Poison(gridLocal.tpe).widen()).widen(), true).widen(),
               Var(gridBad,
                   Expr::RefTo(Term::Select(gridLocal, {PathStep::Field("grid")},
                                            Type::Arr(Type::Arr(Type::IntS64(), 0, TypeSpace::Private()), 3, TypeSpace::Private()))
                                   .widen(),
                               Term::IntS32Const(1).widen(), Type::Arr(Type::IntS64(), 0, TypeSpace::Private()), TypeSpace::Private(),
                               Region::Opaque())
                       .widen(),
                   false)
                   .widen(),
               Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
           },
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  REQUIRE_THROWS_WITH(polyregion::compiler::compile(Program(badIndexEntry, {}, {gridDef}, PassPhase::Initial(), {}), opts, OptLevel::O0),
                      Catch::Matchers::ContainsSubstring("zero-size member grid"));
}

TEST_CASE("metal source canonicalises empty true branches", "[backend]") {
  polyregion::compiler::initialise();

  const Named flag("flag", Type::Bool1());
  const Named value("value", Type::IntS32());
  Function entry(FunctionDecl(Sym({"kernel"}), {}, std::optional<Arg>{}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Offload()),
                 {
                     Var(flag, Expr::Alias(Term::Bool1Const(false).widen()).widen(), true).widen(),
                     Var(value, Expr::Alias(Term::IntS32Const(0).widen()).widen(), true).widen(),
                     Cond(Term::Select(flag, {}, flag.tpe).widen(), {},
                          {Mut(Term::Select(value, {}, value.tpe), Expr::Alias(Term::IntS32Const(1).widen()).widen()).widen()})
                         .widen(),
                     Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen(),
                 },
                 FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());
  Program p(entry, {}, {}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("if (!(_v0))"));
  CHECK_FALSE(source ^ contains_slice("if (_v0) {\n\n  } else"));
}

TEST_CASE("opencl source escapes reserved words as whole identifiers only", "[backend]") {
  polyregion::compiler::initialise();

  const auto vecSym = Sym({"Vecs"});
  const StructDef vecs(vecSym, {}, {Named("long4", Type::IntS32()), Named("kernels", Type::IntS32())}, {}, false);
  Function entry(FunctionDecl(Sym({"my_kernel_agent"}), {}, std::optional<Arg>{}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Offload()),
                 {Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()}, FunctionVisibility::Exported(),
                 FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());
  Program p(entry, {}, {vecs}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("my_kernel_agent"));
  CHECK_FALSE(source ^ contains_slice("my__kernel_agent"));
  CHECK(source ^ contains_slice("int _long4;"));
  CHECK(source ^ contains_slice("int kernels;"));
}

TEST_CASE("integer comparisons follow operand signedness", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const Named ua("ua", Type::IntU32()), ub("ub", Type::IntU32());
  const Named sa("sa", Type::IntS32()), sb("sb", Type::IntS32());
  Function entry = mkFn("kernel", {Arg(ua, {}), Arg(ub, {}), Arg(sa, {}), Arg(sb, {})}, Type::Unit0(),
                        {
                            let("ult") = IntrOp(LogicLt(selectNamed(ua), selectNamed(ub))),
                            let("ule") = IntrOp(LogicLte(selectNamed(ua), selectNamed(ub))),
                            let("ugt") = IntrOp(LogicGt(selectNamed(ua), selectNamed(ub))),
                            let("uge") = IntrOp(LogicGte(selectNamed(ua), selectNamed(ub))),
                            let("slt") = IntrOp(LogicLt(selectNamed(sa), selectNamed(sb))),
                            let("sle") = IntrOp(LogicLte(selectNamed(sa), selectNamed(sb))),
                            let("sgt") = IntrOp(LogicGt(selectNamed(sa), selectNamed(sb))),
                            let("sge") = IntrOp(LogicGte(selectNamed(sa), selectNamed(sb))),
                            ret(),
                        },
                        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  CHECK(c.messages == "");
  REQUIRE(c.binary != std::nullopt);

  const auto &ir = llvmIrOf(c);
  for (const auto *predicate : {"icmp ult", "icmp ule", "icmp ugt", "icmp uge", //
                                "icmp slt", "icmp sle", "icmp sgt", "icmp sge"}) {
    INFO(predicate);
    CHECK(ir ^ contains_slice(predicate));
  }
}

TEST_CASE("integer division, remainder, min, max and shift follow operand signedness", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const Named ua("ua", Type::IntU32()), ub("ub", Type::IntU32());
  const Named sa("sa", Type::IntS32()), sb("sb", Type::IntS32());
  Function entry = mkFn("kernel", {Arg(ua, {}), Arg(ub, {}), Arg(sa, {}), Arg(sb, {})}, Type::Unit0(),
                        {
                            let("udiv") = IntrOp(Div(selectNamed(ua), selectNamed(ub), Type::IntU32())),
                            let("urem") = IntrOp(Rem(selectNamed(ua), selectNamed(ub), Type::IntU32())),
                            let("umin") = IntrOp(Min(selectNamed(ua), selectNamed(ub), Type::IntU32())),
                            let("umax") = IntrOp(Max(selectNamed(ua), selectNamed(ub), Type::IntU32())),
                            let("ushr") = IntrOp(BSR(selectNamed(ua), selectNamed(ub), Type::IntU32())),
                            let("sdiv") = IntrOp(Div(selectNamed(sa), selectNamed(sb), Type::IntS32())),
                            let("srem") = IntrOp(Rem(selectNamed(sa), selectNamed(sb), Type::IntS32())),
                            let("smin") = IntrOp(Min(selectNamed(sa), selectNamed(sb), Type::IntS32())),
                            let("smax") = IntrOp(Max(selectNamed(sa), selectNamed(sb), Type::IntS32())),
                            let("sshr") = IntrOp(BSR(selectNamed(sa), selectNamed(sb), Type::IntS32())),
                            ret(),
                        },
                        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  CHECK(c.messages == "");
  REQUIRE(c.binary != std::nullopt);

  const auto &ir = llvmIrOf(c);
  for (const auto *op : {"udiv i32", "urem i32", "icmp ult", "lshr i32", //
                         "sdiv i32", "srem i32", "icmp slt", "ashr i32"}) {
    INFO(op);
    CHECK(ir ^ contains_slice(op));
  }
}

TEST_CASE("host-mirroring compile emits bitcode for the generated prelude", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto bytePtr = Type::Ptr(Type::IntS8(), TypeSpace::Global());
  Function entry(FunctionDecl(Sym({"_main"}), {}, std::optional<Arg>{}, {Arg(Named("capture", bytePtr), {})}, {}, {}, Type::Unit0(),
                              FunctionAffinity::Offload()),
                 {Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()}, FunctionVisibility::Exported(),
                 FunctionFpMode::Relaxed(), CallConvention::OffloadEntry());
  Program p(entry, {}, {}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "Mirror";
  opts.hostMirroring = true;
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O3);
  INFO(repr(c));
  CHECK(c.messages == "");
  REQUIRE(c.binary != std::nullopt);
  REQUIRE(c.binary->size() >= 4);

  llvm::LLVMContext context;
  const llvm::StringRef bytes(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  auto buffer = llvm::MemoryBuffer::getMemBuffer(bytes, "mirror.bc", /*RequiresNullTerminator*/ false);
  auto module = llvm::parseBitcodeFile(buffer->getMemBufferRef(), context);
  if (!module) {
    INFO(llvm::toString(module.takeError()));
    FAIL("host mirror output is not parseable LLVM bitcode");
  }

  CHECK((*module)->getFunction("__polyregion_mirror_prelude") != nullptr);
}

TEST_CASE("struct size and member offset agree on the target layout", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto sTpe = Type::Struct(Sym({"S"}), {});
  const StructDef sDef(Sym({"S"}), {}, {Named("a", Type::IntS8()), Named("b", Type::IntS64())}, {}, false);
  Function entry = mkFn("kernel", {}, Type::Unit0(),
                        {
                            let("size") = Expr::SizeOf(sTpe.widen()),
                            let("offset") = Expr::OffsetOf(sTpe.widen(), "b"),
                            ret(),
                        },
                        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {sDef}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  CHECK(c.messages == "");
  REQUIRE(c.binary != std::nullopt);

  const auto &ir = llvmIrOf(c);
  CHECK(ir ^ contains_slice("store i64 16"));
  CHECK(ir ^ contains_slice("store i64 8"));
}

TEST_CASE("taking the address of a pointer variable yields its slot", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto ptrTpe = Type::Ptr(Type::IntS32(), TypeSpace::Global());
  const Named base("p", ptrTpe);
  const Named ref("pp", Type::Ptr(ptrTpe.widen(), TypeSpace::Global()));
  Function entry =
      mkFn("kernel", {}, Type::Unit0(),
           {
               Var(base, std::optional<Expr::Any>{}, true).widen(),
               Var(ref, Expr::RefTo(selectNamed(base).widen(), {}, ptrTpe.widen(), TypeSpace::Global(), Region::Opaque()).widen(), false)
                   .widen(),
               ret(),
           },
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  CHECK(c.messages == "");
  REQUIRE(c.binary != std::nullopt);

  CHECK_FALSE(llvmIrOf(c) ^ contains_slice("load ptr"));
}

TEST_CASE("taking the address of a pointer field yields its slot", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto ptrTpe = Type::Ptr(Type::IntS32(), TypeSpace::Global());
  const auto holderTpe = Type::Struct(Sym({"Holder"}), {});
  const Named pointerField("pointer", ptrTpe);
  const StructDef holderDef(holderTpe.name, {}, {pointerField}, {}, false);
  const Named holder("holder", holderTpe);
  const Named ref("ref", Type::Ptr(ptrTpe.widen(), TypeSpace::Global()));
  const auto selectedField = Term::Select(holder, {PathStep::Field(pointerField.symbol)}, ptrTpe.widen());
  Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {
          Var(holder, std::optional<Expr::Any>{}, true).widen(),
          Var(ref, Expr::RefTo(selectedField.widen(), {}, ptrTpe.widen(), TypeSpace::Global(), Region::Opaque()).widen(), false).widen(),
          ret(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {holderDef}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  CHECK(c.messages == "");
  REQUIRE(c.binary != std::nullopt);

  CHECK_FALSE(llvmIrOf(c) ^ contains_slice("load ptr"));
}

TEST_CASE("OpenCL address-of preserves a pointer variable's private slot", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto pointee = Type::Ptr(Type::IntS32(), TypeSpace::Local());
  const Named base("p", pointee);
  // Deliberately retain stale spaces on both layers, as generic C++ remapping can do before
  // address-space tracing. The pointee follows `p`; the address of `p` itself is private.
  const Named ref("pp", Type::Ptr(Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen(), TypeSpace::Global()));
  const Function entry = mkFn("kernel", {}, Type::Unit0(),
                              {
                                  Var(base, std::optional<Expr::Any>{}, true).widen(),
                                  Var(ref,
                                      Expr::RefTo(selectNamed(base).widen(), {}, Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen(),
                                                  TypeSpace::Global(), Region::Opaque())
                                          .widen(),
                                      false)
                                      .widen(),
                                  ret(),
                              },
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);

  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(c.binary->begin(), c.binary->end());
  CHECK(source ^ contains_slice("local int* private *"));
  CHECK_FALSE(source ^ contains_slice("global int* local *"));
}

TEST_CASE("a constant loop condition lowers to an unconditional branch", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const auto capTpe = Type::Struct(Sym({"Cap"}), {});
  const Named nField("n", Type::IntS32());
  const StructDef capDef(Sym({"Cap"}), {}, {nField}, {}, false);
  const Named capture("#capture", Type::Ptr(capTpe.widen(), TypeSpace::Global()));
  const Named done("done", Type::Bool1());

  Function entry = mkFn(
      "kernel", {Arg(capture, {})}, Type::Unit0(),
      {
          Stmt::While(Term::Bool1Const(true).widen(),
                      {
                          Var(done, Expr::IntrOp(LogicEq(Select({capture}, nField), Term::IntS32Const(0).widen())).widen(), false).widen(),
                          Stmt::Cond(selectNamed(done).widen(), {Stmt::Break().widen()}, {}).widen(),
                      })
              .widen(),
          ret(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {capDef}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_SPIRV_GLCompute, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  CHECK(c.messages == "");
  REQUIRE(c.binary != std::nullopt);

  CHECK_FALSE(llvmIrOf(c) ^ contains_slice("br i1 true"));
}

TEST_CASE("a range loop continue runs the induction step", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named i("i", Type::IntS64()), skip("skip", Type::Bool1());
  const Function entry =
      mkFn("kernel", {}, Type::Unit0(),
           {ForRange(i, Term::IntS64Const(0).widen(), Term::IntS64Const(4).widen(), Term::IntS64Const(1).widen(),
                     {Var(skip, Expr::IntrOp(LogicEq(selectNamed(i), Term::IntS64Const(1).widen())).widen(), false).widen(),
                      Stmt::Cond(selectNamed(skip).widen(), {Stmt::Cont().widen()}, {}).widen()})
                .widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  const auto compiled =
      polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), {Target::Object_LLVM_HOST, "native"}, OptLevel::O0);
  INFO(repr(compiled));
  REQUIRE(compiled.binary);

  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(llvmIrOf(compiled), diagnostic, context);
  REQUIRE(module);
  std::size_t loops = 0;
  for (auto &F : *module) {
    if (F.isDeclaration()) continue;
    llvm::DominatorTree dom(F);
    llvm::LoopInfo info(dom);
    for (const auto *loop : info.getLoopsInPreorder()) {
      ++loops;
      REQUIRE(loop->getLoopLatch());
      CHECK(llvm::any_of(*loop->getLoopLatch(), [](const llvm::Instruction &I) { return I.getOpcode() == llvm::Instruction::Add; }));
    }
  }
  CHECK(loops == 1);
}

TEST_CASE("Vulkan drops dead null edges from private pointer phis", "[backend][spirv][vulkan]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const Sym pairSym({"Pair"});
  const auto pairTpe = Type::Struct(pairSym, {}).widen();
  const auto ptrTpe = Type::Ptr(pairTpe, TypeSpace::Private());
  const auto outputTpe = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const StructDef pairDef(pairSym, {}, {Named("x", Type::IntS32()), Named("y", Type::IntS32())}, {}, false);
  const Named value("value", pairTpe), merged("merged", ptrTpe), output("output", outputTpe);
  const auto privateRef = Expr::RefTo(selectNamed(value).widen(), {}, pairTpe, TypeSpace::Private(), Region::Opaque()).widen();
  Function entry = mkFn(
      "kernel", {Arg(output, {})}, Type::Unit0(),
      {
          Var(value, std::optional<Expr::Any>{}, true).widen(),
          Mut(Term::Select(value, {PathStep::Field("x").widen()}, Type::IntS32()), Expr::Alias(Term::IntS32Const(42).widen()).widen())
              .widen(),
          Mut(Term::Select(value, {PathStep::Field("y").widen()}, Type::IntS32()), Expr::Alias(Term::IntS32Const(73).widen()).widen())
              .widen(),
          Var(merged, Expr::Alias(Term::NullPtrConst(pairTpe, TypeSpace::Private(), Region::Opaque())).widen(), true).widen(),
          Stmt::Cond(Term::Bool1Const(true).widen(), {Mut(selectNamed(merged), privateRef).widen()}, {}).widen(),
          Update(selectNamed(output), Term::IntS32Const(0).widen(), Term::Select(merged, {PathStep::Field("x").widen()}, Type::IntS32()))
              .widen(),
          Update(selectNamed(output), Term::IntS32Const(1).widen(), Term::Select(merged, {PathStep::Field("y").widen()}, Type::IntS32()))
              .widen(),
          ret(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {pairDef}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_SPIRV_GLCompute, ""};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  CHECK(c.messages == "");
  REQUIRE(c.binary != std::nullopt);
  const auto &ir = eventDataOf(c, "llvm_to_obj_opt");
  CHECK_FALSE(ir ^ contains_slice("br i1 true"));
  CHECK_FALSE(ir ^ contains_slice("load i32, ptr null"));
  CHECK_FALSE(ir ^ contains_slice("alloca %Pair"));
}

TEST_CASE("integral to pointer casts lower to inttoptr", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));

  const Program p = arenaOffsetCastProgram();
  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  CHECK(c.messages == "");
  REQUIRE(c.binary != std::nullopt);

  CHECK(llvmIrOf(c) ^ contains_slice("inttoptr"));
}

TEST_CASE("taking the address of a constant materialises an entry block slot", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const Named ref("p", Type::Ptr(Type::IntU32(), TypeSpace::Private()));
  Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {
          Var(ref, Expr::RefTo(Term::IntU32Const(1).widen(), {}, Type::IntU32(), TypeSpace::Private(), Region::Opaque()).widen(), false)
              .widen(),
          ret(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto c = polyregion::compiler::compile(p, opts, OptLevel::O0);
  INFO(repr(c));
  CHECK(c.messages == "");
  REQUIRE(c.binary != std::nullopt);

  const auto &ir = llvmIrOf(c);
  CHECK(ir ^ contains_slice("alloca i32"));
  CHECK(ir ^ contains_slice("store i32 1"));
}

TEST_CASE("OpenCL source materialises the address of a scalar constant", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named ref("p", Type::Ptr(Type::IntU32(), TypeSpace::Private()));
  Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {
          Var(ref, Expr::RefTo(Term::IntU32Const(1).widen(), {}, Type::IntU32(), TypeSpace::Private(), Region::Opaque()).widen(), false)
              .widen(),
          ret(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("uint _v0 = 1u;"));
  CHECK(source ^ contains_slice("private uint* _v1 = &(_v0"));
  CHECK_FALSE(source ^ contains_slice("&(1 /*uint*/)"));
}

TEST_CASE("Metal source materialises the address of a scalar constant", "[backend][metal]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named ref("p", Type::Ptr(Type::IntU32(), TypeSpace::Private()));
  Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {
          Var(ref, Expr::RefTo(Term::IntU32Const(1).widen(), {}, Type::IntU32(), TypeSpace::Private(), Region::Opaque()).widen(), false)
              .widen(),
          Mut(selectNamed(ref),
              Expr::RefTo(Term::IntU32Const(3).widen(), {}, Type::IntU32(), TypeSpace::Private(), Region::Opaque()).widen())
              .widen(),
          ret(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("uint32_t _v0 = 1u;"));
  CHECK(source ^ contains_slice("thread uint32_t* _v1 = &(_v0"));
  CHECK_FALSE(source ^ contains_slice("&(1 /*uint32_t*/)"));
}

TEST_CASE("Metal source materialises scalar references assigned through captures", "[backend][metal]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym boxSym({"Box"});
  const Type::Struct box(boxSym, {});
  const Named pointer("pointer", Type::Ptr(Type::IntU32(), TypeSpace::Private()));
  const StructDef boxDef(boxSym, {}, {pointer}, {}, false);
  const Named capture("#capture", Type::Ptr(box, TypeSpace::Global()));
  const Function entry =
      mkFn("kernel", {Arg(capture, {})}, Type::Unit0(),
           {Mut(selectField(selectNamed(capture), pointer),
                Expr::RefTo(Term::IntU32Const(3).widen(), {}, Type::IntU32(), TypeSpace::Private(), Region::Opaque()).widen())
                .widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {boxDef}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("uint32_t _v1 = 3u;"));
  CHECK_FALSE(source ^ contains_slice("&(3 /*uint32_t*/)"));
}

TEST_CASE("Metal source materialises an address-taken constant in thread-local storage", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named ref("p", Type::Ptr(Type::Bool1(), TypeSpace::Private()));
  Function entry = mkFn(
      "kernel", {}, Type::Unit0(),
      {
          Var(ref, Expr::RefTo(Term::Bool1Const(true), {}, Type::Bool1(), TypeSpace::Private(), Region::Opaque()).widen(), false).widen(),
          ret(),
      },
      FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  polyregion::compiler::Options opts{Target::Source_C_Metal1_0, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("bool _v0 = true;"));
  CHECK(source ^ contains_slice("thread bool* _v1 = &(_v0"));
  CHECK_FALSE(source ^ contains_slice("&(true /*bool*/)"));
}

TEST_CASE("OpenCL source entries preserve arbitrary interior pointer offsets", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto ptrTpe = Type::Ptr(Type::IntS32(), TypeSpace::Global()).widen();
  const Named input("input", ptrTpe), value("value", Type::IntS32());
  const Function entry =
      mkFn("kernel", {Arg(input, {})}, Type::Unit0(),
           {Var(value, Expr::Index(selectNamed(input), Term::IntS32Const(0).widen(), Type::IntS32()).widen(), false).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  polyregion::compiler::Options opts{Target::Source_C_OpenCL1_1, ""};
  opts.pipelineSpec = "Mirror";
  const auto c = polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), opts, OptLevel::O0);
  INFO(repr(c));
  REQUIRE(c.binary != std::nullopt);
  const std::string source(reinterpret_cast<const char *>(c.binary->data()), c.binary->size());
  CHECK(source ^ contains_slice("kernel void _kernel(global int* _polyregion_arg_base_0, ulong _polyregion_arg_byte_offset_0)"));
  CHECK(source
        ^ contains_slice(
            "global int* _v0 = _polyregion_arg_byte_offset_0 == POLYREGION_OPENCL_NULL_POINTER_OFFSET ? ((global int*) 0) : ((global int*) "
            "(((global uchar*) _polyregion_arg_base_0) + _polyregion_arg_byte_offset_0))"));
}

TEST_CASE("a narrowing struct-to-struct cast reads the source members, not its address", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const Named a("a", SInt), b("b", SInt), c("c", SInt);
  const Named x("x", SInt), y("y", SInt);
  const Named r("r", SInt);
  const auto srcTpe = Type::Struct(Sym({"Src"}), {});
  const auto dstTpe = Type::Struct(Sym({"Dst"}), {});
  const auto outTpe = Type::Struct(Sym({"Out"}), {});
  const StructDef srcDef(Sym({"Src"}), {}, {a, b, c}, {}, false);
  const StructDef dstDef(Sym({"Dst"}), {}, {x, y}, {}, false);
  const StructDef outDef(Sym({"Out"}), {}, {r}, {}, false);

  const Named capture("#capture", Type::Ptr(outTpe.widen(), TypeSpace::Global()));
  const Named src("src", srcTpe.widen());
  const Named dst("dst", dstTpe.widen());

  // 305 is unique to reading x then y: swapping gives 503, shifting a slot gives 507.
  Function entry = mkFn("kernel", {Arg(capture, {})}, Unit,
                        {
                            Var(src, std::optional<Expr::Any>{}, true).widen(),
                            Mut(Select({src}, a), Expr::Alias(Term::IntS32Const(3).widen()).widen()).widen(),
                            Mut(Select({src}, b), Expr::Alias(Term::IntS32Const(5).widen()).widen()).widen(),
                            Mut(Select({src}, c), Expr::Alias(Term::IntS32Const(7).widen()).widen()).widen(),
                            Var(dst, Expr::Cast(selectNamed(src).widen(), dstTpe.widen()).widen(), false).widen(),
                            let("scaled") = IntrOp(Mul(Select({dst}, x).widen(), 100_(SInt), SInt)),
                            let("mixed") = IntrOp(Add("scaled"_(SInt), Select({dst}, y).widen(), SInt)),
                            Mut(Select({capture}, r), Expr::Alias("mixed"_(SInt)).widen()).widen(),
                            ret(),
                        },
                        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {srcDef, dstDef, outDef}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto compiled = polyregion::compiler::compile(p, opts, OptLevel::O3);
  INFO(repr(compiled));
  CHECK(compiled.messages == "");
  REQUIRE(compiled.binary != std::nullopt);

  using Catch::Matchers::ContainsSubstring;
  const auto &ir = llvmIrOf(compiled);
  const auto marker = std::string(" = alloca %Src");
  const auto markerPos = ir ^ index_of_slice(marker);
  REQUIRE(markerPos >= 0);
  const auto namePos = ir | take(markerPos) | last_index_of('%');
  REQUIRE(namePos >= 0);
  const auto srcAlloca = ir ^ slice(namePos, markerPos);
  CHECK_THAT(ir, ContainsSubstring("load %Dst, ptr " + srcAlloca));
  CHECK_THAT(ir, !ContainsSubstring("store ptr " + srcAlloca + ", ptr "));
  CHECK_THAT(eventDataOf(compiled, "llvm_to_obj_opt"), ContainsSubstring("store i32 305"));
}

TEST_CASE("a runtime index on a pointer in a select path strides from the loaded pointer", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;

  const Named buf("buf", Type::Ptr(SInt.widen(), TypeSpace::Global())), r("r", SInt);
  const auto outTpe = Type::Struct(Sym({"Out"}), {});
  const StructDef outDef(Sym({"Out"}), {}, {buf, r}, {}, false);

  const Named capture("#capture", Type::Ptr(outTpe.widen(), TypeSpace::Global()));
  const Named i("i", SInt);
  const Term::Select elem(capture, {PathStep::Field("buf").widen(), PathStep::IndexDyn(selectNamed(i).widen()).widen()}, SInt);

  Function entry = mkFn("kernel", {Arg(capture, {})}, Unit,
                        {
                            Var(i, Expr::Alias(Term::IntS32Const(3).widen()).widen(), false).widen(),
                            Mut(Select({capture}, r), Expr::Alias(elem.widen()).widen()).widen(),
                            ret(),
                        },
                        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {outDef}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)";
  auto compiled = polyregion::compiler::compile(p, opts, OptLevel::O3);
  INFO(repr(compiled));
  CHECK(compiled.messages == "");
  REQUIRE(compiled.binary != std::nullopt);

  using Catch::Matchers::ContainsSubstring;
  const auto &ir = llvmIrOf(compiled);
  CHECK_THAT(ir, ContainsSubstring("getelementptr inbounds i32, ptr"));
}

static Program absToCaptureProgram(const Type::Any &tpe, const Term::Any &input) {
  using namespace polyregion::polyast::dsl;

  const Named r("r", tpe);
  const StructDef outDef(Sym({"Out"}), {}, {r}, {}, false);
  const auto outTpe = Type::Struct(Sym({"Out"}), {});
  const Named capture("#capture", Type::Ptr(outTpe.widen(), TypeSpace::Global()));
  const Named x("x", tpe);

  Function entry = mkFn("kernel", {Arg(capture, {})}, Unit,
                        {
                            Var(x, Expr::Alias(input).widen(), true).widen(),
                            let("a") = MathOp(Math::Abs(selectNamed(x).widen(), tpe)),
                            Mut(Select({capture}, r), Expr::Alias("a"_(tpe)).widen()).widen(),
                            ret(),
                        },
                        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  return Program(entry, {}, {outDef}, PassPhase::Initial(), {});
}

TEST_CASE("integral abs emits llvm.abs with its is_int_min_poison operand", "[backend]") {
  polyregion::compiler::initialise();
  const ScopedEnv captureIr(polyregion::env::PolyregionDebug, std::string("1"));
  using namespace polyregion::polyast::dsl;
  using Catch::Matchers::ContainsSubstring;

  struct Case {
    const char *label;
    Type::Any tpe;
    Term::Any input;
    const char *intrinsic;
    const char *folded;
  };
  const auto cases = std::vector<Case>{
      {"s32", SInt.widen(), Term::IntS32Const(-7).widen(), "@llvm.abs.i32", "store i32 7"},
      {"s64", Long.widen(), Term::IntS64Const(-7).widen(), "@llvm.abs.i64", "store i64 7"},
      {"s32-min", SInt.widen(), Term::IntS32Const(INT32_MIN).widen(), "@llvm.abs.i32", "store i32 -2147483648"},
      {"s64-min", Long.widen(), Term::IntS64Const(INT64_MIN).widen(), "@llvm.abs.i64", "store i64 -9223372036854775808"},
  };

  for (const auto &[label, tpe, input, intrinsic, folded] : cases) {
    INFO(label);
    const Program p = absToCaptureProgram(tpe, input);
    polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
    opts.pipelineSpec = "FullOpt(level=0)";
    auto compiled = polyregion::compiler::compile(p, opts, OptLevel::O3);
    INFO(repr(compiled));
    CHECK(compiled.messages == "");
    REQUIRE(compiled.binary != std::nullopt);

    const auto &ir = llvmIrOf(compiled);
    CHECK_THAT(ir, ContainsSubstring(intrinsic));
    CHECK_THAT(ir, ContainsSubstring(std::string(intrinsic) + "(") && ContainsSubstring("i1 false)"));
    CHECK_THAT(eventDataOf(compiled, "llvm_to_obj_opt"), ContainsSubstring(folded));
  }
}

TEST_CASE("a widening struct-to-struct cast is rejected", "[backend]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named a("a", SInt);
  const Named x("x", SInt), y("y", SInt);
  const auto srcTpe = Type::Struct(Sym({"Src"}), {});
  const auto dstTpe = Type::Struct(Sym({"Dst"}), {});
  const StructDef srcDef(Sym({"Src"}), {}, {a}, {}, false);
  const StructDef dstDef(Sym({"Dst"}), {}, {x, y}, {}, false);

  const Named src("src", srcTpe.widen());
  const Named dst("dst", dstTpe.widen());

  Function entry = mkFn("kernel", {}, Unit,
                        {
                            Var(src, std::optional<Expr::Any>{}, true).widen(),
                            Mut(Select({src}, a), Expr::Alias(Term::IntS32Const(3).widen()).widen()).widen(),
                            Var(dst, Expr::Cast(selectNamed(src).widen(), dstTpe.widen()).widen(), false).widen(),
                            ret(),
                        },
                        FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  Program p(entry, {}, {srcDef, dstDef}, PassPhase::Initial(), {});

  polyregion::compiler::Options opts{Target::Object_LLVM_HOST, "native"};
  opts.pipelineSpec = "FullOpt(level=0)";
  REQUIRE_THROWS_WITH(polyregion::compiler::compile(p, opts, OptLevel::O0),
                      Catch::Matchers::ContainsSubstring("would read past the source allocation"));
}

namespace {
static polyregion::polyast::CompileResult compileRawVulkanModule(const std::string &ir, OptLevel opt) {
  polyregion::compiler::initialise();
  llvm::LLVMContext ctx;
  llvm::SMDiagnostic diagnostic;
  auto module = llvm::parseAssemblyString(ir, diagnostic, ctx);
  REQUIRE(module);
  const llvm::Triple triple("spirv-unknown-vulkan-compute");
  polyregion::backend::llvmc::TargetInfo info{
      .triple = triple,
      .layout = {},
      .target = polyregion::backend::llvmc::targetFromTriple(triple),
      .cpu = {},
  };
  return polyregion::backend::llvmc::compileModule(info, opt, false, *module);
}

} // namespace

TEST_CASE("Vulkan lowers a constant aggregate table copy through typed fields", "[backend][spirv][vulkan][aggregate]") {
  const auto compiled = compileRawVulkanModule(R"(
%triple = type { double, double, double }
@idx = internal global i32 2
@out = internal global double 0.0
@table = internal addrspace(1) constant [4 x %triple] [
  %triple {double 1.0, double 2.0, double 3.0},
  %triple {double 4.0, double 5.0, double 6.0},
  %triple {double 7.0, double 8.0, double 9.0},
  %triple {double 10.0, double 11.0, double 12.0}]
declare void @llvm.memcpy.p0.p1.i64(ptr, ptr addrspace(1), i64, i1)
define void @k() #0 {
entry:
  %i = load i32, ptr @idx, align 4
  %elem = getelementptr inbounds [4 x %triple], ptr addrspace(1) @table, i64 0, i32 %i
  %local = alloca %triple, align 8
  call void @llvm.memcpy.p0.p1.i64(ptr %local, ptr addrspace(1) %elem, i64 24, i1 false)
  %f = getelementptr inbounds %triple, ptr %local, i32 0, i32 1
  %v = load double, ptr %f, align 8
  store double %v, ptr @out, align 8
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="256,1,1" }
)",
                                               OptLevel::O0);
  REQUIRE(compiled.binary.has_value());
  polyregion::test::validateSpirvBytes(*compiled.binary, "polyc_const_table");
}

TEST_CASE("Vulkan lowers a type-punned scalar load through a typed field", "[backend][spirv][vulkan][typepun]") {
  const auto compiled = compileRawVulkanModule(R"(
@table = internal constant [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0]
@idx = internal global i32 2
@out = internal global i64 0
define void @k() #0 {
entry:
  %i = load i32, ptr @idx, align 4
  %j = zext i32 %i to i64
  %p = getelementptr inbounds [4 x double], ptr @table, i64 0, i64 %j
  %bits = load i64, ptr %p, align 8
  store i64 %bits, ptr @out, align 8
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="256,1,1" }
)",
                                               OptLevel::O0);
  REQUIRE(compiled.binary.has_value());
  polyregion::test::validateSpirvBytes(*compiled.binary, "polyc_type_pun");
}

TEST_CASE("Vulkan lowers a type-punned scalar store through a typed field", "[backend][spirv][vulkan][typepun]") {
  const auto compiled = compileRawVulkanModule(R"(
@table = internal global [4 x double] zeroinitializer
@bits = internal global i64 4616189618054758400
define void @k() #0 {
entry:
  %p = getelementptr inbounds [4 x double], ptr @table, i64 0, i64 1
  %v = load i64, ptr @bits, align 8
  store i64 %v, ptr %p, align 8
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="256,1,1" }
)",
                                               OptLevel::O0);
  REQUIRE(compiled.binary.has_value());
  polyregion::test::validateSpirvBytes(*compiled.binary, "polyc_type_pun_store");
}

TEST_CASE("Vulkan lowers a type-punned memcpy through a typed field", "[backend][spirv][vulkan][typepun]") {
  const auto compiled = compileRawVulkanModule(R"(
@table = internal constant [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0]
@out = internal global i64 0
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
define void @k() #0 {
entry:
  %p = getelementptr inbounds [4 x double], ptr @table, i64 0, i64 2
  call void @llvm.memcpy.p0.p0.i64(ptr @out, ptr %p, i64 8, i1 false)
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="256,1,1" }
)",
                                               OptLevel::O0);
  REQUIRE(compiled.binary.has_value());
  polyregion::test::validateSpirvBytes(*compiled.binary, "polyc_type_pun_memcpy");
}

TEST_CASE("Vulkan leaves atomic accesses untouched", "[backend][spirv][vulkan][typepun][atomic]") {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(R"(
@v = internal global [2 x double] zeroinitializer
@o = internal global [2 x double] zeroinitializer
define void @k() #0 {
entry:
  %p = getelementptr inbounds [2 x double], ptr @v, i64 0, i64 1
  %q = getelementptr inbounds [2 x double], ptr @o, i64 0, i64 1
  %a = load atomic i64, ptr %p acquire, align 8
  store atomic i64 %a, ptr %q release, align 8
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="256,1,1" }
)",
                                                diagnostic, context);
  REQUIRE(module);
  polyregion::backend::llvmc::normaliseTypePunnedForTest(*module);
  std::string ir;
  llvm::raw_string_ostream out(ir);
  module->print(out, nullptr);
  CHECK(ir.find("load atomic i64") != std::string::npos);
  CHECK(ir.find("store atomic i64") != std::string::npos);
}

TEST_CASE("Vulkan refuses out-of-range constant byte offsets", "[backend][spirv][vulkan][aggregate]") {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(R"(
@t = internal constant [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0]
@o = internal global double 0.0
define void @k() #0 {
entry:
  %p = getelementptr inbounds i8, ptr @t, i64 32
  %v = load double, ptr %p, align 8
  store double %v, ptr @o, align 8
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="256,1,1" }
)",
                                                diagnostic, context);
  REQUIRE(module);
  polyregion::backend::llvmc::normaliseConstantAggregateForTest(*module);
  std::string ir;
  llvm::raw_string_ostream out(ir);
  module->print(out, nullptr);
  CHECK(ir.find("getelementptr inbounds i8, ptr @t, i64 32") != std::string::npos);
  CHECK(ir.find("[4 x double], ptr @t, i32 0, i64 3") == std::string::npos);
}

TEST_CASE("Vulkan maps byte offsets inside scalar fields to the containing field", "[backend][spirv][vulkan][aggregate]") {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(R"(
%S = type { i8, i32, i64 }
@v = internal global i32 0
define void @k() #0 {
entry:
  %p = alloca %S, align 8
  %a = getelementptr i8, ptr %p, i64 4
  store i8 1, ptr %a, align 1
  %b = getelementptr i8, ptr %p, i64 5
  store i8 2, ptr %b, align 1
  %c = getelementptr i8, ptr %p, i64 8
  store i8 3, ptr %c, align 1
  %x = load i32, ptr @v, align 4
  store i32 %x, ptr @v, align 4
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="256,1,1" }
)",
                                                diagnostic, context);
  REQUIRE(module);
  polyregion::backend::llvmc::normaliseConstantAggregateForTest(*module);
  std::string ir;
  llvm::raw_string_ostream out(ir);
  module->print(out, nullptr);
  CHECK(ir.find("getelementptr %S, ptr %p, i32 0, i32 1") != std::string::npos);
  CHECK(ir.find("getelementptr %S, ptr %p, i32 0, i32 1, i32 1") == std::string::npos);
  llvm::LLVMContext reparseContext;
  llvm::SMDiagnostic reparseDiagnostic;
  const auto reparsed = llvm::parseAssemblyString(ir, reparseDiagnostic, reparseContext);
  REQUIRE(reparsed != nullptr);
}

TEST_CASE("Vulkan rewrites f64 copysign without G_FCOPYSIGN", "[backend][spirv][vulkan][intrinsics]") {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(R"(
declare double @llvm.copysign.f64(double, double)
declare i64 @llvm.cttz.i64(i64, i1 immarg)
declare i64 @llvm.umin.i64(i64, i64)
define void @k(double %x, ptr %out) #0 {
entry:
  %r = call double @llvm.copysign.f64(double 1.0, double %x)
  store double %r, ptr %out, align 8
  %t = call i64 @llvm.cttz.i64(i64 1024, i1 true)
  store i64 %t, ptr %out, align 8
  %m = call i64 @llvm.umin.i64(i64 3, i64 4)
  store i64 %m, ptr %out, align 8
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="256,1,1" }
)",
                                                diagnostic, context);
  REQUIRE(module);
  polyregion::backend::llvmc::normaliseVulkanIntrinsicsForTest(*module);
  std::string ir;
  llvm::raw_string_ostream out(ir);
  module->print(out, nullptr);
  CHECK(ir.find("call double @llvm.copysign.f64") == std::string::npos);
  CHECK(ir.find("call i64 @llvm.cttz.i64") == std::string::npos);
  CHECK(ir.find("call i64 @llvm.umin.i64") == std::string::npos);
  CHECK(ir.find("bitcast i64") != std::string::npos);
}

TEST_CASE("Vulkan cttz of zero returns the bit width when zero is not poison", "[backend][spirv][vulkan][intrinsics]") {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  const auto module = llvm::parseAssemblyString(R"(
declare i64 @llvm.cttz.i64(i64, i1 immarg)
define void @k(ptr %out) #0 {
entry:
  %n = call i64 @llvm.cttz.i64(i64 0, i1 false)
  store i64 %n, ptr %out, align 8
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="256,1,1" }
)",
                                                diagnostic, context);
  REQUIRE(module);
  polyregion::backend::llvmc::normaliseVulkanIntrinsicsForTest(*module);
  std::string ir;
  llvm::raw_string_ostream out(ir);
  module->print(out, nullptr);
  CAPTURE(ir);
  CHECK(ir.find("call i64 @llvm.cttz.i64") == std::string::npos);
  CHECK(ir.find("i64 64") != std::string::npos);
}

TEST_CASE("Vulkan f64 modules preserve signed zero inf and nan", "[backend][spirv][vulkan][floatcontrols]") {
  const auto compiled = compileRawVulkanModule(R"(
@out = internal global double 0.0
define void @k() #0 {
entry:
  %a = load double, ptr @out, align 8
  %b = fadd double %a, 1.0
  store double %b, ptr @out, align 8
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="256,1,1" }
)",
                                               OptLevel::O0);
  REQUIRE(compiled.binary.has_value());
  const auto instructions = spirvInstructions(spirvWords(std::string(compiled.binary->begin(), compiled.binary->end())));
  const auto has = [&](const auto &p) { return instructions ^ exists(p); };
  CHECK(has([](const auto &x) { return (x[0] & 0xFFFFu) == spv::OpCapability && x[1] == spv::CapabilitySignedZeroInfNanPreserve; }));
  CHECK(has([](const auto &x) {
    return (x[0] & 0xFFFFu) == spv::OpExecutionMode && x[2] == spv::ExecutionModeSignedZeroInfNanPreserve && x[3] == 64;
  }));
  CHECK_FALSE(has([](const auto &x) {
    return (x[0] & 0xFFFFu) == spv::OpExecutionMode && x[2] == spv::ExecutionModeSignedZeroInfNanPreserve && x[3] == 32;
  }));
  polyregion::test::validateSpirvBytes(*compiled.binary, "polyc_float_controls");
}

TEST_CASE("Vulkan entry with term captures gains a capture root", "[backend][spirv][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named data("data", Type::Ptr(Type::IntS32(), TypeSpace::Global()));
  const Named count("count", Type::IntS32());
  const Function entry(FunctionDecl(Sym({"kernel"}), {}, std::optional<Arg>{}, {}, {}, {Arg(data, {}), Arg(count, {})}, Type::Unit0(),
                                    FunctionAffinity::Offload()),
                       {Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()}, FunctionVisibility::Exported(),
                       FunctionFpMode::Relaxed(), CallConvention::OffloadEntry().widen());
  const auto staged = polyregion::compiler::stage(
      Program(entry, {}, {}, PassPhase::Initial(), {}),
      {Target::Object_LLVM_SPIRV_GLCompute, "", "PartialEval(canonicaliseAddresses=true);TermCaptureRoot;ArenaView;RegionRespace"});
  REQUIRE(staged.error.empty());
  REQUIRE(staged.program.has_value());
  REQUIRE(staged.program->entry.has_value());
  const auto &decl = staged.program->entry->decl;
  bool root = false;
  for (const auto &arg : decl.args)
    if (arg.named.symbol == polyregion::conventions::CaptureArg) root = true;
  CHECK(root);
  CHECK(decl.termCaptures.empty());
}

TEST_CASE("Vulkan reports term captures that lack a capture root", "[backend][spirv][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named data("data", Type::Ptr(Type::IntS32(), TypeSpace::Global()));
  const Function entry(
      FunctionDecl(Sym({"kernel"}), {}, std::optional<Arg>{}, {}, {}, {Arg(data, {})}, Type::Unit0(), FunctionAffinity::Offload()),
      {Return(Expr::Alias(Term::Unit0Const().widen()).widen()).widen()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(),
      CallConvention::OffloadEntry().widen());
  const auto staged = polyregion::compiler::stage(Program(entry, {}, {}, PassPhase::Initial(), {}),
                                                  {Target::Object_LLVM_SPIRV_GLCompute, "", "PartialEval(canonicaliseAddresses=true)"});
  CHECK_THAT(staged.error, Catch::Matchers::ContainsSubstring("capture root"));
}

TEST_CASE("Vulkan bool locals use the physical i8 representation", "[backend][spirv][vulkan][bool]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Named flag("flag", Type::Bool1());
  const Named out("out", Type::Ptr(Type::IntS64(), TypeSpace::Global()));
  const Named word("word", Type::IntS64());
  const Function entry =
      mkFn("kernel", {Arg(out, {})}, Type::Unit0(),
           {Var(flag, Expr::Alias(Term::Bool1Const(false).widen()).widen(), false).widen(),
            Mut(Term::Select(out, {PathStep::Deref().widen()}, Type::Bool1()), Expr::Alias(selectNamed(flag).widen()).widen()).widen(),
            Var(word, Expr::Cast(Term::Unit0Const().widen(), Type::IntS64()).widen(), false).widen(),
            Stmt::Update(selectNamed(out), Term::IntS32Const(1).widen(), selectNamed(word).widen()).widen(), ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), /*offloadEntry*/ true);
  const auto staged =
      polyregion::compiler::stage(Program(entry, {}, {}, PassPhase::Initial(), {}), {Target::Object_LLVM_SPIRV_GLCompute, ""});
  REQUIRE(staged.program);
  using polyregion::backend::details::CodeGen;
  using Backend = polyregion::backend::LLVMBackend;
  Backend::Options opts{Backend::Target::SPIRV_GLCompute, ""};
  CodeGen cg(opts, "program");
  auto [err, ir] = cg.transform(*staged.program, {});
  INFO(ir);
  REQUIRE_FALSE(err);
  CHECK_FALSE(ir.find("store i1 ") != std::string::npos);
  CHECK_FALSE(ir.find("load i1 ") != std::string::npos);
}

TEST_CASE("Vulkan drops dead aggregate zeroing before translation", "[backend][spirv][vulkan][aggregate]") {
  const auto compiled = compileRawVulkanModule(R"(
%pair = type { double, double }
declare void @llvm.lifetime.start.p0(ptr)
declare void @llvm.lifetime.end.p0(ptr)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
define void @k() #0 {
  %s = alloca %pair, align 8
  call void @llvm.lifetime.start.p0(ptr %s)
  call void @llvm.memset.p0.i64(ptr align 8 %s, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.end.p0(ptr %s)
  ret void
}
attributes #0 = { "hlsl.shader"="compute" "hlsl.numthreads"="256,1,1" }
)",
                                               OptLevel::O0);
  REQUIRE(compiled.binary);
  polyregion::test::validateSpirvBytes(*compiled.binary, "polyc_dead_zeroing");
}

TEST_CASE("dead aggregate cleanup keeps a memcpy that reads the slot", "[backend][spirv][aggregate]") {
  llvm::LLVMContext ctx;
  llvm::SMDiagnostic diagnostic;
  auto module = llvm::parseAssemblyString(R"(
declare void @llvm.lifetime.start.p0(i64, ptr)
declare void @llvm.lifetime.end.p0(i64, ptr)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

define void @copy_after_fill(ptr %g, ptr %out) {
  %s = alloca [16 x i8], align 8
  call void @llvm.lifetime.start.p0(i64 16, ptr %s)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %s, ptr align 8 %g, i64 16, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %out, ptr align 8 %s, i64 16, i1 false)
  call void @llvm.lifetime.end.p0(i64 16, ptr %s)
  ret void
}

define void @zero_then_copy(ptr %out) {
  %s = alloca [16 x i8], align 8
  call void @llvm.lifetime.start.p0(i64 16, ptr %s)
  call void @llvm.memset.p0.i64(ptr align 8 %s, i8 0, i64 16, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %out, ptr align 8 %s, i64 16, i1 false)
  call void @llvm.lifetime.end.p0(i64 16, ptr %s)
  ret void
}
)",
                                          diagnostic, ctx);
  REQUIRE(module);
  polyregion::backend::llvmc::dropDeadAggregateZeroing(*module);
  std::string ir;
  llvm::raw_string_ostream out(ir);
  module->print(out, nullptr);
  CHECK(ir.find("llvm.memcpy") != std::string::npos);
  CHECK(ir.find("ptr align 8 %s, ptr align 8 %g") != std::string::npos);
}

TEST_CASE("a field select through a pointer to a non-struct names the pointee in its diagnostic", "[backend][pointer]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const auto intPtr = Type::Ptr(Type::Ptr(Type::IntS32(), TypeSpace::Global()), TypeSpace::Global()).widen();
  const Named p("p", intPtr);
  const Function entry =
      mkFn("kernel", {Arg(p, {})}, Type::Unit0(),
           {Mut(Term::Select(p, {PathStep::Field("a").widen()}, Type::IntS32()), Expr::Alias(Term::IntS32Const(1).widen()).widen()).widen(),
            ret()},
           FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  CHECK_THROWS_WITH(
      polyregion::compiler::compile(Program(entry, {}, {}, PassPhase::Initial(), {}), {Target::Object_LLVM_HOST, "native"}, OptLevel::O0),
      Catch::Matchers::ContainsSubstring("pointer to non-struct type " + to_string(Type::IntS32())));
}

TEST_CASE("Vulkan stops lowering an entry body after a return", "[backend][vulkan]") {
  polyregion::compiler::initialise();
  using namespace polyregion::polyast::dsl;

  const Sym pairSym({"Pair"});
  const auto pair = Type::Struct(pairSym, {}).widen();
  const StructDef pairDef(pairSym, {}, {Named("a", Type::IntS32()), Named("b", Type::IntS32())}, {}, false);
  const Named out("out", Type::Ptr(pair, TypeSpace::Global()));
  const auto store = [&](const char *field, int32_t value) {
    return Mut(Term::Select(out, {PathStep::Field(field).widen()}, Type::IntS32()), Expr::Alias(Term::IntS32Const(value).widen()).widen())
        .widen();
  };
  const Function entry = mkFn("kernel", {Arg(out, {})}, Type::Unit0(), {store("a", 1), ret(), store("b", 2)},
                              FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), true);
  const ScopedEnv debug(polyregion::env::PolyregionDebug, std::string("1"));
  polyregion::backend::LLVMBackend backend({.target = polyregion::backend::LLVMBackend::Target::SPIRV_GLCompute, .arch = ""});
  const auto compiled = backend.compileProgram(Program(entry, {}, {pairDef}, PassPhase::Initial(), {}), OptLevel::O0);
  INFO(repr(compiled));
  CHECK(compiled.binary);
}
