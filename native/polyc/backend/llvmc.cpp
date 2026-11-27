#include "llvmc.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/RuntimeLibcallInfo.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"

#define SPV_ENABLE_UTILITY_CODE
#include "spirv/unified1/GLSL.std.450.h"
#include "spirv/unified1/spirv.hpp"
#undef SPV_ENABLE_UTILITY_CODE

namespace llvm {
class Module;
// XXX SPIRVTranslate is `extern "C"` in lib/Target/SPIRV/SPIRVAPI.cpp but lacks a public header.
extern "C" bool SPIRVTranslate(Module *M, std::string &SpirvObj, std::string &ErrMsg, const std::vector<std::string> &AllowExtNames,
                               llvm::CodeGenOptLevel OLevel, llvm::Triple TargetTriple);
} // namespace llvm
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LLVMRemarkStreamer.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/InitializePasses.h"
#include "llvm/Linker/Linker.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Object/ELF.h"
#include "llvm/Pass.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Target/TargetLoweringObjectFile.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/SubtargetFeature.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/IPO.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"
#include "llvm/Transforms/IPO/GlobalDCE.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/DCE.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/InferAddressSpaces.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Utils/BypassSlowDivision.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Vectorize/LoopVectorize.h"
#include "llvm/Transforms/Vectorize/SLPVectorizer.h"

#include "aspartame/all.hpp"
#include "aspartame/ext/llvm.hpp"

#include "polyregion/dl.h"
#include "polyregion/env_keys.h"
#include "polyregion/llvm_utils.hpp"

#include "compiler.h"
#include "lld_lite.h"
#include "llvm_nvptx.h"

using namespace polyregion;
using namespace aspartame;
using namespace ::backend;

llvm::Triple llvmc::defaultHostTriple() { return llvm::Triple(llvm::sys::getProcessTriple()); }

const llvmc::CpuInfo &llvmc::hostCpuInfo() {
  // XXX This is cached because host CPU can never change (hopefully!) at runtime.
  static std::optional<llvmc::CpuInfo> hostCpuInfo = {};
  static std::once_flag once;
  std::call_once(once, [] {
    // NOLINTNEXTLINE(misc-const-correctness)
    auto hostFeatures = llvm::sys::getHostCPUFeatures();
#ifdef __riscv
    // QEMU's riscv_hwprobe emulation can omit floating-point extensions even
    // though the running process ABI requires them. The binary could not
    // execute correctly without these ABI-mandated features, so restore them
    // from the compiler's RISC-V ABI macros.
  #if defined(__riscv_float_abi_double)
    hostFeatures["f"] = true;
    hostFeatures["d"] = true;
  #elif defined(__riscv_float_abi_single)
    hostFeatures["f"] = true;
  #endif
#endif
    // XXX QEMU riscv_hwprobe emulation can report 'v' without the zve* bits it implies
    const bool hasV = hostFeatures.lookup("v");
    const auto triple = defaultHostTriple();
    const std::unique_ptr<llvm::MCSubtargetInfo> sti(targetFromTriple(triple)->createMCSubtargetInfo(triple, "", ""));
    const auto known = sti->getAllProcessorFeatures();
    llvm::SubtargetFeatures Features;
    for (const auto &F : hostFeatures) {
      if (hasV && !F.second && F.first().starts_with("zve")) continue;
#if LLVM_VERSION_MAJOR >= 23
      if (llvm::none_of(known, [&](const auto &kv) { return F.first() == kv.key(); })) continue;
#else
      if (llvm::none_of(known, [&](const auto &kv) { return F.first() == kv.Key; })) continue;
#endif
      Features.AddFeature(F.first(), F.second);
    }
    hostCpuInfo = {.uArch = llvm::sys::getHostCPUName().str(), .features = Features.getString()};
  });
  assert(hostCpuInfo && "Host CPU info not valid");
  return *hostCpuInfo;
}

const llvm::Target *llvmc::targetFromTriple(const llvm::Triple &triple) {
  llvm::Triple triple0 = triple; // XXX lookup might modify triple (!?)
  std::string targetError;
  const auto *TheTarget = llvm::TargetRegistry::lookupTarget("", triple0, targetError);
  if (!targetError.empty() || !TheTarget) {
    throw std::logic_error("Target lookup failed: " + targetError);
  }
  return TheTarget;
}

llvm::DataLayout llvmc::TargetInfo::resolveDataLayout() const {
  if (layout) return *layout;
  if (target) {
    const std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(triple, cpu.uArch, cpu.features, {}, {}));
    return tm->createDataLayout();
  } else {
    throw std::logic_error(triple.str() + " does not have a known layout or a registered LLVM target.");
  }
}

void llvmc::initialise() {

  // Initialize targets first, so that --version shows registered targets.
  llvm::InitializeAllTargets();
  llvm::InitializeAllTargetMCs();
  llvm::InitializeAllAsmPrinters();
  llvm::InitializeAllAsmParsers();

  static const bool nvptxShortPointers = [] {
    auto *option = llvm::cl::getRegisteredOptions().lookup("nvptx-short-ptr");
    if (!option || option->addOccurrence(0, "nvptx-short-ptr", "true")) throw std::logic_error("unable to enable NVPTX short pointers");
    return true;
  }();
  (void)nvptxShortPointers;

  // Initialize codegen and IR passes used by llc so that the -print-after,
  // -print-before, and -stop-after options work.
  auto *r = llvm::PassRegistry::getPassRegistry();
  initializeCore(*r);
  initializeCodeGen(*r);
  initializeLoopStrengthReducePass(*r);
  initializeLowerIntrinsicsPass(*r);
  initializeUnreachableBlockElimLegacyPassPass(*r);
  initializeConstantHoistingLegacyPassPass(*r);
  initializeScalarOpts(*r);
  initializeVectorization(*r);
  initializeScalarizeMaskedMemIntrinLegacyPassPass(*r);
  initializeExpandReductionsPass(*r);
  initializeTransformUtils(*r);
  initializeReplaceWithVeclibLegacyPass(*r);
}

/// Set function attributes of function \p F based on CPU, Features, and command
/// line flags.
static void setFunctionAttributes(llvm::StringRef CPU, llvm::StringRef Features, llvm::Function &F, bool useUnsafeMath) {
  auto &Ctx = F.getContext();
  const llvm::AttributeList Attrs = F.getAttributes();
  llvm::AttrBuilder NewAttrs(Ctx);

  // XXX overwrite, not merge: vendor bitcode pins gfx9/sm_<N> attrs that conflict with the
  // kernel target (e.g. wavefrontsize32 vs 64) and produce illegal-instruction kernels.
  if (!CPU.empty()) {
    F.removeFnAttr("target-cpu");
    NewAttrs.addAttribute("target-cpu", CPU);
  }
  if (!Features.empty()) {
    F.removeFnAttr("target-features");
    NewAttrs.addAttribute("target-features", Features);
  }

  const llvm::DenormalMode::DenormalModeKind DenormKind = llvm::DenormalMode::DenormalModeKind::IEEE;
  NewAttrs.addAttribute("denormal-fp-math", llvm::DenormalMode(DenormKind, DenormKind).str());
  NewAttrs.addAttribute("denormal-fp-math-f32", llvm::DenormalMode(DenormKind, DenormKind).str());

  // XXX gate these on Ofast - they invite the optimiser to reorder/drop FP ops, which at -O>0 on
  // NVPTX/AMDGCN can miscompile precision-sensitive math (e.g. inlined libdevice sin/cos argument
  // reduction) into bad indices and OOB device writes. Match the TargetOptions branches below.
  if (useUnsafeMath) {
    NewAttrs.addAttribute("unsafe-fp-math", "true");
    NewAttrs.addAttribute("no-infs-fp-math", "true");
    NewAttrs.addAttribute("no-signed-zeros-fp-math", "true");
  }
  //  NewAttrs.addAttribute("amdgpu-early-inline-all", "true");
  //  NewAttrs.addAttribute("amdgpu-function-calls", "true");

  // Let NewAttrs override Attrs.
  F.setAttributes(Attrs.addFnAttributes(Ctx, NewAttrs));
}

Pair<Opt<std::string>, std::string> llvmc::verifyModule(const llvm::Module &mod) {
  std::string err;
  llvm::raw_string_ostream errOut(err);
  if (llvm::verifyModule(mod, &errOut)) {
    return {errOut.str(), "Fail: module failed verification\n" + errOut.str()};
  } else {
    return {{}, "Success: module passed verification"};
  }
}

// Rewrite `OpConstantNull %int %id` -> `OpConstant %int %id 0...0`. Intel IGC mis-handles
// OpConstantNull when used as a scalar integer constant (the structure-member index of
// OpInBoundsPtrAccessChain, an OpIAdd operand, etc.) even though SPIR-V semantically treats
// it as a zero of the given integer type (Khronos SPIRV-Headers#50, still open). We catch
// every integer width; pointer/null OpConstantNull entries are left alone.
static std::string patchSpirvConstantNull(std::string spv) {
  if (spv.size() < 5 * sizeof(uint32_t)) return spv;
  const auto *src = reinterpret_cast<const uint32_t *>(spv.data());
  const size_t nWords = spv.size() / sizeof(uint32_t);
  const auto opcode = [](uint32_t inst) { return static_cast<uint16_t>(inst & 0xFFFF); };
  const auto wcount = [](uint32_t inst) { return static_cast<uint16_t>(inst >> 16); };
  std::unordered_map<uint32_t, uint32_t> intTypeWidth;
  bool needsRewrite = false;
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]);
    if (wc == 0 || i + wc > nWords) return spv;
    if (opcode(src[i]) == spv::OpTypeInt && wc == 4) intTypeWidth[src[i + 1]] = src[i + 2];
    else if (opcode(src[i]) == spv::OpConstantNull && wc == 3 && intTypeWidth.contains(src[i + 1])) needsRewrite = true;
    i += wc;
  }
  if (!needsRewrite) return spv;
  std::vector<uint32_t> out(src, src + 5);
  out.reserve(nWords + 16);
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]);
    const auto it = (opcode(src[i]) == spv::OpConstantNull && wc == 3) ? intTypeWidth.find(src[i + 1]) : intTypeWidth.end();
    if (it != intTypeWidth.end()) {
      const uint32_t literalWords = (it->second + 31U) / 32U;
      out.push_back(((3U + literalWords) << 16) | spv::OpConstant);
      out.push_back(src[i + 1]);
      out.push_back(src[i + 2]);
      for (uint32_t w = 0; w < literalWords; ++w)
        out.push_back(0U);
    } else out.insert(out.end(), src + i, src + i + wc);
    i += wc;
  }
  return {reinterpret_cast<const char *>(out.data()), out.size() * sizeof(uint32_t)};
}

// LLVM's SPIR-V translator can fold an integer truncation into an integer operation without converting its
// operands first (observed in oneDPL's reduce-then-scan kernels), producing e.g.
//   %bad = OpBitwiseAnd %uint %ulong_value %uint_255
// The LLVM module is valid before translation, but the resulting SPIR-V is not.
// Restore narrowing conversions immediately before integer operations whose value operands must match the result
// width. Shift amounts are allowed to differ, so only their base operand is normalised. Leave widening and unknown
// definitions untouched: the required extension signedness cannot be inferred here.
std::string llvmc::normaliseSpirvNarrowIntegerOperands(std::string spv) {
  if (spv.size() < 5 * sizeof(uint32_t) || spv.size() % sizeof(uint32_t) != 0) return spv;
  const auto *src = reinterpret_cast<const uint32_t *>(spv.data());
  const size_t nWords = spv.size() / sizeof(uint32_t);
  const auto opcode = [](uint32_t inst) { return static_cast<uint16_t>(inst & 0xFFFF); };
  const auto wcount = [](uint32_t inst) { return static_cast<uint16_t>(inst >> 16); };
  // Pair of {instruction value operands, operands constrained to the result type}.
  const auto operandShape = [](const uint16_t op) -> std::pair<uint32_t, uint32_t> {
    switch (op) {
      case spv::OpIAdd:
      case spv::OpISub:
      case spv::OpIMul:
      case spv::OpUDiv:
      case spv::OpSDiv:
      case spv::OpUMod:
      case spv::OpSRem:
      case spv::OpSMod:
      case spv::OpBitwiseAnd:
      case spv::OpBitwiseOr:
      case spv::OpBitwiseXor: return {2, 2};
      case spv::OpShiftRightLogical:
      case spv::OpShiftRightArithmetic:
      case spv::OpShiftLeftLogical: return {2, 1};
      case spv::OpSNegate:
      case spv::OpNot: return {1, 1};
      default: return {0, 0};
    }
  };

  struct IntShape {
    uint32_t width;
    uint32_t lanes;
  };
  std::unordered_map<uint32_t, IntShape> intShapes;
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]);
    if (wc == 0 || i + wc > nWords) return spv;
    if (opcode(src[i]) == spv::OpTypeInt && wc == 4) intShapes.emplace(src[i + 1], IntShape{.width = src[i + 2], .lanes = 1});
    i += wc;
  }
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]);
    if (opcode(src[i]) == spv::OpTypeVector && wc == 4)
      if (const auto component = intShapes.find(src[i + 2]); component != intShapes.end())
        intShapes.emplace(src[i + 1], IntShape{.width = component->second.width, .lanes = src[i + 3]});
    i += wc;
  }

  std::unordered_map<uint32_t, uint32_t> valueTypes;
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]);
    bool hasResult = false, hasResultType = false;
    spv::HasResultAndType(static_cast<spv::Op>(opcode(src[i])), &hasResult, &hasResultType);
    if (hasResult && hasResultType && wc >= 3 && intShapes.contains(src[i + 1])) valueTypes[src[i + 2]] = src[i + 1];
    i += wc;
  }

  uint32_t nextId = src[3];
  bool changed = false;
  std::vector<uint32_t> out(src, src + 5);
  out.reserve(nWords + 16);
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]), op = opcode(src[i]);
    const auto [operandCount, constrainedCount] = operandShape(op);
    if (operandCount != 0 && wc == 3 + operandCount && intShapes.contains(src[i + 1])) {
      uint32_t operands[2] = {src[i + 3], operandCount == 2 ? src[i + 4] : 0};
      for (uint32_t operandIndex = 0; operandIndex < constrainedCount; ++operandIndex) {
        uint32_t &operand = operands[operandIndex];
        const auto found = valueTypes.find(operand);
        if (found == valueTypes.end() || found->second == src[i + 1]) continue;
        const auto &source = intShapes.at(found->second);
        const auto &result = intShapes.at(src[i + 1]);
        if (source.lanes != result.lanes || source.width <= result.width) continue;
        const uint32_t converted = nextId++;
        out.push_back((4U << 16) | spv::OpUConvert);
        out.push_back(src[i + 1]);
        out.push_back(converted);
        out.push_back(operand);
        operand = converted;
        changed = true;
      }
      out.push_back(src[i]);
      out.push_back(src[i + 1]);
      out.push_back(src[i + 2]);
      out.push_back(operands[0]);
      if (operandCount == 2) out.push_back(operands[1]);
    } else out.insert(out.end(), src + i, src + i + wc);
    i += wc;
  }
  if (!changed) return spv;
  out[3] = nextId;
  return {reinterpret_cast<const char *>(out.data()), out.size() * sizeof(uint32_t)};
}

static std::string lowerSpirvControlBarrierCalls(std::string spv) {
  constexpr std::string_view stubName = "_Z22__spirv_ControlBarrierjjj";
  if (spv.size() < 5 * sizeof(uint32_t)) return spv;
  const auto *src = reinterpret_cast<const uint32_t *>(spv.data());
  const size_t nWords = spv.size() / sizeof(uint32_t);
  const auto opcode = [](uint32_t inst) { return static_cast<uint16_t>(inst & 0xFFFF); };
  const auto wcount = [](uint32_t inst) { return static_cast<uint16_t>(inst >> 16); };
  uint32_t stub = 0;
  size_t linkages = 0;
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]);
    if (wc == 0 || i + wc > nWords) return spv;
    if (opcode(src[i]) == spv::OpName && wc >= 3 && std::string_view(reinterpret_cast<const char *>(&src[i + 2])) == stubName)
      stub = src[i + 1];
    if (opcode(src[i]) == spv::OpDecorate && wc >= 3 && src[i + 2] == spv::DecorationLinkageAttributes) ++linkages;
    i += wc;
  }
  if (stub == 0) return spv;

  std::vector<uint32_t> out(src, src + 5);
  out.reserve(nWords);
  bool inStub = false;
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]), op = opcode(src[i]);
    if (op == spv::OpFunction && src[i + 2] == stub) inStub = true;
    const bool drop = inStub || (op == spv::OpName && src[i + 1] == stub) || (op == spv::OpDecorate && src[i + 1] == stub)
                      || (linkages == 1 && op == spv::OpCapability && src[i + 1] == spv::CapabilityLinkage);
    if (op == spv::OpFunctionCall && wc == 7 && src[i + 3] == stub) {
      out.push_back((4U << 16) | spv::OpControlBarrier);
      out.insert(out.end(), src + i + 4, src + i + 7);
    } else if (!drop) out.insert(out.end(), src + i, src + i + wc);
    if (op == spv::OpFunctionEnd) inStub = false;
    i += wc;
  }
  return {reinterpret_cast<const char *>(out.data()), out.size() * sizeof(uint32_t)};
}

static std::string declareSpirvNarrowAccess(std::string spv) {
  if (spv.size() < 5 * sizeof(uint32_t)) return spv;
  const auto *src = reinterpret_cast<const uint32_t *>(spv.data());
  const size_t nWords = spv.size() / sizeof(uint32_t);
  const auto opcode = [](uint32_t inst) { return static_cast<uint16_t>(inst & 0xFFFF); };
  const auto wcount = [](uint32_t inst) { return static_cast<uint16_t>(inst >> 16); };
  constexpr uint32_t narrow8 = 1, narrow16 = 2;
  std::unordered_map<uint32_t, uint32_t> scalarBits;
  std::unordered_map<uint32_t, std::vector<uint32_t>> children;
  std::unordered_map<uint32_t, uint32_t> pointee;
  std::unordered_set<uint32_t> declared;
  std::unordered_set<std::string_view> extensions;
  std::vector<std::pair<uint32_t, uint32_t>> blocks;
  size_t capabilitiesEnd = 0;
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]), op = opcode(src[i]);
    if (wc == 0 || i + wc > nWords) return spv;
    switch (op) {
      case spv::OpCapability:
        declared.insert(src[i + 1]);
        capabilitiesEnd = i + wc;
        break;
      case spv::OpExtension: extensions.insert(reinterpret_cast<const char *>(&src[i + 1])); break;
      case spv::OpTypeInt:
      case spv::OpTypeFloat:
        scalarBits[src[i + 1]] = [&]() -> uint32_t {
          if (src[i + 2] == 8) return narrow8;
          if (src[i + 2] == 16) return narrow16;
          return 0;
        }();
        break;
      case spv::OpTypeVector:
      case spv::OpTypeArray:
      case spv::OpTypeRuntimeArray: children[src[i + 1]] = {src[i + 2]}; break;
      case spv::OpTypeStruct: children[src[i + 1]] = std::vector<uint32_t>(src + i + 2, src + i + wc); break;
      case spv::OpTypePointer: pointee[src[i + 1]] = src[i + 3]; break;
      case spv::OpVariable:
        if (src[i + 3] == spv::StorageClassStorageBuffer || src[i + 3] == spv::StorageClassUniform)
          blocks.emplace_back(src[i + 1], src[i + 3]);
        break;
      default: break;
    }
    i += wc;
  }
  if (capabilitiesEnd == 0) return spv;

  const auto narrowBits = [&](const auto &self, uint32_t type) -> uint32_t {
    if (const auto scalar = scalarBits.find(type); scalar != scalarBits.end()) return scalar->second;
    uint32_t bits = 0;
    if (const auto composite = children.find(type); composite != children.end())
      for (const uint32_t child : composite->second)
        bits |= self(self, child);
    return bits;
  };
  std::vector<uint32_t> add;
  std::vector<std::string_view> addExtensions;
  const auto require = [&](uint32_t capability, std::string_view extension) {
    if (declared.insert(capability).second) add.push_back(capability);
    if (!(extensions ^ contains(extension)) && !(addExtensions ^ contains(extension))) addExtensions.push_back(extension);
  };
  for (const auto &[pointerType, storageClass] : blocks) {
    const auto target = pointee.find(pointerType);
    if (target == pointee.end()) continue;
    const bool uniform = storageClass == spv::StorageClassUniform;
    const uint32_t bits = narrowBits(narrowBits, target->second);
    if (bits & narrow8)
      require(uniform ? spv::CapabilityUniformAndStorageBuffer8BitAccess : spv::CapabilityStorageBuffer8BitAccess, "SPV_KHR_8bit_storage");
    if (bits & narrow16)
      require(uniform ? spv::CapabilityUniformAndStorageBuffer16BitAccess : spv::CapabilityStorageBuffer16BitAccess,
              "SPV_KHR_16bit_storage");
  }
  if (add.empty()) return spv;
  std::vector<uint32_t> out(src, src + capabilitiesEnd);
  for (const uint32_t capability : add) {
    out.push_back((2U << 16) | spv::OpCapability);
    out.push_back(capability);
  }
  for (const auto extension : addExtensions) {
    const size_t words = (extension.size() / sizeof(uint32_t)) + 1;
    out.push_back(static_cast<uint32_t>((1 + words) << 16) | spv::OpExtension);
    const size_t at = out.size();
    out.resize(at + words, 0);
    std::memcpy(&out[at], extension.data(), extension.size());
  }
  out.insert(out.end(), src + capabilitiesEnd, src + nWords);
  return {reinterpret_cast<const char *>(out.data()), out.size() * sizeof(uint32_t)};
}

static std::vector<std::string> spirvNarrowAccessFeatures(const std::string &spv) {
  std::vector<std::string> out;
  if (spv.size() < 5 * sizeof(uint32_t)) return out;
  const auto *words = reinterpret_cast<const uint32_t *>(spv.data());
  const size_t nWords = spv.size() / sizeof(uint32_t);
  const std::pair<uint32_t, const char *> tags[] = {{spv::CapabilityStorageBuffer8BitAccess, "storage8"},
                                                    {spv::CapabilityStorageBuffer16BitAccess, "storage16"},
                                                    {spv::CapabilityUniformAndStorageBuffer8BitAccess, "uniform8"},
                                                    {spv::CapabilityUniformAndStorageBuffer16BitAccess, "uniform16"}};
  for (size_t i = 5; i < nWords && static_cast<uint16_t>(words[i] & 0xFFFF) == spv::OpCapability; i += words[i] >> 16)
    for (const auto &[capability, tag] : tags)
      if (words[i + 1] == capability) out.emplace_back(tag);
  return out;
}

// the Vulkan/GLSL memory model assumes distinct OpVariables don't alias unless decorated Aliased. the arena
// binds ONE VkBuffer to all typed views, so they genuinely alias - without the decoration an optimiser may
// reorder a store past a load at the same byte (type-punning: std::list node membuf, widened tails).
// decorate every StorageBuffer Aliased; it can only forbid an optimisation, so it is conservatively correct
static std::string patchSpirvAliased(std::string spv) {
  if (spv.size() < 5 * sizeof(uint32_t)) return spv;
  const auto *src = reinterpret_cast<const uint32_t *>(spv.data());
  const size_t nWords = spv.size() / sizeof(uint32_t);
  const auto opcode = [](uint32_t inst) { return static_cast<uint16_t>(inst & 0xFFFF); };
  const auto wcount = [](uint32_t inst) { return static_cast<uint16_t>(inst >> 16); };
  std::vector<uint32_t> ssboVars;
  std::unordered_set<uint32_t> aliased;
  size_t lastDecorEnd = 0; // word index just past the last annotation instruction (decorations go here)
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]), op = opcode(src[i]);
    if (wc == 0 || i + wc > nWords) return spv;
    if (op == spv::OpDecorate || op == spv::OpMemberDecorate || op == spv::OpDecorationGroup || op == spv::OpGroupDecorate
        || op == spv::OpGroupMemberDecorate)
      lastDecorEnd = i + wc;
    if (op == spv::OpDecorate && wc >= 3 && src[i + 2] == spv::DecorationAliased) aliased.insert(src[i + 1]);
    if (op == spv::OpVariable && wc >= 4 && src[i + 3] == spv::StorageClassStorageBuffer) ssboVars.push_back(src[i + 2]);
    i += wc;
  }
  std::vector<uint32_t> add;
  for (const uint32_t id : ssboVars)
    if (aliased.insert(id).second) {
      add.push_back((3U << 16) | spv::OpDecorate);
      add.push_back(id);
      add.push_back(spv::DecorationAliased);
    }
  if (add.empty() || lastDecorEnd == 0) return spv;
  std::vector<uint32_t> out(src, src + lastDecorEnd);
  out.insert(out.end(), add.begin(), add.end());
  out.insert(out.end(), src + lastDecorEnd, src + nWords);
  return {reinterpret_cast<const char *>(out.data()), out.size() * sizeof(uint32_t)};
}

// make the work-group size host-settable. the backend reads it via the WorkgroupSize built-in, which the LLVM
// SPIR-V backend emits as an Input variable - invalid, the built-in must decorate a constant. rewrite it into a
// spec-constant composite (SpecId 0/1/2, defaults from the LocalSize literal) decorated WorkgroupSize, redirect
// each load to it via OpCopyObject (same word count, no id substitution), and drop the variable + LocalSize. the
// runtime already supplies spec constants 0/1/2, so the host sets the group size at pipeline creation
std::string llvmc::patchSpirvWorkgroupSpecConstant(std::string spv) {
  if (spv.size() < 5 * sizeof(uint32_t)) return spv;
  const auto *src = reinterpret_cast<const uint32_t *>(spv.data());
  const size_t nWords = spv.size() / sizeof(uint32_t);
  const auto opcode = [](uint32_t x) { return static_cast<uint16_t>(x & 0xFFFF); };
  const auto wcount = [](uint32_t x) { return static_cast<uint16_t>(x >> 16); };
  const auto declaration = [](uint16_t op) {
    return (op >= spv::OpTypeVoid && op <= spv::OpTypeForwardPointer) || (op >= spv::OpConstantTrue && op <= spv::OpSpecConstantOp)
           || op == spv::OpVariable || op == spv::OpUndef;
  };

  uint32_t wgVar = 0, uintTy = 0, v3uintTy = 0, defaults[3] = {0, 0, 0};
  size_t execModeIdx = 0, lastDecorEnd = 0, firstDeclaration = 0, funcStart = 0;
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]), op = opcode(src[i]);
    if (wc == 0 || i + wc > nWords) return spv;
    if (op == spv::OpDecorate && wc == 4 && src[i + 2] == spv::DecorationBuiltIn && src[i + 3] == spv::BuiltInWorkgroupSize)
      wgVar = src[i + 1];
    else if (op == spv::OpTypeInt && wc == 4 && src[i + 2] == 32 && src[i + 3] == 0 && !uintTy) uintTy = src[i + 1];
    else if (op == spv::OpTypeVector && wc == 4 && src[i + 2] == uintTy && src[i + 3] == 3 && !v3uintTy) v3uintTy = src[i + 1];
    else if (op == spv::OpExecutionMode && wc == 6 && src[i + 2] == spv::ExecutionModeLocalSize)
      execModeIdx = i, defaults[0] = src[i + 3], defaults[1] = src[i + 4], defaults[2] = src[i + 5];
    if (op >= spv::OpDecorate && op <= spv::OpGroupMemberDecorate) lastDecorEnd = i + wc;
    if (declaration(op) && !firstDeclaration && !funcStart) firstDeclaration = i;
    if (op == spv::OpFunction && !funcStart) funcStart = i;
    i += wc;
  }
  if (!execModeIdx || !funcStart) return spv;

  uint32_t next = src[3];
  const bool declareUint = !uintTy, declareV3uint = !v3uintTy;
  if (declareUint) uintTy = next++;
  if (declareV3uint) v3uintTy = next++;
  const uint32_t sc0 = next, sc1 = next + 1, sc2 = next + 2, comp = next + 3;
  std::vector<uint32_t> out;
  out.reserve(nWords + 40);
  out.insert(out.end(), src, src + 5);
  out[3] = next + 4;
  const auto decorations =
      iota(0U, 3U) //
      | flat_map(
          [&](const uint32_t d) { return std::vector<uint32_t>{(4U << 16) | spv::OpDecorate, sc0 + d, spv::DecorationSpecId, d}; }) //
      | concat(std::vector<uint32_t>{(4U << 16) | spv::OpDecorate, comp, spv::DecorationBuiltIn, spv::BuiltInWorkgroupSize})        //
      | to_vector();
  const auto specConstants =
      iota(0U, 3U)                                                                                                                        //
      | flat_map([&](const uint32_t d) { return std::vector<uint32_t>{(4U << 16) | spv::OpSpecConstant, uintTy, sc0 + d, defaults[d]}; }) //
      | concat(std::vector<uint32_t>{(6U << 16) | spv::OpSpecConstantComposite, v3uintTy, comp, sc0, sc1, sc2})                           //
      | to_vector();
  for (size_t i = 5; i < nWords;) {
    const uint16_t wc = wcount(src[i]), op = opcode(src[i]);
    if (!lastDecorEnd && i == (firstDeclaration ? firstDeclaration : funcStart)) out ^= concat(decorations);
    if (i == funcStart) { // emit the spec constants + composite just before the first function
      if (declareUint) out.insert(out.end(), {(4U << 16) | spv::OpTypeInt, uintTy, 32U, 0U});
      if (declareV3uint) out.insert(out.end(), {(4U << 16) | spv::OpTypeVector, v3uintTy, uintTy, 3U});
      out ^= concat(specConstants);
    }
    if (i == execModeIdx) { /* drop the literal LocalSize execution mode */
    } else if (wgVar && (op == spv::OpDecorate || op == spv::OpName) && wc >= 2
               && src[i + 1] == wgVar) {                                           /* drop the var's name/decoration */
    } else if (wgVar && op == spv::OpVariable && wc >= 3 && src[i + 2] == wgVar) { /* drop the WorkgroupSize Input variable */
    } else if (wgVar && op == spv::OpLoad && wc == 4 && src[i + 3] == wgVar) {     // OpLoad %ty %res %wgVar -> OpCopyObject %ty %res %comp
      out.push_back((4U << 16) | spv::OpCopyObject);
      out.push_back(src[i + 1]);
      out.push_back(src[i + 2]);
      out.push_back(comp);
    } else if (wgVar && op == spv::OpEntryPoint) { // drop wgVar from the interface list
      size_t w = i + 3;                            // skip ExecutionModel + entry id, then the name string
      while (w < i + wc) {
        const uint32_t word = src[w++];
        if (!(word & 0xFFU) || !(word & 0xFF00U) || !(word & 0xFF0000U) || !(word & 0xFF000000U)) break;
      }
      std::vector<uint32_t> ep(src + i, src + i + wc);
      for (size_t k = w - i; k < ep.size();)
        if (ep[k] == wgVar) ep.erase(ep.begin() + static_cast<long>(k));
        else ++k;
      ep[0] = (static_cast<uint32_t>(ep.size()) << 16) | spv::OpEntryPoint;
      out.insert(out.end(), ep.begin(), ep.end());
    } else out.insert(out.end(), src + i, src + i + wc);
    if (lastDecorEnd && i + wc == lastDecorEnd) out ^= concat(decorations);
    i += wc;
  }
  return {reinterpret_cast<const char *>(out.data()), out.size() * sizeof(uint32_t)};
}

std::string llvmc::appendSpirvModuleProcessed(std::string spv, std::string_view text) {
  if (spv.size() % sizeof(uint32_t) != 0 || spv.size() < 5 * sizeof(uint32_t)) return spv;
  std::vector<uint32_t> words(spv.size() / sizeof(uint32_t));
  std::memcpy(words.data(), spv.data(), spv.size());
  constexpr std::array debugOps{spv::OpString, spv::OpSourceExtension, spv::OpSource,         spv::OpSourceContinued,
                                spv::OpName,   spv::OpMemberName,      spv::OpModuleProcessed};
  constexpr std::array annotationOps{spv::OpDecorate,       spv::OpMemberDecorate,       spv::OpDecorateId,
                                     spv::OpDecorateString, spv::OpMemberDecorateString, spv::OpDecorationGroup};
  // the marker joins the debug section: after its last instruction, else before the first annotation or type
  size_t at = words.size(), lastDebugEnd = 0;
  for (size_t i = 5; i < words.size();) {
    const uint32_t count = words[i] >> 16;
    const auto op = static_cast<spv::Op>(words[i] & 0xFFFFU);
    if (count == 0 || i + count > words.size()) return spv;
    if (debugOps ^ contains(op)) lastDebugEnd = i + count;
    else if ((annotationOps ^ contains(op)) || (op >= spv::OpTypeVoid && op <= spv::OpTypeForwardPointer)) {
      at = lastDebugEnd ? lastDebugEnd : i;
      break;
    }
    i += count;
  }
  std::vector<uint32_t> literal((text.size() / sizeof(uint32_t)) + 1, 0);
  std::memcpy(literal.data(), text.data(), text.size());
  const auto instruction =
      std::vector<uint32_t>{static_cast<uint32_t>((literal.size() + 1) << 16 | spv::OpModuleProcessed)} ^ concat(literal);
  words.insert(words.begin() + static_cast<long>(at), instruction.begin(), instruction.end());
  return {reinterpret_cast<const char *>(words.data()), words.size() * sizeof(uint32_t)};
}

static std::string module2Ir(const llvm::Module &m) {
  std::string ir;
  llvm::raw_string_ostream irOut(ir);
  m.print(irOut, nullptr);
  return ir;
}

bool llvmc::captureModuleIr() {
  return std::getenv(polyregion::env::PolyregionDebug) != nullptr || std::getenv(polyregion::env::PolycVerboseNames) != nullptr;
}

std::string llvmc::findInDirs(llvm::StringRef name, llvm::ArrayRef<llvm::StringRef> dirs) {
  namespace fs = llvm::sys::fs;
  namespace path = llvm::sys::path;
  for (const auto dir : dirs) {
    if (dir.empty()) continue;
    llvm::SmallString<256> p(dir);
    path::append(p, name);
    if (fs::exists(p)) return p.str().str();
  }
  return {};
}

std::string llvmc::findVendorBitcode(llvm::StringRef name) {
  namespace path = llvm::sys::path;
  llvm::SmallVector<std::string, 4> owned;
  const char *env = std::getenv(polyregion::env::PolyregionBitcodeDir);
  if (env && *env) owned.emplace_back(env);
  const auto binary = polyregion_dl_module_path(reinterpret_cast<const void *>(&findVendorBitcode));
  if (!binary.empty()) {
    const auto binaryDir = path::parent_path(binary);
    owned.emplace_back(binaryDir.str());
    llvm::SmallString<256> lib(binaryDir);
    path::append(lib, "../lib");
    owned.emplace_back(lib.str().str());
  }
  if (const std::string_view dev = POLYREGION_BITCODE_DEV_DIR; !dev.empty()) owned.emplace_back(dev);
  const auto refs = owned ^ map([](const auto &s) { return llvm::StringRef(s); });
  return findInDirs(name, refs);
}

bool llvmc::linkVendorBitcodeFile(llvm::Module &M, llvm::StringRef path) {
  auto buf = llvm::MemoryBuffer::getFile(path);
  if (!buf) {
    llvm::errs() << "polyc: vendor bitcode unreadable: " << path << " (" << buf.getError().message() << ")\n";
    return false;
  }
  auto mod = llvm::parseBitcodeFile(buf.get()->getMemBufferRef(), M.getContext());
  if (!mod) {
    llvm::consumeError(mod.takeError());
    llvm::errs() << "polyc: vendor bitcode parse failed: " << path << "\n";
    return false;
  }
  (*mod)->setTargetTriple(M.getTargetTriple());
  (*mod)->setDataLayout(M.getDataLayout());
  // XXX strip vendor's pinned gfx9/sm_<N> attrs; setFunctionAttributes re-applies the kernel target post-link.
  llvm::SmallVector<std::string> defined;
  for (auto &F : **mod) {
    F.removeFnAttr("target-cpu");
    F.removeFnAttr("target-features");
    if (!F.isDeclaration()) defined.push_back(F.getName().str());
  }
  llvm::Linker linker(M);
  const bool linked = !linker.linkInModule(std::move(*mod), llvm::Linker::LinkOnlyNeeded);
  // logical SPIR-V keeps one kernel body: inline the linked device-lib functions into their callers
  if (linked && M.getTargetTriple().isSPIRV())
    for (const auto &name : defined)
      if (auto *F = M.getFunction(name); F && !F->isDeclaration()) F->addFnAttr(llvm::Attribute::AlwaysInline);
  return linked;
}

// Newest-first; older variants fall through for arches the newer libdevice has dropped.
// Generated by polyc/CMakeLists.txt from POLYREGION_CUDA_LIBDEVICE.
namespace {
struct CudaLibDeviceVariant {
  const char *file;
  unsigned minArch;
};
} // namespace
static constexpr CudaLibDeviceVariant LibDevices[] = {
#include "vendor_libdevice.inc"
};

static void linkVendorDeviceLibs(llvm::Module &M, const llvm::Triple &triple, llvm::StringRef cpu) {
  const auto link = [&](const llvm::Twine &name) {
    if (const auto p = llvmc::findVendorBitcode(name.str()); !p.empty()) llvmc::linkVendorBitcodeFile(M, p);
  };
  if (triple.isSPIRV() && triple.getOS() == llvm::Triple::Vulkan) link("spirv-libm.bc");
  if (triple.isNVPTX()) {
    unsigned arch = 0;
    auto suffix = cpu;
    if (!suffix.consume_front("sm_") || suffix.getAsInteger(10, arch))
      throw std::logic_error("malformed NVPTX CPU '" + cpu.str() + "'; expected sm_<N>");
    const unsigned floor = LibDevices[std::size(LibDevices) - 1].minArch;
    if (arch < floor) throw std::logic_error(cpu.str() + " is below libdevice floor sm_" + std::to_string(floor));
    llvm::SmallVector<llvm::StringRef> tried;
    for (const auto &v : LibDevices) {
      if (arch < v.minArch) continue;
      tried.emplace_back(v.file);
      if (const auto p = llvmc::findVendorBitcode(v.file); !p.empty()) {
        llvmc::linkVendorBitcodeFile(M, p);
        return;
      }
    }
    std::string msg = "no staged libdevice for " + cpu.str() + "; expected one of";
    for (const auto t : tried) {
      msg += ' ';
      msg += t.str();
    }
    msg += " under POLYREGION_BITCODE_DIR";
    throw std::logic_error(msg);
  }
  if (triple.isAMDGPU()) {
    link("ocml.bc");
    link("ockl.bc");
    const llvm::StringRef suffix = cpu.starts_with("gfx") ? cpu.drop_front(3) : llvm::StringRef{};
    unsigned gen = 0;
    suffix.getAsInteger(10, gen);
    if (!suffix.empty()) link("oclc_isa_version_" + suffix + ".bc");
    // XXX HIP convention: gfx9xx and earlier are wave64; gfx10+ (RDNA) default wave32.
    link(gen < 1000 ? "oclc_wavefrontsize64_on.bc" : "oclc_wavefrontsize64_off.bc");
    link("oclc_abi_version_500.bc");
    link("oclc_unsafe_math_off.bc");
    link("oclc_finite_only_off.bc");
    link("oclc_correctly_rounded_sqrt_off.bc");
    link("oclc_daz_opt_off.bc");
  }
}

[[noreturn]] static void throwUnresolvedSymbols(const llvm::Triple &triple, const llvm::ArrayRef<std::string> missing) {
  std::string msg = "unresolved kernel-side symbols for " + triple.str() + " (stage vendor bitcode via POLYREGION_BITCODE_DIR):";
  for (const auto &s : missing) {
    msg += ' ';
    msg += s;
  }
  throw std::logic_error(msg);
}

// XXX Device kernels are loaded as-is (cuModuleLoad / hipModuleLoad / OpenCL); the runtime
// does no dynamic linking, so anything still undefined here would crash at module-load.
static void verifyKernelSymbols(const llvm::Module &M, const llvm::Triple &triple) {
  if (!triple.isNVPTX() && !triple.isAMDGPU() && !triple.isSPIRV()) return;
  auto isLegitDecl = [&](llvm::StringRef name) {
    // SPIR-V allows Itanium-mangled OpenCL and __spirv_* builtins (both `_Z`-prefixed); the
    // translator rewrites those to OpExtInst OpenCL.std / SPIR-V opcodes. NVPTX/AMDGCN have
    // no equivalent escape hatch -- their kernels must be self-contained.
    if (triple.isSPIRV() && name.starts_with("_Z")) return true;
    // NVPTX dynamic shared memory: postProcessModule emits an `extern addrspace(3) global` whose
    // storage is supplied by `cuLaunchKernel`'s sharedMemBytes at runtime, so the decl is correct.
    if ((triple.isNVPTX() || triple.isAMDGPU()) && name == polyregion::backend::details::PolycDynSharedGlobal) return true;
    // malloc/free are PTX system calls: the driver resolves them at module load from the device heap.
    if (triple.isNVPTX() && (name == "malloc" || name == "free")) return true;
    return false;
  };
  llvm::SmallVector<std::string> missing;
  M                                                                                                               //
      | filter([&](const auto &F) { return F.isDeclaration() && !F.isIntrinsic() && !isLegitDecl(F.getName()); }) //
      | for_each([&](const auto &F) { missing.emplace_back(F.getName().str()); });
  M.globals()                                                                                 //
      | filter([&](const auto &G) { return G.isDeclaration() && !isLegitDecl(G.getName()); }) //
      | for_each([&](const auto &G) { missing.emplace_back(G.getName().str()); });
  if (!missing.empty()) throwUnresolvedSymbols(triple, missing);
}

static void collectFloatWidths(llvm::Type *t, std::set<unsigned> &widths) {
  if (!t) return;
  if (t->isHalfTy() || t->isFloatTy() || t->isDoubleTy()) {
    widths.insert(t->getScalarSizeInBits());
  } else if (auto *a = llvm::dyn_cast<llvm::ArrayType>(t)) {
    collectFloatWidths(a->getElementType(), widths);
  } else if (auto *v = llvm::dyn_cast<llvm::VectorType>(t)) {
    collectFloatWidths(v->getElementType(), widths);
  } else if (auto *s = llvm::dyn_cast<llvm::StructType>(t)) {
    for (llvm::Type *e : s->elements())
      collectFloatWidths(e, widths);
  }
}

static void declareFloatControls(llvm::Module &M) {
  std::set<unsigned> widths;
  for (llvm::GlobalVariable &g : M.globals())
    collectFloatWidths(g.getValueType(), widths);
  for (llvm::Function &f : M) {
    collectFloatWidths(f.getReturnType(), widths);
    for (llvm::Argument &a : f.args())
      collectFloatWidths(a.getType(), widths);
    for (llvm::Instruction &i : llvm::instructions(f)) {
      collectFloatWidths(i.getType(), widths);
      for (llvm::Use &u : i.operands())
        collectFloatWidths(u.get()->getType(), widths);
    }
  }
  if (widths.empty()) return;
  llvm::LLVMContext &ctx = M.getContext();
  llvm::Type *i32 = llvm::Type::getInt32Ty(ctx);
  llvm::NamedMDNode *node = M.getOrInsertNamedMetadata("spirv.ExecutionMode");
  for (llvm::Function &f : M) {
    if (f.isDeclaration() || !f.getFnAttribute("hlsl.shader").isValid()) continue;
    for (unsigned width : widths) {
      llvm::Metadata *ops[] = {llvm::ValueAsMetadata::get(&f), llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, 4461)),
                               llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(i32, width))};
      node->addOperand(llvm::MDNode::get(ctx, ops));
    }
  }
}

// XXX the module is what a Vulkan driver sees: an Import-linkage function has no body to resolve against, and a
// GLSL.std.450 instruction without a 64-bit form is invalid on an f64 operand (llvmpipe runs it and returns garbage)
static void verifyVulkanModule(const std::string &spv, const llvm::Triple &triple) {
  if (spv.size() < 5 * sizeof(uint32_t)) return;
  const auto *w = reinterpret_cast<const uint32_t *>(spv.data());
  const size_t n = spv.size() / sizeof(uint32_t);
  static const std::unordered_map<uint32_t, std::string_view> narrowOnly = {
      {GLSLstd450Radians, "Radians"}, {GLSLstd450Degrees, "Degrees"}, {GLSLstd450Sin, "Sin"},     {GLSLstd450Cos, "Cos"},
      {GLSLstd450Tan, "Tan"},         {GLSLstd450Asin, "Asin"},       {GLSLstd450Acos, "Acos"},   {GLSLstd450Atan, "Atan"},
      {GLSLstd450Sinh, "Sinh"},       {GLSLstd450Cosh, "Cosh"},       {GLSLstd450Tanh, "Tanh"},   {GLSLstd450Asinh, "Asinh"},
      {GLSLstd450Acosh, "Acosh"},     {GLSLstd450Atanh, "Atanh"},     {GLSLstd450Atan2, "Atan2"}, {GLSLstd450Pow, "Pow"},
      {GLSLstd450Exp, "Exp"},         {GLSLstd450Log, "Log"},         {GLSLstd450Exp2, "Exp2"},   {GLSLstd450Log2, "Log2"}};
  std::unordered_set<uint32_t> wideFloats;
  std::unordered_set<uint32_t> imported;
  std::vector<std::string> unresolved;
  uint32_t glsl = 0;
  for (size_t i = 5; i < n;) {
    const uint32_t op = w[i] & 0xFFFFu, wc = w[i] >> 16;
    if (wc == 0 || i + wc > n) return;
    if (op == spv::OpExtInstImport && wc >= 3) {
      const auto *name = reinterpret_cast<const char *>(&w[i + 2]);
      if (std::string_view(name, strnlen(name, (wc - 2) * sizeof(uint32_t))) == "GLSL.std.450") glsl = w[i + 1];
    } else if (op == spv::OpTypeFloat && wc >= 3 && w[i + 2] == 64) wideFloats.insert(w[i + 1]);
    else if (op == spv::OpTypeVector && wc == 4 && wideFloats.contains(w[i + 2])) wideFloats.insert(w[i + 1]);
    else if (op == spv::OpDecorate && wc >= 5 && w[i + 2] == spv::DecorationLinkageAttributes && w[i + wc - 1] == spv::LinkageTypeImport) {
      const auto *name = reinterpret_cast<const char *>(&w[i + 3]);
      unresolved.emplace_back(name, strnlen(name, (wc - 4) * sizeof(uint32_t)));
    } else if (op == spv::OpExtInst && wc >= 5 && glsl != 0 && w[i + 3] == glsl && wideFloats.contains(w[i + 1])) {
      if (const auto it = narrowOnly.find(w[i + 4]); it != narrowOnly.end())
        throw std::logic_error("Vulkan has no 64-bit float form of GLSL.std.450 " + std::string(it->second));
    }
    i += wc;
  }
  if (!unresolved.empty()) throwUnresolvedSymbols(triple, unresolved);
}

// SROA + mem2reg scalarise locals to SSA, dissolving the alloca round-trips SPIRVLegalizePointerCast aborts on;
// FunctionAttrs is excluded (it would infer memory(none) -> Pure -> OpUnreachable)
// a pointer OpPhi needs the VariablePointers capability (a Vulkan extension we exclude); std::max/min
// return a reference, so `*std::max(a, b)` lowers to a load of a phi of two stack-slot pointers. Sink the
// load through the phi (load each incoming pointer at its predecessor terminator, phi the loaded values)
// so SROA can promote it away. Sound: a CFG edge holds no instructions, so loading at the predecessor
// terminator reads the same memory as loading at the merge. NVIDIA tolerates the invalid module; Mesa
// (RADV/lavapipe) reads it wrong.
// dereferenceable on any control-flow edge: an alloca, or a pointer phi whose incomings are (recursively)
static bool isStackDereferenceable(llvm::Value *v, unsigned depth = 0) {
  v = llvm::getUnderlyingObject(v);
  if (llvm::isa<llvm::AllocaInst>(v)) return true;
  if (auto *ph = llvm::dyn_cast<llvm::PHINode>(v); ph && ph->getType()->isPointerTy() && depth < 8)
    return ph->incoming_values() ^ forall([&](const auto &in) { return isStackDereferenceable(in, depth + 1); });
  return false;
}

static void sinkLoadsThroughPointerPhis(llvm::Function &F) {
  using Access = std::pair<llvm::GetElementPtrInst *, llvm::LoadInst *>;
  const auto loadOf = [](llvm::User *u, llvm::Value *ptr) -> llvm::LoadInst * {
    auto *ld = llvm::dyn_cast<llvm::LoadInst>(u);
    return ld && ld->getPointerOperand() == ptr && !ld->isVolatile() ? ld : nullptr;
  };
  // the loads one user of the phi performs: the user itself, or every user of a constant-index GEP of the phi
  const auto accessesVia = [&](llvm::PHINode &phi, llvm::User *u) -> std::optional<llvm::SmallVector<Access>> {
    if (auto *ld = loadOf(u, &phi)) return llvm::SmallVector<Access>{{nullptr, ld}};
    auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(u);
    if (!gep || gep->getPointerOperand() != &phi || !gep->hasAllConstantIndices() || gep->use_empty()) return std::nullopt;
    const auto loads = gep->users() ^ map([&](llvm::User *g) { return loadOf(g, gep); });
    if (loads ^ exists([](const auto *ld) { return !ld; })) return std::nullopt;
    return loads ^ map([&](auto *ld) { return Access{gep, ld}; });
  };
  // every use loads through the phi, directly or through a constant-index GEP of it; a phi feeding another pointer
  // phi (nested std::max) waits until that outer phi is sunk and its users become loads
  const auto accessesOf = [&](llvm::PHINode &phi) -> std::optional<llvm::SmallVector<Access>> {
    const auto perUser = phi.users() ^ map([&](llvm::User *u) { return accessesVia(phi, u); });
    if (perUser.empty() || (perUser ^ exists([](const auto &accesses) { return !accesses; }))) return std::nullopt;
    return perUser ^ flat_map([](const auto &accesses) { return *accesses; });
  };
  const auto sinkable = [](llvm::PHINode &phi) {
    return phi.incoming_values() ^ forall([&](const llvm::Use &in) {
             return isStackDereferenceable(in.get()) || phi.getIncomingBlock(in)->getSingleSuccessor() == phi.getParent();
           });
  };
  for (bool changed = true; changed;) {
    changed = false;
    const auto targets =
        llvm::instructions(F) ^ collect([&](llvm::Instruction &I) -> std::optional<std::pair<llvm::PHINode *, llvm::SmallVector<Access>>> {
          auto *phi = llvm::dyn_cast<llvm::PHINode>(&I);
          if (!phi || !phi->getType()->isPointerTy() || phi->use_empty() || !sinkable(*phi)) return std::nullopt;
          return accessesOf(*phi) ^ map([&](const auto &accesses) { return std::pair{phi, accesses}; });
        });
    for (const auto &[phi, accesses] : targets) {
      for (const auto &[gep, ld] : accesses) {
        auto *vphi = llvm::PHINode::Create(ld->getType(), phi->getNumIncomingValues(), "", phi->getIterator());
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          const auto at = phi->getIncomingBlock(i)->getTerminator()->getIterator();
          llvm::Value *ptr = phi->getIncomingValue(i);
          if (gep) {
            const llvm::SmallVector<llvm::Value *> indices(gep->indices());
            auto *sunk = llvm::GetElementPtrInst::Create(gep->getSourceElementType(), ptr, indices, "", at);
            sunk->setNoWrapFlags(gep->getNoWrapFlags());
            ptr = sunk;
          }
          vphi->addIncoming(new llvm::LoadInst(ld->getType(), ptr, "", at), phi->getIncomingBlock(i));
        }
        ld->replaceAllUsesWith(vphi);
        ld->eraseFromParent();
      }
      accesses ^ collect([](auto *gep, auto *) { return gep ? std::optional{gep} : std::nullopt; }) ^ distinct()
          | for_each([](auto *gep) { gep->eraseFromParent(); });
      phi->eraseFromParent();
      changed = true;
    }
  }
}

static void normaliseUnitSignSelects(llvm::Function &F) {
  llvm::SmallVector<llvm::SelectInst *> targets;
  for (llvm::Instruction &I : llvm::instructions(F)) {
    auto *select = llvm::dyn_cast<llvm::SelectInst>(&I);
    const auto *negative = select ? llvm::dyn_cast<llvm::ConstantFP>(select->getTrueValue()) : nullptr;
    const auto *positive = select ? llvm::dyn_cast<llvm::ConstantFP>(select->getFalseValue()) : nullptr;
    if (select && select->hasOneUse() && negative && negative->isExactlyValue(-1.0) && positive && positive->isExactlyValue(1.0)
        && llvm::isa<llvm::BinaryOperator>(*select->user_begin()))
      targets.push_back(select);
  }
  for (llvm::SelectInst *select : targets) {
    auto *multiply = llvm::cast<llvm::BinaryOperator>(*select->user_begin());
    if (multiply->getOpcode() != llvm::Instruction::FMul) continue;
    llvm::Value *magnitude = multiply->getOperand(multiply->getOperand(0) == select ? 1 : 0);
    auto *negative = llvm::UnaryOperator::CreateFNeg(magnitude, "", multiply->getIterator());
    auto *replacement = llvm::SelectInst::Create(select->getCondition(), negative, magnitude, "", multiply->getIterator());
    multiply->replaceAllUsesWith(replacement);
    multiply->eraseFromParent();
    select->eraseFromParent();
  }
}

static void foldConstantBranches(llvm::Function &F) {
  bool changed = false;
  for (llvm::BasicBlock &BB : F)
    changed |= llvm::ConstantFoldTerminator(&BB, true);
  if (changed) llvm::removeUnreachableBlocks(F);
}

// SROA represents conditionally assigned pointer locals as phis. StructuredExit emits the condition in a parallel
// boolean phi, so a use below its true/false successor has one provable pointer value. Preserve the structured CFG
// while specialising those uses; otherwise LLVM's SPIR-V translator also translates an untaken null-derived GEP and
// assigns its opaque pointer an i8 pointee, producing an invalid multi-index OpAccessChain.
static void specialisePointersByBooleanPhi(llvm::Function &F) {
  llvm::DominatorTree DT(F);
  for (llvm::BasicBlock &BB : F) {
#if LLVM_VERSION_MAJOR >= 23
    const auto *branch = llvm::dyn_cast<llvm::CondBrInst>(BB.getTerminator());
    auto *guard = branch ? llvm::dyn_cast<llvm::PHINode>(branch->getCondition()) : nullptr;
#else
    const auto *branch = llvm::dyn_cast<llvm::BranchInst>(BB.getTerminator());
    auto *guard = branch && branch->isConditional() ? llvm::dyn_cast<llvm::PHINode>(branch->getCondition()) : nullptr;
#endif
    if (!guard || guard->getParent() != &BB) continue;
    if (branch->getSuccessor(0) == branch->getSuccessor(1)) continue;
    if (!(guard->incoming_values() ^ forall([](const auto &value) { return llvm::isa<llvm::ConstantInt>(value); }))) continue;

    const auto commonIncoming = [&](llvm::PHINode &phi, const bool wanted) -> llvm::Value * {
      llvm::Value *common = nullptr;
      for (unsigned i = 0; i < guard->getNumIncomingValues(); ++i) {
        const auto *constant = llvm::dyn_cast<llvm::ConstantInt>(guard->getIncomingValue(i));
        if (!constant || constant->isOne() != wanted) continue;
        auto *value = phi.getIncomingValueForBlock(guard->getIncomingBlock(i));
        if (!value || (common && common != value)) return nullptr;
        common = value;
      }
      return common;
    };
    const auto dominates = [&](llvm::Value *value, llvm::Instruction *use) {
      if (llvm::isa<llvm::Constant>(value) || llvm::isa<llvm::Argument>(value)) return true;
      if (const auto *definition = llvm::dyn_cast<llvm::Instruction>(value)) return DT.dominates(definition, use);
      return false;
    };

    for (llvm::PHINode &phi : BB.phis()) {
      if (&phi == guard || !phi.getType()->isPointerTy()) continue;
      auto *trueValue = commonIncoming(phi, true);
      auto *falseValue = commonIncoming(phi, false);
      if (!trueValue || !falseValue) continue;
      for (llvm::User *user : llvm::make_early_inc_range(phi.users())) {
        auto *instruction = llvm::dyn_cast<llvm::Instruction>(user);
        if (!instruction || llvm::isa<llvm::PHINode>(instruction)) continue;
        llvm::Value *replacement = nullptr;
        if (DT.dominates(branch->getSuccessor(0), instruction->getParent())) replacement = trueValue;
        else if (DT.dominates(branch->getSuccessor(1), instruction->getParent())) replacement = falseValue;
        if (replacement && replacement != &phi && dominates(replacement, instruction)) instruction->replaceUsesOfWith(&phi, replacement);
      }
    }
  }
}

// Logical SPIR-V reaches an array element only through an access chain from the array itself, so pointer
// arithmetic on an element pointer, and pointer phis or selects, have no form there. Track each such pointer as an
// element index into one array and rebuild every access from that array.
static void indexPointerArithmetic(llvm::Function &F) {
  struct Origin {
    llvm::Value *base;
    llvm::Type *arrayTy;
    llvm::Type *elemTy;
  };
  enum class State { Unknown, Known, Bottom };
  auto *i64 = llvm::Type::getInt64Ty(F.getContext());

  const auto arrayRoot = [](llvm::Value *v) -> std::optional<Origin> {
    llvm::Type *ty = nullptr;
    if (const auto *g = llvm::dyn_cast<llvm::GlobalVariable>(v)) ty = g->getValueType();
    else if (const auto *a = llvm::dyn_cast<llvm::AllocaInst>(v)) ty = a->getAllocatedType();
    if (auto *arr = llvm::dyn_cast_or_null<llvm::ArrayType>(ty)) return Origin{.base = v, .arrayTy = arr, .elemTy = arr->getElementType()};
    return std::nullopt;
  };
  // gep [N x T], array, 0, i: the access chain every rebuilt pointer takes
  const auto elementOf = [&](llvm::Value *v) -> std::optional<std::pair<Origin, llvm::Value *>> {
    auto *gep = llvm::dyn_cast<llvm::GEPOperator>(v);
    if (!gep || gep->getNumIndices() != 2) return std::nullopt;
    const auto *first = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1));
    const auto root = arrayRoot(gep->getPointerOperand());
    if (!first || !first->isZero() || !root || gep->getSourceElementType() != root->arrayTy) return std::nullopt;
    return std::pair{*root, gep->getOperand(2)};
  };
  const auto arithmetic = [](llvm::Value *v) {
    auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v);
    return gep && gep->getNumIndices() == 1 ? gep : nullptr;
  };

  llvm::DenseMap<llvm::Value *, std::pair<State, std::optional<Origin>>> states;
  const auto stateOf = [&](llvm::Value *v) -> std::pair<State, std::optional<Origin>> {
    if (auto element = elementOf(v)) return {State::Known, element->first};
    if (const auto root = arrayRoot(v)) return {State::Known, root};
    if (const auto it = states.find(v); it != states.end()) return it->second;
    return {State::Bottom, std::nullopt};
  };
  const auto meet = [](std::pair<State, std::optional<Origin>> lhs, std::pair<State, std::optional<Origin>> rhs) {
    if (lhs.first == State::Unknown) return rhs;
    if (rhs.first == State::Unknown) return lhs;
    if (lhs.first == State::Bottom || rhs.first == State::Bottom || lhs.second->base != rhs.second->base
        || lhs.second->elemTy != rhs.second->elemTy)
      return std::pair{State::Bottom, std::optional<Origin>{}};
    return lhs;
  };
  const auto derived = llvm::instructions(F) ^ collect([&](llvm::Instruction &I) -> std::optional<llvm::Instruction *> {
                         if (!I.getType()->isPointerTy() || !(arithmetic(&I) || llvm::isa<llvm::PHINode, llvm::SelectInst>(I)))
                           return std::nullopt;
                         return &I;
                       });
  derived | for_each([&](auto *I) { states[I] = {State::Unknown, std::nullopt}; });
  for (bool changed = true; changed;) {
    changed = false;
    for (llvm::Instruction *I : derived) {
      auto next = std::pair{State::Unknown, std::optional<Origin>{}};
      if (auto *gep = arithmetic(I)) {
        next = stateOf(gep->getPointerOperand());
        if (next.first == State::Known && next.second->elemTy != gep->getSourceElementType()) next = {State::Bottom, std::nullopt};
      } else if (auto *phi = llvm::dyn_cast<llvm::PHINode>(I)) {
        next = phi->incoming_values() ^ fold_left(next, [&](const auto &acc, const llvm::Use &in) {
                 return meet(acc, in.get() == phi ? std::pair{State::Unknown, std::optional<Origin>{}} : stateOf(in.get()));
               });
      } else {
        auto *select = llvm::cast<llvm::SelectInst>(I);
        next = meet(stateOf(select->getTrueValue()), stateOf(select->getFalseValue()));
      }
      if (states[I].first == State::Bottom) continue;
      if (next.first != states[I].first) {
        states[I] = next;
        changed = true;
      }
    }
  }

  llvm::DenseMap<llvm::Value *, llvm::Value *> indices;
  std::function<llvm::Value *(llvm::Value *)> indexOf = [&](llvm::Value *v) -> llvm::Value * {
    if (const auto it = indices.find(v); it != indices.end()) return it->second;
    if (auto element = elementOf(v)) {
      if (const auto *constant = llvm::dyn_cast<llvm::ConstantInt>(element->second))
        return indices[v] = llvm::ConstantInt::get(i64, constant->getSExtValue());
      auto *gep = llvm::cast<llvm::GetElementPtrInst>(v);
      return indices[v] = llvm::CastInst::CreateIntegerCast(element->second, i64, true, "", gep->getIterator());
    }
    if (arrayRoot(v)) return indices[v] = llvm::ConstantInt::get(i64, 0);
    if (auto *gep = arithmetic(v)) {
      auto *base = indexOf(gep->getPointerOperand());
      auto *step = llvm::CastInst::CreateIntegerCast(gep->getOperand(1), i64, true, "", gep->getIterator());
      return indices[v] = llvm::BinaryOperator::CreateAdd(base, step, "", gep->getIterator());
    }
    if (auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
      auto *index = llvm::PHINode::Create(i64, phi->getNumIncomingValues(), "", phi->getIterator());
      indices[v] = index;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i)
        index->addIncoming(indexOf(phi->getIncomingValue(i)), phi->getIncomingBlock(i));
      return index;
    }
    auto *select = llvm::cast<llvm::SelectInst>(v);
    return indices[v] = llvm::SelectInst::Create(select->getCondition(), indexOf(select->getTrueValue()), indexOf(select->getFalseValue()),
                                                 "", select->getIterator());
  };

  for (llvm::Instruction *I : derived) {
    if (states[I].first != State::Known) continue;
    const auto origin = *states[I].second;
    for (llvm::Use &use : llvm::make_early_inc_range(I->uses())) {
      auto *user = llvm::dyn_cast<llvm::Instruction>(use.getUser());
      if (!user || llvm::isa<llvm::PHINode>(user) || (llvm::isa<llvm::SelectInst>(user) && states.contains(user))) continue;
      if (auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(user)) {
        auto *other = cmp->getOperand(use.getOperandNo() == 0 ? 1 : 0);
        const auto otherState = stateOf(other);
        if (otherState.first != State::Known || otherState.second->base != origin.base) continue;
        auto *lhs = indexOf(cmp->getOperand(0)), *rhs = indexOf(cmp->getOperand(1));
        cmp->replaceAllUsesWith(new llvm::ICmpInst(cmp->getIterator(), cmp->getPredicate(), lhs, rhs));
        cmp->eraseFromParent();
        continue;
      }
      if (arithmetic(user) && states.contains(user)) continue;
      const bool access = llvm::isa<llvm::LoadInst, llvm::GetElementPtrInst, llvm::AtomicRMWInst, llvm::AtomicCmpXchgInst>(user)
                          || (llvm::isa<llvm::StoreInst>(user) && use.getOperandNo() == 1);
      if (!access) continue;
      auto *rebuilt = llvm::GetElementPtrInst::CreateInBounds(origin.arrayTy, origin.base, {llvm::ConstantInt::get(i64, 0), indexOf(I)}, "",
                                                              user->getIterator());
      use.set(rebuilt);
    }
  }
  // rebuilt pointers leave the derived ones referenced only by each other (loop phis and their steps)
  auto dead = derived ^ filter([&](auto *I) { return states[I].first == State::Known; }) ^ to<std::unordered_set>();
  for (bool changed = true; changed;) {
    changed = false;
    for (llvm::Instruction *I : derived)
      if (dead.contains(I) && !(I->users() ^ forall([&](auto *u) { return dead.contains(llvm::dyn_cast<llvm::Instruction>(u)); }))) {
        dead.erase(I);
        changed = true;
      }
  }
  for (llvm::Instruction *I : dead)
    I->dropAllReferences();
  for (llvm::Instruction *I : dead)
    I->eraseFromParent();
}

// Logical SPIR-V types every pointer by what it points to, but LLVM folds a GEP to a leading subobject (all-zero
// indices) into its base, leaving a GEP whose source type is that subobject applied to the enclosing aggregate's
// pointer. Restore the access chain down to the subobject so the translator indexes the right type.
// the all-zero GEP path from an aggregate down its leading members to `target`, empty when `target` is not one of them
static llvm::SmallVector<llvm::Value *> zeroPathTo(const llvm::Type *enclosing, const llvm::Type *target) {
  auto *zero = llvm::ConstantInt::get(llvm::Type::getInt32Ty(target->getContext()), 0);
  llvm::SmallVector<llvm::Value *> path{zero};
  for (const auto *current = enclosing; current != target; path.push_back(zero)) {
    if (const auto *st = llvm::dyn_cast<llvm::StructType>(current); st && st->getNumElements() > 0) current = st->getElementType(0);
    else if (const auto *arr = llvm::dyn_cast<llvm::ArrayType>(current)) current = arr->getElementType();
    else return {};
  }
  return path.size() < 2 ? llvm::SmallVector<llvm::Value *>{} : path;
}

static void restoreSubobjectGeps(llvm::Function &F) {
  const auto pointeeOf = [](llvm::Value *v) -> llvm::Type * {
    if (const auto *gep = llvm::dyn_cast<llvm::GEPOperator>(v)) return gep->getResultElementType();
    if (const auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(v)) return alloca->getAllocatedType();
    if (const auto *global = llvm::dyn_cast<llvm::GlobalVariable>(v)) return global->getValueType();
    if (const auto *call = llvm::dyn_cast<llvm::CallInst>(v); call && call->getIntrinsicID() == llvm::Intrinsic::spv_resource_getpointer)
      if (const auto *handle = llvm::dyn_cast<llvm::TargetExtType>(call->getArgOperand(0)->getType());
          handle && handle->getNumTypeParameters() > 0)
        if (const auto *runtime = llvm::dyn_cast<llvm::ArrayType>(handle->getTypeParameter(0))) return runtime->getElementType();
    return nullptr;
  };
  for (llvm::Instruction &I : llvm::make_early_inc_range(llvm::instructions(F))) {
    auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I);
    if (!gep) continue;
    const llvm::Type *target = gep->getSourceElementType();
    auto *enclosing = pointeeOf(gep->getPointerOperand());
    if (!enclosing || enclosing == target || !target->isAggregateType()) continue;
    const auto path = zeroPathTo(enclosing, target);
    if (path.empty()) continue;
    gep->setOperand(0, llvm::GetElementPtrInst::CreateInBounds(enclosing, gep->getPointerOperand(), path, "", gep->getIterator()));
  }
}

static bool isByteGep(const llvm::Value *v) {
  const auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v);
  return gep && gep->getSourceElementType()->isIntegerTy(8) && gep->getNumIndices() == 1;
}

static bool foldResourceByteOffsets(llvm::Function &F) {
  const auto *i8 = llvm::Type::getInt8Ty(F.getContext());
  auto *i32 = llvm::Type::getInt32Ty(F.getContext());
  auto *i64 = llvm::Type::getInt64Ty(F.getContext());
  const auto byteGeps = llvm::instructions(F) ^ collect([](llvm::Instruction &I) -> std::optional<llvm::GetElementPtrInst *> {
                          auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I);
                          if (!gep || !isByteGep(gep)) return std::nullopt;
                          return gep;
                        });
  bool folded = false;
  for (auto *gep : byteGeps) {
    llvm::SmallVector<llvm::Value *> offsets{gep->getOperand(1)};
    auto *base = gep->getPointerOperand();
    while (true) {
      if (const auto *cast = llvm::dyn_cast<llvm::AddrSpaceCastInst>(base)) base = cast->getOperand(0);
      else if (isByteGep(base)) {
        auto *inner = llvm::cast<llvm::GetElementPtrInst>(base);
        offsets.push_back(inner->getOperand(1));
        base = inner->getPointerOperand();
      } else break;
    }
    const auto *resource = llvm::dyn_cast<llvm::CallInst>(base);
    if (!resource || resource->getIntrinsicID() != llvm::Intrinsic::spv_resource_getpointer) continue;
    const auto *handle = llvm::dyn_cast<llvm::TargetExtType>(resource->getArgOperand(0)->getType());
    if (!handle || handle->getNumTypeParameters() == 0) continue;
    const auto *elements = llvm::dyn_cast<llvm::ArrayType>(handle->getTypeParameter(0));
    if (!elements || elements->getElementType() != i8) continue;

    llvm::IRBuilder<> B(gep);
    auto *sum = B.CreateSExt(resource->getArgOperand(1), i64);
    for (auto *offset : offsets)
      sum = B.CreateAdd(sum, B.CreateSExtOrTrunc(offset, i64));
    auto *element = llvm::cast<llvm::CallInst>(B.Insert(resource->clone()));
    element->setArgOperand(1, B.CreateTrunc(sum, i32));
    llvm::Value *replacement = element;
    if (element->getType() != gep->getType()) replacement = B.CreateAddrSpaceCast(element, gep->getType());
    gep->replaceAllUsesWith(replacement);
    folded = true;
  }
  return folded;
}

static bool isZeroIndex(const llvm::Value *v) {
  auto *constant = llvm::dyn_cast<llvm::ConstantInt>(v);
  return constant && constant->isZero();
}

static void normaliseByteGeps(llvm::Function &F) {
  auto *i64 = llvm::Type::getInt64Ty(F.getContext());
  for (llvm::Instruction &I : llvm::make_early_inc_range(llvm::instructions(F))) {
    auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I);
    if (!gep) continue;
    auto *array = llvm::dyn_cast<llvm::ArrayType>(gep->getSourceElementType());
    const bool byteArray = array && array->getElementType()->isIntegerTy(8) && gep->getNumIndices() == 2;
    if (!byteArray && !(isByteGep(gep) && isZeroIndex(gep->getOperand(1)))) continue;

    llvm::IRBuilder<> B(gep);
    llvm::Value *offset = B.CreateSExtOrTrunc(gep->getOperand(gep->getNumOperands() - 1), i64);
    if (byteArray && !isZeroIndex(gep->getOperand(1))) {
      llvm::Value *row = B.CreateSExtOrTrunc(gep->getOperand(1), i64);
      offset = B.CreateAdd(B.CreateMul(row, llvm::ConstantInt::get(i64, array->getNumElements())), offset);
    }
    llvm::Value *replacement = gep->getPointerOperand();
    if (!isZeroIndex(offset))
      replacement =
          gep->isInBounds() ? B.CreateInBoundsGEP(B.getInt8Ty(), replacement, offset) : B.CreateGEP(B.getInt8Ty(), replacement, offset);
    gep->replaceAllUsesWith(replacement);
    gep->eraseFromParent();
  }
}

// LLVM's SPIR-V backend retypes an aggregate alloca as its leading scalar when that scalar is loaded or stored without a
// GEP, shrinking the variable below the aggregate copies that fill it
void llvmc::restoreLeafGeps(llvm::Function &F) {
  for (llvm::Instruction &I : llvm::instructions(F)) {
    auto *alloca = llvm::dyn_cast_or_null<llvm::AllocaInst>(llvm::getLoadStorePointerOperand(&I));
    if (!alloca || !alloca->getAllocatedType()->isAggregateType()) continue;
    const auto path = zeroPathTo(alloca->getAllocatedType(), llvm::getLoadStoreType(&I));
    if (path.empty()) continue;
    auto *leaf = llvm::GetElementPtrInst::CreateInBounds(alloca->getAllocatedType(), alloca, path, "", I.getIterator());
    I.setOperand(llvm::isa<llvm::LoadInst>(I) ? llvm::LoadInst::getPointerOperandIndex() : llvm::StoreInst::getPointerOperandIndex(), leaf);
  }
}

// A logical SPIR-V pointer always addresses a resource, variable, or workgroup array, so comparing it against null
// (C++ placement new guards its construction this way) has a known answer; folding it removes the null arm that
// would otherwise reach a pointer phi.
static void foldNonNullPointerChecks(llvm::Function &F) {
  const auto nonNull = [](llvm::Value *v) {
    auto *root = v->stripInBoundsOffsets();
    if (llvm::isa<llvm::AllocaInst, llvm::GlobalVariable>(root)) return true;
    const auto *call = llvm::dyn_cast<llvm::CallInst>(root);
    return call && call->getIntrinsicID() == llvm::Intrinsic::spv_resource_getpointer;
  };
  const auto isNull = [](llvm::Value *v) {
    const auto *constant = llvm::dyn_cast<llvm::Constant>(v->stripPointerCasts());
    return constant && constant->isNullValue();
  };
  for (llvm::Instruction &I : llvm::make_early_inc_range(llvm::instructions(F))) {
    auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(&I);
    if (!cmp || !cmp->isEquality() || !cmp->getOperand(0)->getType()->isPointerTy()) continue;
    auto *lhs = cmp->getOperand(0), *rhs = cmp->getOperand(1);
    if (!((isNull(rhs) && nonNull(lhs)) || (isNull(lhs) && nonNull(rhs)))) continue;
    cmp->replaceAllUsesWith(llvm::ConstantInt::getBool(cmp->getType(), cmp->getPredicate() == llvm::CmpInst::ICMP_NE));
    cmp->eraseFromParent();
  }
}

static void bypassWideDivision(llvm::Function &F) {
  llvm::SmallVector<llvm::BinaryOperator *> signedRemainders;
  for (llvm::Instruction &I : llvm::instructions(F))
    if (auto *op = llvm::dyn_cast<llvm::BinaryOperator>(&I);
        op && op->getOpcode() == llvm::Instruction::SRem && op->getType()->isIntegerTy(64))
      signedRemainders.push_back(op);
  for (llvm::BinaryOperator *op : signedRemainders) {
    llvm::IRBuilder<> B(op);
    auto *quotient = B.CreateSDiv(op->getOperand(0), op->getOperand(1));
    op->replaceAllUsesWith(B.CreateSub(op->getOperand(0), B.CreateMul(quotient, op->getOperand(1))));
    op->eraseFromParent();
  }
  const llvm::DenseMap<unsigned, unsigned> widths{{64, 32}};
  for (llvm::BasicBlock &BB : llvm::make_early_inc_range(F))
    llvm::bypassSlowDivision(&BB, widths);
}

// Recover a typed scalar access for a punned pointer; logical SPIR-V cannot type the original pointer.
static llvm::Type *realPointeeOf(llvm::Value *p) {
  if (auto *gep = llvm::dyn_cast<llvm::GEPOperator>(p)) return gep->getResultElementType();
  if (auto *gv = llvm::dyn_cast<llvm::GlobalVariable>(p)) return gv->getValueType();
  if (auto *a = llvm::dyn_cast<llvm::AllocaInst>(p)) return a->getAllocatedType();
  return nullptr;
}

static bool punnedScalarPair(llvm::Type *pointee, llvm::Type *value, const llvm::DataLayout &dl) {
  if (!pointee || pointee == value || pointee->isAggregateType() || value->isAggregateType()) return false;
  if (dl.getTypeAllocSize(pointee) != dl.getTypeAllocSize(value)) return false;
  return llvm::CastInst::isBitCastable(pointee, value);
}

static bool normaliseTypePunnedAccesses(llvm::Function &F, const llvm::DataLayout &dl) {
  bool changed = false;
  for (llvm::Instruction &I : llvm::make_early_inc_range(llvm::instructions(F))) {
    if (auto *load = llvm::dyn_cast<llvm::LoadInst>(&I)) {
      if (load->isAtomic()) continue;
      auto *pointee = realPointeeOf(load->getPointerOperand());
      if (!punnedScalarPair(pointee, load->getType(), dl)) continue;
      llvm::IRBuilder<> B(load);
      auto *typed = B.CreateLoad(pointee, load->getPointerOperand(), load->isVolatile(), load->getName());
      typed->setAlignment(load->getAlign());
      auto *value = B.CreateBitCast(typed, load->getType(), load->getName() + ".bc");
      load->replaceAllUsesWith(value);
      load->eraseFromParent();
      changed = true;
    } else if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&I)) {
      if (store->isAtomic()) continue;
      auto *pointee = realPointeeOf(store->getPointerOperand());
      if (!punnedScalarPair(pointee, store->getValueOperand()->getType(), dl)) continue;
      llvm::IRBuilder<> B(store);
      auto *value = B.CreateBitCast(store->getValueOperand(), pointee);
      auto *typed = B.CreateStore(value, store->getPointerOperand(), store->isVolatile());
      typed->setAlignment(store->getAlign());
      store->eraseFromParent();
      changed = true;
    } else if (auto *mc = llvm::dyn_cast<llvm::MemCpyInst>(&I)) {
      auto *length = llvm::dyn_cast<llvm::ConstantInt>(mc->getLength());
      if (!length || mc->isVolatile()) continue;
      const uint64_t size = length->getZExtValue();
      auto *srcTy = realPointeeOf(mc->getSource());
      auto *dstTy = realPointeeOf(mc->getDest());
      if (!srcTy || !dstTy || srcTy == dstTy) continue;
      if (srcTy->isAggregateType() || dstTy->isAggregateType()) continue;
      if (dl.getTypeAllocSize(srcTy) != size || dl.getTypeAllocSize(dstTy) != size) continue;
      if (!llvm::CastInst::isBitCastable(srcTy, dstTy)) continue;
      llvm::IRBuilder<> B(mc);
      auto *loaded = B.CreateLoad(srcTy, mc->getSource());
      auto *value = B.CreateBitCast(loaded, dstTy);
      B.CreateStore(value, mc->getDest());
      mc->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

// Rebuild byte-offset reads of constants as typed access chains before translation.
static llvm::Value *rootValueOf(llvm::Value *v) {
  while (true) {
    if (auto *gep = llvm::dyn_cast<llvm::GEPOperator>(v)) v = gep->getPointerOperand();
    else if (auto *cast = llvm::dyn_cast<llvm::AddrSpaceCastInst>(v)) v = cast->getOperand(0);
    else break;
  }
  return v;
}

static llvm::GlobalVariable *rootGlobalOf(llvm::Value *v) { return llvm::dyn_cast<llvm::GlobalVariable>(rootValueOf(v)); }

using FlatConstants = llvm::DenseMap<llvm::GlobalVariable *, llvm::GlobalVariable *>;

static llvm::GlobalVariable *flatConstantOf(llvm::Module &M, llvm::GlobalVariable *g, FlatConstants &clones) {
  if (g->getAddressSpace() == 0) return g;
  if (auto it = clones.find(g); it != clones.end()) return it->second;
  auto *flat = new llvm::GlobalVariable(M, g->getValueType(), g->isConstant(), g->getLinkage(), g->getInitializer(), g->getName() + ".flat",
                                        nullptr, llvm::GlobalValue::NotThreadLocal, 0);
  flat->setUnnamedAddr(g->getUnnamedAddr());
  flat->setAlignment(g->getAlign());
  clones[g] = flat;
  return flat;
}

static bool descendPath(llvm::Type *type, const llvm::DataLayout &dl, uint64_t offset, llvm::SmallVectorImpl<llvm::Value *> &idxs,
                        llvm::Type *&leaf);
static bool descendPathFloor(llvm::Type *type, const llvm::DataLayout &dl, uint64_t offset, llvm::SmallVectorImpl<llvm::Value *> &idxs,
                             llvm::Type *&leaf);

static llvm::Type *pointeeOf(llvm::Value *v) {
  if (const auto *gep = llvm::dyn_cast<llvm::GEPOperator>(v)) return gep->getResultElementType();
  if (const auto *g = llvm::dyn_cast<llvm::GlobalVariable>(v)) return g->getValueType();
  if (const auto *a = llvm::dyn_cast<llvm::AllocaInst>(v)) return a->getAllocatedType();
  return nullptr;
}

static llvm::Value *respaceChain(llvm::Value *p, llvm::Value *from, llvm::Value *to, llvm::IRBuilder<> &B, const llvm::DataLayout &dl) {
  if (p == from) return to;
  if (auto *gep = llvm::dyn_cast<llvm::GEPOperator>(p)) {
    auto *base = respaceChain(gep->getPointerOperand(), from, to, B, dl);
    if (!base) return nullptr;
    llvm::Type *src = gep->getSourceElementType();
    const bool byteArray = llvm::isa<llvm::ArrayType>(src) && llvm::cast<llvm::ArrayType>(src)->getElementType()->isIntegerTy(8);
    if (src->isIntegerTy(8) || byteArray) {
      llvm::Type *baseTy = pointeeOf(base);
      if (!baseTy || gep->getNumIndices() != 1) return nullptr;
      const uint64_t scale = byteArray ? llvm::cast<llvm::ArrayType>(src)->getNumElements() : 1;
      llvm::SmallVector<llvm::Value *> idxs{llvm::ConstantInt::get(llvm::Type::getInt32Ty(p->getContext()), 0)};
      if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1))) {
        llvm::Type *leaf = nullptr;
        const uint64_t offset = ci->getZExtValue() * scale;
        llvm::SmallVector<llvm::Value *> exact(idxs);
        if (descendPath(baseTy, dl, offset, exact, leaf)) idxs = exact;
        else if (!descendPathFloor(baseTy, dl, offset, idxs, leaf)) return nullptr;
      } else {
        llvm::Type *walk = baseTy;
        uint64_t inner = 0;
        while (auto *st = llvm::dyn_cast<llvm::StructType>(walk)) {
          const auto *layout = dl.getStructLayout(st);
          const unsigned field = layout->getElementContainingOffset(inner);
          inner -= layout->getElementOffset(field);
          idxs.push_back(llvm::ConstantInt::get(llvm::Type::getInt32Ty(p->getContext()), field));
          walk = st->getElementType(field);
        }
        const auto *arr = llvm::dyn_cast<llvm::ArrayType>(walk);
        if (!arr || dl.getTypeAllocSize(arr->getElementType()).getFixedValue() != scale) return nullptr;
        idxs.push_back(gep->getOperand(1));
      }
      return gep->isInBounds() ? B.CreateInBoundsGEP(baseTy, base, idxs, gep->getName()) : B.CreateGEP(baseTy, base, idxs, gep->getName());
    }
    const auto indices = llvm::SmallVector<llvm::Value *>(gep->indices().begin(), gep->indices().end());
    return gep->isInBounds() ? B.CreateInBoundsGEP(src, base, indices, gep->getName()) : B.CreateGEP(src, base, indices, gep->getName());
  }
  if (auto *cast = llvm::dyn_cast<llvm::AddrSpaceCastInst>(p)) {
    auto *base = respaceChain(cast->getOperand(0), from, to, B, dl);
    return base ? B.CreateAddrSpaceCast(base, cast->getType(), cast->getName()) : nullptr;
  }
  return nullptr;
}

static llvm::Value *typedBaseOf(llvm::Value *p, llvm::Type *&type, uint64_t &offset) {
  offset = 0;
  while (true) {
    if (auto *gep = llvm::dyn_cast<llvm::GEPOperator>(p); gep && gep->getSourceElementType()->isIntegerTy(8) && gep->getNumIndices() == 1) {
      auto *ci = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1));
      if (!ci) break;
      offset += ci->getZExtValue();
      p = gep->getPointerOperand();
      continue;
    }
    if (auto *cast = llvm::dyn_cast<llvm::AddrSpaceCastInst>(p)) {
      p = cast->getOperand(0);
      continue;
    }
    break;
  }
  if (const auto *gep = llvm::dyn_cast<llvm::GEPOperator>(p)) type = gep->getResultElementType();
  else if (const auto *g = llvm::dyn_cast<llvm::GlobalVariable>(p)) type = g->getValueType();
  else if (const auto *a = llvm::dyn_cast<llvm::AllocaInst>(p)) type = a->getAllocatedType();
  return p;
}

static bool descendPathFloor(llvm::Type *type, const llvm::DataLayout &dl, uint64_t offset, llvm::SmallVectorImpl<llvm::Value *> &idxs,
                             llvm::Type *&leaf) {
  if (!type->isAggregateType()) {
    leaf = type;
    return true;
  }
  if (const uint64_t size = dl.getTypeAllocSize(type).getFixedValue(); offset >= size) return false;
  if (auto *arr = llvm::dyn_cast<llvm::ArrayType>(type)) {
    auto *elem = arr->getElementType();
    const uint64_t elemSize = dl.getTypeAllocSize(elem).getFixedValue();
    if (elemSize == 0 || arr->getNumElements() == 0 || offset / elemSize >= arr->getNumElements()) return false;
    idxs.push_back(llvm::ConstantInt::get(llvm::Type::getInt64Ty(type->getContext()), offset / elemSize));
    return descendPathFloor(elem, dl, offset % elemSize, idxs, leaf);
  }
  if (auto *st = llvm::dyn_cast<llvm::StructType>(type); st && st->getNumElements() > 0) {
    const auto *layout = dl.getStructLayout(st);
    const unsigned field = layout->getElementContainingOffset(offset);
    idxs.push_back(llvm::ConstantInt::get(llvm::Type::getInt32Ty(type->getContext()), field));
    return descendPathFloor(st->getElementType(field), dl, offset - layout->getElementOffset(field), idxs, leaf);
  }
  return false;
}

static bool descendPath(llvm::Type *type, const llvm::DataLayout &dl, uint64_t offset, llvm::SmallVectorImpl<llvm::Value *> &idxs,
                        llvm::Type *&leaf) {
  if (!type->isAggregateType()) {
    leaf = type;
    return offset == 0;
  }
  if (auto *arr = llvm::dyn_cast<llvm::ArrayType>(type)) {
    auto *elem = arr->getElementType();
    const uint64_t size = dl.getTypeAllocSize(elem).getFixedValue();
    if (size == 0 || offset >= size * arr->getNumElements()) return false;
    idxs.push_back(llvm::ConstantInt::get(llvm::Type::getInt64Ty(type->getContext()), offset / size));
    return descendPath(elem, dl, offset % size, idxs, leaf);
  }
  if (auto *st = llvm::dyn_cast<llvm::StructType>(type)) {
    const auto *layout = dl.getStructLayout(st);
    const unsigned field = layout->getElementContainingOffset(offset);
    const uint64_t inner = offset - layout->getElementOffset(field);
    if (inner >= dl.getTypeAllocSize(st->getElementType(field)).getFixedValue()) return false;
    idxs.push_back(llvm::ConstantInt::get(llvm::Type::getInt32Ty(type->getContext()), field));
    return descendPath(st->getElementType(field), dl, inner, idxs, leaf);
  }
  return false;
}

static bool pathToSubobject(llvm::Type *type, const llvm::DataLayout &dl, uint64_t offset, llvm::Type *target,
                            llvm::SmallVectorImpl<llvm::Value *> &idxs) {
  llvm::Type *leaf = nullptr;
  return descendPath(type, dl, offset, idxs, leaf) && leaf == target;
}

struct AggregateLeaf {
  uint64_t offset;
  llvm::Type *type;
  llvm::SmallVector<llvm::Value *> idxs;
};

static void collectScalarLeaves(llvm::Type *type, const llvm::DataLayout &dl, uint64_t base, uint64_t begin, uint64_t end,
                                llvm::SmallVectorImpl<llvm::Value *> &idxs, llvm::SmallVectorImpl<AggregateLeaf> &leaves) {
  const uint64_t size = dl.getTypeAllocSize(type).getFixedValue();
  if (base >= end || base + size <= begin) return;
  if (!type->isAggregateType()) {
    if (base >= begin && base + size <= end) leaves.push_back({base, type, llvm::SmallVector<llvm::Value *>(idxs.begin(), idxs.end())});
    return;
  }
  if (auto *arr = llvm::dyn_cast<llvm::ArrayType>(type)) {
    auto *elem = arr->getElementType();
    const uint64_t stride = dl.getTypeAllocSize(elem).getFixedValue();
    const uint64_t first = begin > base ? (begin - base) / stride : 0;
    for (uint64_t i = first; i < arr->getNumElements() && base + i * stride < end; ++i) {
      idxs.push_back(llvm::ConstantInt::get(llvm::Type::getInt64Ty(type->getContext()), i));
      collectScalarLeaves(elem, dl, base + i * stride, begin, end, idxs, leaves);
      idxs.pop_back();
    }
  } else if (auto *st = llvm::dyn_cast<llvm::StructType>(type)) {
    const auto *layout = dl.getStructLayout(st);
    for (unsigned i = 0; i < st->getNumElements(); ++i) {
      const uint64_t fieldOffset = base + layout->getElementOffset(i);
      if (fieldOffset >= end) break;
      idxs.push_back(llvm::ConstantInt::get(llvm::Type::getInt32Ty(type->getContext()), i));
      collectScalarLeaves(st->getElementType(i), dl, fieldOffset, begin, end, idxs, leaves);
      idxs.pop_back();
    }
  }
}

static bool rewriteByteGepsToTyped(llvm::Function &F, llvm::Module &module, const llvm::DataLayout &dl, FlatConstants &clones) {
  bool changed = false;
  for (llvm::Instruction &I : llvm::make_early_inc_range(llvm::instructions(F))) {
    auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&I);
    if (!gep) continue;
    llvm::Type *src = gep->getSourceElementType();
    const bool byteArray = llvm::isa<llvm::ArrayType>(src) && llvm::cast<llvm::ArrayType>(src)->getElementType()->isIntegerTy(8);
    if (!src->isIntegerTy(8) && !byteArray) continue;
    auto *root = rootValueOf(gep);
    llvm::Type *rootTy = pointeeOf(root);
    if (!rootTy || !rootTy->isAggregateType()) continue;
    llvm::Value *to = root;
    if (auto *g = llvm::dyn_cast<llvm::GlobalVariable>(root); g && g->isConstant()) to = flatConstantOf(module, g, clones);
    llvm::IRBuilder<> B(gep);
    auto *replacement = respaceChain(gep, root, to, B, dl);
    if (!replacement) continue;
    if (replacement->getType() != gep->getType()) replacement = B.CreateAddrSpaceCast(replacement, gep->getType());
    gep->replaceAllUsesWith(replacement);
    gep->eraseFromParent();
    changed = true;
  }
  return changed;
}

static bool normaliseConstantAggregateAccesses(llvm::Function &F, const llvm::DataLayout &dl) {
  bool changed = false;
  auto &ctx = F.getContext();
  auto &module = *F.getParent();
  auto *i32 = llvm::Type::getInt32Ty(ctx);
  auto *i64 = llvm::Type::getInt64Ty(ctx);
  FlatConstants clones;
  changed |= rewriteByteGepsToTyped(F, module, dl, clones);

  for (llvm::Instruction &I : llvm::make_early_inc_range(llvm::instructions(F))) {
    auto *load = llvm::dyn_cast<llvm::LoadInst>(&I);
    if (!load || load->isAtomic()) continue;
    llvm::Type *baseTy = nullptr;
    uint64_t offset = 0;
    llvm::Value *base = typedBaseOf(load->getPointerOperand(), baseTy, offset);
    if (!baseTy || !baseTy->isAggregateType() || offset == 0) continue;
    auto *g = rootGlobalOf(base);
    if (!g || !g->isConstant()) continue;
    llvm::SmallVector<llvm::Value *> idxs{llvm::ConstantInt::get(i32, 0)};
    if (!pathToSubobject(baseTy, dl, offset, load->getType(), idxs)) continue;
    llvm::IRBuilder<> B(load);
    auto *flatBase = respaceChain(base, g, flatConstantOf(module, g, clones), B, dl);
    if (!flatBase) continue;
    auto *value = B.CreateLoad(load->getType(), B.CreateInBoundsGEP(baseTy, flatBase, idxs), load->isVolatile(), load->getName());
    value->setAlignment(load->getAlign());
    load->replaceAllUsesWith(value);
    load->eraseFromParent();
    changed = true;
  }

  for (llvm::Instruction &I : llvm::make_early_inc_range(llvm::instructions(F))) {
    auto *mc = llvm::dyn_cast<llvm::MemCpyInst>(&I);
    if (!mc) continue;
    auto *lengthValue = llvm::dyn_cast<llvm::ConstantInt>(mc->getLength());
    if (!lengthValue) continue;
    const uint64_t length = lengthValue->getZExtValue();
    llvm::Type *srcTy = nullptr;
    uint64_t offset = 0;
    llvm::Value *srcBase = typedBaseOf(mc->getSource(), srcTy, offset);
    auto *g = rootGlobalOf(mc->getSource());
    if (!srcTy || !srcTy->isAggregateType() || !g || !g->isConstant() || length == 0) continue;
    llvm::SmallVector<AggregateLeaf> leaves;
    llvm::SmallVector<llvm::Value *> path;
    collectScalarLeaves(srcTy, dl, 0, offset, offset + length, path, leaves);
    llvm::IRBuilder<> B(mc);
    if (leaves.empty()) {
      // a run entirely inside a constant's padding has no typed field; its bytes are zero
      for (uint64_t i = 0; i < length; ++i) {
        auto *byte = B.CreateGEP(B.getInt8Ty(), mc->getDest(), llvm::ConstantInt::get(i64, i));
        B.CreateStore(llvm::ConstantInt::get(B.getInt8Ty(), 0), byte)->setAlignment(llvm::Align(1));
      }
      mc->eraseFromParent();
      changed = true;
      continue;
    }
    auto *flatBase = respaceChain(srcBase, g, flatConstantOf(module, g, clones), B, dl);
    if (!flatBase) continue;
    for (const auto &leaf : leaves) {
      llvm::SmallVector<llvm::Value *> idxs{llvm::ConstantInt::get(i32, 0)};
      idxs.append(leaf.idxs.begin(), leaf.idxs.end());
      auto *srcPtr = B.CreateInBoundsGEP(srcTy, flatBase, idxs);
      auto *value = B.CreateLoad(leaf.type, srcPtr);
      value->setAlignment(llvm::Align(1));
      llvm::Value *dstPtr = mc->getDest();
      if (const uint64_t delta = leaf.offset - offset; delta != 0)
        dstPtr = B.CreateGEP(B.getInt8Ty(), dstPtr, llvm::ConstantInt::get(i64, delta));
      B.CreateStore(value, dstPtr)->setAlignment(llvm::Align(1));
    }
    mc->eraseFromParent();
    changed = true;
  }

  llvm::SmallVector<llvm::GlobalVariable *> obsolete;
  for (auto &[g, flat] : clones)
    if (flat != g && g->use_empty()) obsolete.push_back(g);
  for (auto *g : obsolete)
    g->eraseFromParent();
  return changed;
}

static llvm::Value *lowerCttz64(llvm::CallInst *call, llvm::IRBuilder<> &B) {
  llvm::Type *i64 = call->getType();
  llvm::Value *original = call->getArgOperand(0);
  llvm::Value *x = original;
  llvm::Value *n = llvm::ConstantInt::get(i64, 0);
  const uint64_t masks[] = {0xffffffffULL, 0xffffULL, 0xffULL, 0xfULL, 0x3ULL, 0x1ULL};
  const uint64_t shifts[] = {32, 16, 8, 4, 2, 1};
  for (unsigned i = 0; i < 6; ++i) {
    llvm::Value *zero = B.CreateICmpEQ(B.CreateAnd(x, llvm::ConstantInt::get(i64, masks[i])), llvm::ConstantInt::get(i64, 0));
    n = B.CreateAdd(n, B.CreateSelect(zero, llvm::ConstantInt::get(i64, shifts[i]), llvm::ConstantInt::get(i64, 0)));
    x = B.CreateSelect(zero, B.CreateLShr(x, llvm::ConstantInt::get(i64, shifts[i])), x);
  }
  if (const auto *flag = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1)); flag && !flag->isOne())
    return B.CreateSelect(B.CreateICmpEQ(original, llvm::ConstantInt::get(i64, 0)), llvm::ConstantInt::get(i64, 64), n);
  return n;
}

static llvm::Value *lowerCtlz64(llvm::CallInst *call, llvm::IRBuilder<> &B) {
  llvm::Type *i64 = call->getType();
  llvm::Value *original = call->getArgOperand(0);
  llvm::Value *x = original;
  llvm::Value *n = llvm::ConstantInt::get(i64, 0);
  const uint64_t masks[] = {0xffffffff00000000ULL, 0xffff000000000000ULL, 0xff00000000000000ULL,
                            0xf000000000000000ULL, 0xc000000000000000ULL, 0x8000000000000000ULL};
  const uint64_t shifts[] = {32, 16, 8, 4, 2, 1};
  for (unsigned i = 0; i < 6; ++i) {
    llvm::Value *zero = B.CreateICmpEQ(B.CreateAnd(x, llvm::ConstantInt::get(i64, masks[i])), llvm::ConstantInt::get(i64, 0));
    n = B.CreateAdd(n, B.CreateSelect(zero, llvm::ConstantInt::get(i64, shifts[i]), llvm::ConstantInt::get(i64, 0)));
    x = B.CreateSelect(zero, B.CreateShl(x, llvm::ConstantInt::get(i64, shifts[i])), x);
  }
  return B.CreateSelect(B.CreateICmpEQ(original, llvm::ConstantInt::get(i64, 0)), llvm::ConstantInt::get(i64, 64), n);
}

static llvm::Value *lowerFunnelShift(llvm::CallInst *call, llvm::IRBuilder<> &B, bool right) {
  llvm::Type *i64 = call->getType();
  llvm::Value *a = call->getArgOperand(0), *b = call->getArgOperand(1), *amount = call->getArgOperand(2);
  llvm::Value *shift = B.CreateURem(amount, llvm::ConstantInt::get(i64, 64));
  llvm::Value *complement = B.CreateAnd(B.CreateNeg(shift), llvm::ConstantInt::get(i64, 63));
  llvm::Value *first = right ? B.CreateLShr(a, shift) : B.CreateShl(a, shift);
  llvm::Value *second = right ? B.CreateShl(b, complement) : B.CreateLShr(b, complement);
  return B.CreateSelect(B.CreateICmpEQ(shift, llvm::ConstantInt::get(i64, 0)), a, B.CreateOr(first, second));
}

static void normaliseVulkanIntrinsics(llvm::Function &F) {
  llvm::SmallVector<llvm::CallInst *, 16> calls;
  for (auto &BB : F)
    for (auto &I : BB)
      if (auto *call = llvm::dyn_cast<llvm::CallInst>(&I); call) {
        switch (call->getIntrinsicID()) {
          case llvm::Intrinsic::copysign:
          case llvm::Intrinsic::cttz:
          case llvm::Intrinsic::ctlz:
          case llvm::Intrinsic::fshl:
          case llvm::Intrinsic::fshr:
          case llvm::Intrinsic::umin:
          case llvm::Intrinsic::umax: calls.push_back(call); break;
          default: break;
        }
      }
  for (auto *call : calls) {
    const auto id = call->getIntrinsicID();
    llvm::Type *ty = call->getType();
    if (id == llvm::Intrinsic::copysign && !ty->isDoubleTy()) continue;
    if (id != llvm::Intrinsic::copysign && !ty->isIntegerTy(64)) continue;
    llvm::IRBuilder<> B(call);
    llvm::Value *result = nullptr;
    if (id == llvm::Intrinsic::copysign) {
      auto *intTy = llvm::IntegerType::get(F.getContext(), 64);
      llvm::APInt signBit(64, 1);
      signBit <<= 63;
      llvm::Value *magBits = B.CreateBitCast(call->getArgOperand(0), intTy);
      llvm::Value *signBits = B.CreateBitCast(call->getArgOperand(1), intTy);
      llvm::Value *mag = B.CreateAnd(magBits, llvm::ConstantInt::get(intTy, ~signBit));
      llvm::Value *sign = B.CreateAnd(signBits, llvm::ConstantInt::get(intTy, signBit));
      result = B.CreateBitCast(B.CreateOr(mag, sign), ty);
    } else if (id == llvm::Intrinsic::cttz) {
      result = lowerCttz64(call, B);
    } else if (id == llvm::Intrinsic::ctlz) {
      result = lowerCtlz64(call, B);
    } else if (id == llvm::Intrinsic::fshl || id == llvm::Intrinsic::fshr) {
      result = lowerFunnelShift(call, B, id == llvm::Intrinsic::fshr);
    } else {
      llvm::Value *a = call->getArgOperand(0), *b = call->getArgOperand(1);
      const auto pred = id == llvm::Intrinsic::umin ? llvm::ICmpInst::ICMP_ULT : llvm::ICmpInst::ICMP_UGT;
      result = B.CreateSelect(B.CreateICmp(pred, a, b), a, b);
    }
    call->replaceAllUsesWith(result);
    call->eraseFromParent();
  }
}

void llvmc::normaliseVulkanIntrinsicsForTest(llvm::Module &M) {
  for (llvm::Function &F : M)
    if (!F.isDeclaration() && !F.getEntryBlock().empty()) normaliseVulkanIntrinsics(F);
}

void llvmc::normaliseTypePunnedForTest(llvm::Module &M) {
  for (llvm::Function &F : M)
    if (!F.isDeclaration() && !F.getEntryBlock().empty()) normaliseTypePunnedAccesses(F, M.getDataLayout());
}

void llvmc::normaliseConstantAggregateForTest(llvm::Module &M) {
  for (llvm::Function &F : M)
    if (!F.isDeclaration() && !F.getEntryBlock().empty()) normaliseConstantAggregateAccesses(F, M.getDataLayout());
}

// Inlined vendor bitcode (LLVM libc's sin/cos range-reduction structs) leaves zero-fills of stack slots that
// are never read. Logical SPIR-V cannot lower a memset through a generic pointer, so drop those dead fills
// after inlining instead of handing them to the backend.
static void dropDeadAggregateZeroing(llvm::Module &M) {
  for (auto &fn : M)
    for (auto &block : fn)
      for (auto it = block.begin(); it != block.end();) {
        auto *call = llvm::dyn_cast<llvm::CallInst>(&*it++);
        if (!call) continue;
        const auto id = call->getIntrinsicID();
        if (id != llvm::Intrinsic::memset && id != llvm::Intrinsic::memcpy) continue;
        auto *slot = llvm::dyn_cast<llvm::AllocaInst>(call->getArgOperand(0)->stripPointerCasts());
        if (!slot) continue;
        bool dead = true;
        for (auto *user : slot->users()) {
          if (auto *use = llvm::dyn_cast<llvm::CallInst>(user)) {
            const auto uid = use->getIntrinsicID();
            if (uid == llvm::Intrinsic::lifetime_start || uid == llvm::Intrinsic::lifetime_end || uid == id) continue;
          }
          dead = false;
          break;
        }
        if (dead) call->eraseFromParent();
      }
}

static void scalariseForSpirv(llvm::TargetMachine &TM, llvm::Module &M, const bool logical) {
  llvm::PassBuilder PB(&TM);
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  FAM.registerPass([&] { return TM.getTargetIRAnalysis(); });

  llvm::ModulePassManager inlineLinked;
  inlineLinked.addPass(llvm::AlwaysInlinerPass());
  inlineLinked.run(M, MAM);
  dropDeadAggregateZeroing(M);
  // Drop unreachable inlined definitions before per-function passes; they still translate.
  bool dropped = true;
  while (dropped) {
    dropped = false;
    for (auto &F : llvm::make_early_inc_range(M))
      if (!F.isDeclaration() && F.hasFnAttribute(llvm::Attribute::AlwaysInline) && F.use_empty()) {
        F.eraseFromParent();
        dropped = true;
      }
    for (auto &G : llvm::make_early_inc_range(M.globals()))
      if (G.isConstant() && !G.isDeclaration() && G.use_empty()) {
        G.eraseFromParent();
        dropped = true;
      }
  }

  // O0 emits spill-everything IR and we lean on the device driver to optimise, but rusticl's Mesa nir_opt_cse runs
  // away (20GB+) on the load/store-heavy std::string-capture blob -- SROA/mem2reg the locals to SSA to defuse it
  llvm::FunctionPassManager FPM;
  FPM.addPass(llvm::SROAPass(llvm::SROAOptions::ModifyCFG));
  // hoist flat pointers back to StorageBuffer, removing the casts logical SPIR-V forbids
  FPM.addPass(llvm::InferAddressSpacesPass());
  FPM.addPass(llvm::EarlyCSEPass());
  FPM.addPass(llvm::SROAPass(llvm::SROAOptions::ModifyCFG));
  FPM.addPass(llvm::InferAddressSpacesPass());
  // no InstCombine: it folds `gep [N x T], p, 0, i` to a non-zero-first-index OpAccessChain (illegal)
  // DCE last: struct-by-pointer leaves dead aggregate loads through a ptrcast that crash translation
  FPM.addPass(llvm::DCEPass());

  // SROA above promotes the `const int&` of std::max/min into a pointer phi (OpPhi of pointers needs the
  // excluded VariablePointers capability); sink the load through it, then re-run SROA to promote the
  // freed scalar allocas and drop the now-dead pointer phi. Fold constant guard branches first so
  // an unreachable null edge cannot pin an otherwise scalarisable private aggregate.
  llvm::FunctionPassManager cleanup;
  cleanup.addPass(llvm::SROAPass(llvm::SROAOptions::ModifyCFG));
  cleanup.addPass(llvm::InferAddressSpacesPass());
  cleanup.addPass(llvm::EarlyCSEPass());
  cleanup.addPass(llvm::DCEPass());
  for (llvm::Function &F : M)
    if (!F.isDeclaration() && !F.getEntryBlock().empty()) {
      if (logical) {
        normaliseConstantAggregateAccesses(F, M.getDataLayout());
        normaliseTypePunnedAccesses(F, M.getDataLayout());
        normaliseVulkanIntrinsics(F);
      }
      FPM.run(F, FAM);
      if (logical) {
        foldNonNullPointerChecks(F);
        specialisePointersByBooleanPhi(F);
        // Full SimplifyCFG drops SPIR-V merge structure from some lowered exits. Only fold constant
        // guards, which releases otherwise unreachable null edges that pin private pointer phis.
        foldConstantBranches(F);
        sinkLoadsThroughPointerPhis(F); // a pointer OpPhi is only invalid under Vulkan's logical model
        indexPointerArithmetic(F);
        FAM.invalidate(F, llvm::PreservedAnalyses::none());
      }
      cleanup.run(F, FAM);
      if (logical) {
        // SROA can expose another constant guard around a now-scalar aggregate; finish the same
        // narrow cleanup to a fixed shape without simplifying non-constant structured branches.
        foldConstantBranches(F);
        sinkLoadsThroughPointerPhis(F);
        FAM.invalidate(F, llvm::PreservedAnalyses::none());
        cleanup.run(F, FAM);
        specialisePointersByBooleanPhi(F);
        FAM.invalidate(F, llvm::PreservedAnalyses::none());
        cleanup.run(F, FAM);
        normaliseUnitSignSelects(F);
        if (foldResourceByteOffsets(F)) {
          FAM.invalidate(F, llvm::PreservedAnalyses::none());
          cleanup.run(F, FAM);
        }
        restoreSubobjectGeps(F);
      }
      llvmc::restoreLeafGeps(F);
      if (logical) {
        normaliseByteGeps(F);
        bypassWideDivision(F);
      }
    }
  if (logical) {
    for (auto &G : llvm::make_early_inc_range(M.globals()))
      if (G.isConstant() && G.getAddressSpace() != 0 && G.use_empty()) G.eraseFromParent();
    for (llvm::GlobalVariable &G : M.globals())
      if (!G.isDeclaration() && !G.hasLocalLinkage()) {
        G.setLinkage(llvm::GlobalValue::PrivateLinkage);
        G.setComdat(nullptr);
      }
  }
}

// See
// https://github.com/pytorch/pytorch/blob/6d4d9840cd4f18232e201cbcd843ea4f6cb4aabb/torch/csrc/jit/tensorexpr/llvm_codegen.cpp#L2466
static void optimise(llvm::TargetMachine &TM, llvm::Module &M, const llvm::OptimizationLevel &level) {
  if (level == llvm::OptimizationLevel::O0) return;

  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;

  // Create the new pass manager builder.
  // Take a look at the PassBuilder constructor parameters for more
  // customization, e.g. specifying a TargetMachine or various debugging
  // options.
  llvm::PassBuilder PB(&TM);

  TM.registerPassBuilderCallbacks(PB);

  // Register all the basic analyses with the managers.
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

  llvm::ModulePassManager MPM = PB.buildPerModuleDefaultPipeline(level);
  llvm::FunctionPassManager FPM = PB.buildFunctionSimplificationPipeline(level, llvm::ThinOrFullLTOPhase::None);

  FAM.registerPass([&] { return TM.getTargetIRAnalysis(); });

  FPM.addPass(llvm::LoopVectorizePass());
  FPM.addPass(llvm::SLPVectorizerPass());

  FPM.addPass(llvm::DCEPass());
  MPM.addPass(llvm::AlwaysInlinerPass());

  MPM.run(M, MAM);
  for (auto &FF : M) {
    if (!FF.empty()) {
      FPM.run(FF, FAM);
    }
  }
}

polyast::CompileResult llvmc::compileModule(const TargetInfo &info, const compiletime::OptLevel &opt, bool emitDisassembly, llvm::Module &M,
                                            bool emitBitcode) {
  const auto start = compiler::nowMono();

  const auto useUnsafeMath = opt == compiletime::OptLevel::Ofast;
  llvm::TargetOptions options;
  options.AllowFPOpFusion = useUnsafeMath ? llvm::FPOpFusion::Fast : llvm::FPOpFusion::Standard;
  // LLVM 22 removed `TargetOptions::UnsafeFPMath` (was a meta-flag combining the granular ones
  // below). Setting all four granular flags reproduces the same fast-math semantics.
  options.NoTrappingFPMath = useUnsafeMath;
#if LLVM_VERSION_MAJOR < 23
  options.NoInfsFPMath = useUnsafeMath;
  options.NoNaNsFPMath = useUnsafeMath;
  options.NoSignedZerosFPMath = useUnsafeMath;
#endif

  const auto [genOpt, optLevel] = [](compiletime::OptLevel o) -> std::pair<llvm::CodeGenOptLevel, llvm::OptimizationLevel> {
    switch (o) {
      case compiletime::OptLevel::O0: return {llvm::CodeGenOptLevel::None, llvm::OptimizationLevel::O0};
      case compiletime::OptLevel::O1: return {llvm::CodeGenOptLevel::Less, llvm::OptimizationLevel::O1};
      case compiletime::OptLevel::O2: return {llvm::CodeGenOptLevel::Default, llvm::OptimizationLevel::O2};
      case compiletime::OptLevel::O3: // fallthrough
      case compiletime::OptLevel::Ofast: return {llvm::CodeGenOptLevel::Aggressive, llvm::OptimizationLevel::O3};
    }
    return {llvm::CodeGenOptLevel::Default, llvm::OptimizationLevel::O2};
  }(opt);

  // We have two groups of targets:
  //  * Ones that are enabled via LLVM_TARGETS_TO_BUILD, these will have a llvm::Target and we can create a TargetMachine from it
  //  * Targets that aren't registered like SPIRV, we know the data layout of these but nothing else.

  if (!info.target && !info.layout) {
    throw std::logic_error(info.triple.str() + " has no known data layout or registered LLVM target.");
  }

  const auto isSpirvTriple = info.triple.isSPIRV();
  for (llvm::Function &F : M.functions())
    setFunctionAttributes(isSpirvTriple ? "" : info.cpu.uArch, isSpirvTriple ? "" : info.cpu.features, F, useUnsafeMath);

  using TargetMachine = llvm::TargetMachine;

  const auto mkLLVMTargetMachine = [](const TargetInfo &info, const llvm::TargetOptions &options, const llvm::CodeGenOptLevel &level) {
    // XXX RuntimeDyld objects can land anywhere in the address space:
    // - x86_64: Large emits `.ltext` which SectionMemoryManager leaves non-executable, so use Medium.
    // - AArch64 COFF: Large emits ADRP+ADD+BLR; RuntimeDyldCOFFAArch64 only synthesises stubs
    //   for BRANCH26, so ADRP+ADD external refs land in unmapped VA when ucrtbase et al. sit
    //   more than +-4GB from the JIT slab. Use Small here so codegen emits plain `BL sym` and
    //   RTDyld inserts its 20-byte MOVZ/MOVK/BR stub when the target is out of +-128MB range.
    // - AArch64 Mach-O: Large emits MOVZ/MOVK via Mach-O-specific absolute relocations; keep it.
    const auto isSpirv = info.triple.isSPIRV();
    const auto codeModel = [&] {
      // XXX JITLink resolves GOTOFF64 against an empty GOT to address 0, which Medium emits for large data
      if (info.triple.getArch() == llvm::Triple::x86_64 && info.triple.isOSBinFormatELF()) return llvm::CodeModel::Small;
      if (info.triple.getArch() != llvm::Triple::aarch64) return llvm::CodeModel::Medium;
      return info.triple.isOSBinFormatCOFF() ? llvm::CodeModel::Small : llvm::CodeModel::Large;
    }();
    auto *tm = static_cast<TargetMachine *>(info.target->createTargetMachine( //
        info.triple,                                                          //
        isSpirv ? "" : info.cpu.uArch,                                        //
        isSpirv ? "" : info.cpu.features,                                     //
        options, llvm::Reloc::Model::PIC_, codeModel, level));
    return std::unique_ptr<TargetMachine>(tm);
  };

  const auto bindLLVMTargetMachineDataLayout = [&](TargetMachine &TM, llvm::Module &M) {
    if (M.getDataLayout().isDefault()) {
      M.setDataLayout(TM.createDataLayout());
    }
    M.setTargetTriple(TM.getTargetTriple());
  };

  const auto mkLLVMTargetMachineArtefact = [optLevel, genOpt, useUnsafeMath](TargetMachine &TM,                               //
                                                                             const std::optional<llvm::CodeGenFileType> &tpe, //
                                                                             const llvm::Module &m0,                          //
                                                                             std::vector<polyast::CompileEvent> &events,
                                                                             const bool emplaceEvent) {
    auto m = llvm::CloneModule(m0);
    const auto iselPassStart = compiler::nowMono();
    llvm::SmallVector<char, 0> objBuffer;
    llvm::raw_svector_ostream objStream(objBuffer);
    {
      const auto optPassStart = compiler::nowMono();

      // SPIRV: skip the host-side opt pipeline; FunctionAttrs would infer memory(none) -> Pure ->
      // OpUnreachable. The driver / SPIRV-Tools run their own passes on the blob. We do still
      // need to inline `inline`/`always_inline` callees -- IGC's SPIR-V loader doesn't reliably
      // resolve nested empty-functor wrappers (e.g. polystl `transform_reduce` with
      // `std::multiplies<>`/`std::plus<>`), and uninlined calls produce zero results.
      const auto isSpirv = TM.getTargetTriple().isSPIRV();
      // SPIR-V debug info can balloon Mesa's Intel brw compiler to 30 GB+
      llvm::StripDebugInfo(*m);
      // Link vendor bodies before optimise so the inliner can fold them in.
      linkVendorDeviceLibs(*m, TM.getTargetTriple(), TM.getTargetCPU());
      if (!isSpirv) {
        for (llvm::Function &F : m->functions())
          setFunctionAttributes(TM.getTargetCPU(), TM.getTargetFeatureString(), F, useUnsafeMath);
        optimise(TM, *m, optLevel);
#if LLVM_VERSION_MAJOR >= 23
        // XXX codegen reads fast-math per instruction from LLVM 23; set after optimise so the middle-end input is unchanged
        if (useUnsafeMath)
          for (llvm::Function &F : m->functions())
            for (llvm::Instruction &I : llvm::instructions(F))
              if (llvm::isa<llvm::FPMathOperator>(I)) {
                I.setHasNoNaNs(true);
                I.setHasNoInfs(true);
                I.setHasNoSignedZeros(true);
              }
#endif
      }
      verifyKernelSymbols(*m, TM.getTargetTriple());

      if (isSpirv) {
        // XXX SPIR-V uses its own translate API; the generic addPassesToEmitFile path crashes
        // inside RegAlloc on SPIR-V due to subtarget init order.
        // promote the O0 spill-everything allocas to SSA before translate: we emit unoptimised IR and lean on the
        // device driver to optimise, but rusticl's Mesa nir_opt_cse runs away (20GB+) on the load/store-heavy
        // std::string-capture blob; SROA shrinks the kernel ~10x and sidesteps that
        scalariseForSpirv(TM, *m, TM.getTargetTriple().getOS() == llvm::Triple::Vulkan);
        const bool isVulkanOS = TM.getTargetTriple().getOS() == llvm::Triple::Vulkan;
        if (isVulkanOS) declareFloatControls(*m);
        if (emplaceEvent && captureModuleIr())
          events.emplace_back(compiler::nowMs(), 0, "llvm_to_spirv_ir", module2Ir(*m), std::vector<polyast::CompileEvent>{});
        // Vulkan forces CodeGenOptLevel::None: at O1+ LoopStrengthReduce rewrites the array GEP into a
        // pointer induction var with no logical SPIR-V form; physical SPIR-V keeps genOpt
        const auto spvOpt = TM.getTargetTriple().getOS() == llvm::Triple::Vulkan ? llvm::CodeGenOptLevel::None : genOpt;
        std::string spvBlob, errMsg;
        std::optional<uint64_t> arenaViewStart;
        if (const auto *views = m->getNamedMetadata(ArenaViewStartMetadata); views && views->getNumOperands() > 0)
          if (const auto *value = llvm::mdconst::dyn_extract<llvm::ConstantInt>(views->getOperand(0)->getOperand(0)))
            arenaViewStart = value->getZExtValue();
        const std::vector<std::string> allowExt =
            isVulkanOS ? std::vector<std::string>{"SPV_KHR_float_controls"} : std::vector<std::string>{};
        const bool ok = llvm::SPIRVTranslate(m.get(), spvBlob, errMsg, allowExt, spvOpt, TM.getTargetTriple());
        if (!ok) throw std::logic_error("SPIRVTranslate failed: " + errMsg);
        // XXX LLVM SPIRVTranslate emits OpConstantNull for u32 zero constants. SPIR-V's
        // OpInBoundsPtrAccessChain forbids that for the structure-member index (must be
        // OpConstant). Intel IGC silently miscompiles such kernels (e.g. polystl
        // `transform_reduce` with `std::multiplies<>` returns 0). Rewrite each
        // `OpConstantNull %u32 %id` into `OpConstant %u32 %id 0` (u32 only, leaving
        // `OpConstantNull %ulong` and pointer-null alone).
        spvBlob = patchSpirvConstantNull(std::move(spvBlob));
        spvBlob = normaliseSpirvNarrowIntegerOperands(std::move(spvBlob));
        // only Vulkan's logical memory model assumes no-alias by default; OpenCL is C-like (may-alias), already sound
        if (TM.getTargetTriple().getOS() == llvm::Triple::Vulkan) {
          spvBlob = lowerSpirvControlBarrierCalls(std::move(spvBlob));
          spvBlob = declareSpirvNarrowAccess(std::move(spvBlob));
          spvBlob = patchSpirvAliased(std::move(spvBlob));
          spvBlob = llvmc::patchSpirvWorkgroupSpecConstant(std::move(spvBlob));
          verifyVulkanModule(spvBlob, TM.getTargetTriple());
        }
        if (arenaViewStart)
          spvBlob = appendSpirvModuleProcessed(std::move(spvBlob), "polyregion.arena-view-start=" + std::to_string(*arenaViewStart));
        objBuffer.append(spvBlob.begin(), spvBlob.end());
      } else {
        llvm::legacy::PassManager PM;
        auto *MMIWP = new llvm::MachineModuleInfoWrapperPass(&TM); // pass manager takes owner of this
        PM.add(MMIWP);
        PM.add(llvm::createTargetTransformInfoWrapperPass(TM.getTargetIRAnalysis()));
        const auto &TOpts = TM.Options;
        PM.add(new llvm::RuntimeLibraryInfoWrapper(TM.getTargetTriple(), TOpts.ExceptionModel, TOpts.FloatABIType, TOpts.EABIVersion,
                                                   TOpts.MCOptions.ABIName, TOpts.VecLib));
        llvm::TargetPassConfig *PassConfig = TM.createPassConfig(PM);
        PassConfig->setDisableVerify(true);
        PM.add(PassConfig);

        if (PassConfig->addISelPasses()) throw std::logic_error("No ISEL");
        PassConfig->addMachinePasses();
        PassConfig->setInitialized();

        if (tpe) {
          if (llvm::TargetPassConfig::willCompleteCodeGenPipeline()) {
            TM.addAsmPrinter(PM, objStream, nullptr, *tpe, MMIWP->getMMI().getContext());
          }
        }
        PM.run(*m);
      }
      if (emplaceEvent) {
        events.emplace_back(compiler::nowMs(), compiler::elapsedNs(optPassStart), "llvm_to_obj_opt",
                            captureModuleIr() ? module2Ir(*m) : std::string{}, std::vector<polyast::CompileEvent>{});
      }
    }
    return std::make_tuple(std::move(m), objBuffer, compiler::nowMs(), compiler::elapsedNs(iselPassStart));
  };

  const auto objectSize = [](const llvm::SmallVector<char, 0> &xs) {
    return std::to_string(static_cast<float>(xs.size_in_bytes()) / 1024) + "KiB";
  };

  const auto collectPrecisionFeatures = [](const llvm::Module &M) {
    bool usesFp64 = false, usesFp16 = false, usesInt64 = false;
    const auto inspect = [&](const llvm::Type *t, const auto &self) -> void {
      if (!t) return;
      if (t->isDoubleTy()) usesFp64 = true;
      else if (t->isHalfTy()) usesFp16 = true;
      else if (t->isIntegerTy(64)) usesInt64 = true;
      for (const llvm::Type *sub : t->subtypes())
        self(sub, self);
    };
    for (const auto &F : M)
      for (const auto &BB : F)
        for (const auto &I : BB) {
          inspect(I.getType(), inspect);
          for (const auto &op : I.operands())
            inspect(op->getType(), inspect);
        }
    std::vector<std::string> out;
    if (usesFp64) out.emplace_back("fp64");
    if (usesFp16) out.emplace_back("fp16");
    if (usesInt64) out.emplace_back("int64");
    return out;
  };

  std::vector<polyast::CompileEvent> events;

  switch (info.triple.getOS()) {
    case llvm::Triple::AMDHSA: {
      // XXX Pin COv4 to match libclc (built with -mcode-object-version=none): COv5+ relocates the
      // hidden kernarg slots, so libclc's get_global_id() reads the wrong one and is off-by-1.
      if (!M.getModuleFlag("amdhsa_code_object_version")) M.addModuleFlag(llvm::Module::Error, "amdhsa_code_object_version", 400);
      auto llvmTM = mkLLVMTargetMachine(info, options, genOpt);
      bindLLVMTargetMachineDataLayout(*llvmTM, M);
      // We need to link the object file for AMDGPU at this stage to get a working ELF binary.
      // This can only be done with LLD so just do it here after compiling.
      auto [_, object, objectStart, objectElapsed] = //
          mkLLVMTargetMachineArtefact(*llvmTM, llvm::CodeGenFileType::ObjectFile, M, events, true);
      events.emplace_back(objectStart, objectElapsed, "llvm_to_obj", objectSize(object), std::vector<polyast::CompileEvent>{});
      if (emitDisassembly) {
        auto [m, assembly, assemblyStart, assemblyElapsed] = //
            mkLLVMTargetMachineArtefact(*llvmTM, llvm::CodeGenFileType::AssemblyFile, M, events, false);
        events.emplace_back(assemblyStart, assemblyElapsed, "llvm_to_asm", std::string(assembly.begin(), assembly.end()),
                            std::vector<polyast::CompileEvent>{});
      }
      const llvm::StringRef objectString(object.begin(), object.size());
      const llvm::MemoryBufferRef kernelObject(objectString, "kernel.hsaco");
      // XXX Don't strip AMDGCN ELFs as hipModuleLoad will report "Invalid ptx". GC and optimisation is fine.
      const auto linkerStart = compiler::nowMono();
      auto [err, result] = backend::lld_lite::linkElf({"-shared", "--gc-sections", "-O3", "--no-undefined"}, {kernelObject});
      const auto linkerElapsed = compiler::elapsedNs(linkerStart);
      events.emplace_back(compiler::nowMs(), linkerElapsed, "lld_link_amdgpu", "", std::vector<polyast::CompileEvent>{});
      if (!result) { // linker failed
        return {{}, {info.cpu.uArch}, events, {}, "Linker did not complete normally: " + err.value_or("(no message reported)"), {}};
      } else { // linker succeeded, still report any stdout to as message
        auto features = collectPrecisionFeatures(M);
        features.insert(features.begin(), info.cpu.uArch);
        return {std::vector<int8_t>(result->begin(), result->end()), features, events, {}, err.value_or(""), {}};
      }
    }
    case llvm::Triple::CUDA: {
      auto llvmTM = mkLLVMTargetMachine(info, options, genOpt);
      bindLLVMTargetMachineDataLayout(*llvmTM, M);
      // NVIDIA's documentation only supports up-to PTX generation and ingestion via the CUDA driver API, so we can't
      // assemble the PTX to a CUBIN (SASS). Given that PTX ingestion is supported, we just generate that for now.
      // XXX ignore emitDisassembly here as PTX *is* the binary
      auto [_, ptx, ptxStart, ptxElapsed] = //
          mkLLVMTargetMachineArtefact(*llvmTM, llvm::CodeGenFileType::AssemblyFile, M, events, true);
      // The NVPTX backend used to grow `.ptr .shared` kernel parameters that crash `cuModuleLoad`
      // with `CUDA_ERROR_INVALID_IMAGE` (LLVM PR 114874). The polyc NVPTX postProcessModule pass
      // now eliminates those parameters in favour of an `extern .shared` global, so no PTX-level
      // patching is needed.
      auto ptxStr = std::string(ptx.begin(), ptx.end());
      events.emplace_back(ptxStart, ptxElapsed, "llvm_to_ptx", ptxStr, std::vector<polyast::CompileEvent>{});
      auto features = collectPrecisionFeatures(M);
      features.insert(features.begin(), info.cpu.uArch);
      return {std::vector<int8_t>(ptxStr.begin(), ptxStr.end()), features, events, {}, "", {}};
    }
    default: {
      auto features = info.cpu.features ^ split(",");
      if (!info.triple.isSPIRV()) {
        llvm_shared::collectCPUFeatures(info.cpu.uArch, info.triple.getArch(), features);
      }

      if (emitBitcode) {
        // serialise IR as bitcode; the mirror bodies are optimised when linked into the user TU
        auto llvmTM = mkLLVMTargetMachine(info, options, genOpt);
        bindLLVMTargetMachineDataLayout(*llvmTM, M);
        llvm::SmallVector<char, 0> bc;
        llvm::raw_svector_ostream bcStream(bc);
        llvm::WriteBitcodeToFile(M, bcStream);
        events.emplace_back(compiler::nowMs(), compiler::elapsedNs(start), "llvm_to_bc", objectSize(bc),
                            std::vector<polyast::CompileEvent>{});
        features ^= concat(collectPrecisionFeatures(M));
        return {std::vector<int8_t>(bc.begin(), bc.end()), features, events, {}, "", {}};
      }

      auto llvmTM = mkLLVMTargetMachine(info, options, genOpt);
      bindLLVMTargetMachineDataLayout(*llvmTM, M);
      auto [_, object, objectStart, objectElapsed] =
          mkLLVMTargetMachineArtefact(*llvmTM, llvm::CodeGenFileType::ObjectFile, M, events, true);
      events.emplace_back(objectStart, objectElapsed, "llvm_to_obj", objectSize(object), std::vector<polyast::CompileEvent>{});

      std::vector<int8_t> binary(object.begin(), object.end());
      if (emitDisassembly) {
        auto [_, assembly, assemblyStart, assemblyElapsed] =
            mkLLVMTargetMachineArtefact(*llvmTM, llvm::CodeGenFileType::AssemblyFile, M, events, false);
        events.emplace_back(assemblyStart, assemblyElapsed, "llvm_to_asm", std::string(assembly.begin(), assembly.end()),
                            std::vector<polyast::CompileEvent>{});
      }
      features ^= concat(collectPrecisionFeatures(M));
      if (info.triple.getOS() == llvm::Triple::Vulkan)
        features ^= concat(spirvNarrowAccessFeatures(std::string(object.begin(), object.end())));
      return {binary, features, events, {}, "", {}};
    }
  }
}
