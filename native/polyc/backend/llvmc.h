#pragma once

#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Target/TargetMachine.h"

#include "polyregion/compat.h"

#include "ast.h"
#include "compiler.h"

namespace polyregion::backend::llvmc {

POLYREGION_EXPORT void initialise();

POLYREGION_EXPORT llvm::Triple defaultHostTriple();

struct POLYREGION_EXPORT CpuInfo {
  POLYREGION_EXPORT std::string uArch, features;
};

struct POLYREGION_EXPORT TargetInfo {
  POLYREGION_EXPORT llvm::Triple triple;
  POLYREGION_EXPORT std::optional<llvm::DataLayout> layout;
  POLYREGION_EXPORT const llvm::Target *target;
  POLYREGION_EXPORT CpuInfo cpu;
  POLYREGION_EXPORT llvm::DataLayout resolveDataLayout() const;
};

POLYREGION_EXPORT const CpuInfo &hostCpuInfo();
POLYREGION_EXPORT const llvm::Target *targetFromTriple(const llvm::Triple &tripleName);
POLYREGION_EXPORT Pair<Opt<std::string>, std::string> verifyModule(const llvm::Module &mod);
POLYREGION_EXPORT bool captureModuleIr();
POLYREGION_EXPORT void dropDeadAggregateZeroing(llvm::Module &M);
// Internal translation seam kept visible for focused static-library tests; this is not part of the shared ABI.
[[nodiscard]] std::string normaliseSpirvNarrowIntegerOperands(std::string spv);
// appends an OpModuleProcessed after the debug instructions, which no dead-code elimination can drop
[[nodiscard]] std::string patchSpirvWorkgroupSpecConstant(std::string spv);
[[nodiscard]] std::string appendSpirvModuleProcessed(std::string spv, std::string_view text);
void restoreLeafGeps(llvm::Function &F);
// Internal normalisation seams kept visible for focused static-library tests.
void normaliseTypePunnedForTest(llvm::Module &M);
void normaliseConstantAggregateForTest(llvm::Module &M);
void normaliseVulkanIntrinsicsForTest(llvm::Module &M);
// module metadata naming the first binding of a logical kernel's arena views
inline constexpr auto ArenaViewStartMetadata = "polyregion.arena_view_start";
POLYREGION_EXPORT polyast::CompileResult compileModule(const TargetInfo &info, const compiletime::OptLevel &opt, bool emitDisassembly,
                                                       llvm::Module &M, bool emitBitcode = false);

POLYREGION_EXPORT std::string findInDirs(llvm::StringRef name, llvm::ArrayRef<llvm::StringRef> dirs);
POLYREGION_EXPORT std::string findVendorBitcode(llvm::StringRef name);
POLYREGION_EXPORT bool linkVendorBitcodeFile(llvm::Module &M, llvm::StringRef path);

} // namespace polyregion::backend::llvmc
