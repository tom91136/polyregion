#include "reflect-stack.h"

#include <optional>
#include <unordered_set>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

#include "aspartame/all.hpp"

#include "polyregion/conventions.h"
#include "polyregion/llvm_ir.hpp"

#include "reflect-rt/rt_reflect.hpp"

using namespace aspartame;
using namespace polyregion;

namespace {
constexpr unsigned GlobalRecordPriority = 101;

bool isSanitizerRegistration(const llvm::GlobalVariable &G) {
  const auto section = G.getSection();
  return section.contains_insensitive("asan_globals") || section.contains_insensitive("ASAN$GL");
}

bool recordsGlobal(const llvm::GlobalVariable &G) {
  return G.getAddressSpace() == 0 && !G.isDeclaration() && !G.isConstant() && !G.isThreadLocal() && !G.hasAppendingLinkage()
         && !G.hasAvailableExternallyLinkage() && !G.getName().starts_with("llvm.") && G.getSection() != "llvm.metadata"
         && !isSanitizerRegistration(G);
}

llvm::DenseMap<const llvm::GlobalVariable *, uint64_t> redzonedSizes(const llvm::Module &M) {
  llvm::DenseMap<const llvm::GlobalVariable *, uint64_t> sizes;
  for (const auto &D : M.globals()) {
    if (!D.hasInitializer() || !isSanitizerRegistration(D)) continue;
    const auto *entry = llvm::dyn_cast<llvm::ConstantStruct>(D.getInitializer());
    if (!entry || entry->getNumOperands() < 2) continue;
    const auto *begin = llvm::dyn_cast<llvm::ConstantExpr>(entry->getOperand(0));
    const auto *size = llvm::dyn_cast<llvm::ConstantInt>(entry->getOperand(1));
    if (!begin || !size || begin->getOpcode() != llvm::Instruction::PtrToInt) continue;
    const auto *value = llvm::dyn_cast<llvm::GlobalValue>(begin->getOperand(0)->stripPointerCasts());
    if (const auto *G = value ? llvm::dyn_cast_or_null<llvm::GlobalVariable>(value->getAliaseeObject()) : nullptr)
      sizes[G] = size->getZExtValue();
  }
  return sizes;
}

void recordGlobals(llvm::Module &M, llvm::FunctionCallee recordFn, llvm::FunctionCallee releaseFn, const bool verbose) {
  if (M.functions() | exists([](const llvm::Function &F) { return F.hasFnAttribute(llvm::Attribute::SanitizeHWAddress); })) return;
  auto &C = M.getContext();
  const auto &DL = M.getDataLayout();
  auto *sizeTy = llvm::Type::getIntNTy(C, DL.getPointerSizeInBits());
  auto *voidFnTy = llvm::FunctionType::get(llvm::Type::getVoidTy(C), false);

  const auto redzoned = redzonedSizes(M);
  const auto sizeOf = [&](const llvm::GlobalVariable &G) {
    const auto it = redzoned.find(&G);
    return it != redzoned.end() ? it->second : DL.getTypeAllocSize(G.getValueType()).getFixedValue();
  };
  const auto globals = M.globals() | filter([&](const auto &G) { return recordsGlobal(G) && sizeOf(G) != 0; })
                       | map([&](auto &G) { return std::pair{&G, sizeOf(G)}; }) | to_vector();
  if (globals.empty()) return;

  const auto emit = [&](const char *name, llvm::FunctionCallee fn, const bool withSize) {
    auto *F = llvm::Function::Create(voidFnTy, llvm::GlobalValue::InternalLinkage, name, M);
    llvm::IRBuilder B(llvm::BasicBlock::Create(C, "entry", F));
    for (const auto &[G, sizeBytes] : globals) {
      const auto type = B.getInt8(to_integral(rt_reflect::Type::StaticData));
      if (withSize) B.CreateCall(fn, {G, llvm::ConstantInt::get(sizeTy, sizeBytes), type});
      else B.CreateCall(fn, {G, type});
    }
    B.CreateRetVoid();
    return F;
  };
  llvm::appendToGlobalCtors(M, emit("__polyreflect_record_globals", recordFn, true), GlobalRecordPriority);
  llvm::appendToGlobalDtors(M, emit("__polyreflect_release_globals", releaseFn, false), GlobalRecordPriority);
  if (verbose) llvm::errs() << "[ReflectStackPass] Recording " << globals.size() << " globals\n";
}
} // namespace

static bool runSplice(llvm::Module &M, const bool verbose) {
  auto &C = M.getContext();
  // XXX getOrInsertFunction: bodies live in polystl-static / polydco-static.
  auto *i8Ty = llvm::Type::getInt8Ty(C);
  // XXX size arg is size_t; track ptr width, else aarch32 mints i64 into i32 sig
  auto *sizeTy = llvm::Type::getIntNTy(C, M.getDataLayout().getPointerSizeInBits());
  auto *voidTy = llvm::Type::getVoidTy(C);
  auto *ptrTy = llvm::PointerType::get(C, 0);
  auto *recordTy = llvm::FunctionType::get(voidTy, {ptrTy, sizeTy, i8Ty}, false);
  auto *releaseTy = llvm::FunctionType::get(voidTy, {ptrTy, i8Ty}, false);
  auto *RecordFn = llvm::cast<llvm::Function>(M.getOrInsertFunction("_rt_record", recordTy).getCallee());
  auto *ReleaseFn = llvm::cast<llvm::Function>(M.getOrInsertFunction("_rt_release", releaseTy).getCallee());

  std::unordered_set<llvm::Function *> Protected;
  llvm_shared::findFunctionsWithStringAnnotations(M, [&](llvm::Function *F, llvm::StringRef Annotation) {
    if (F &&                                                //
        (Annotation == POLYREFLECT_RT_PROTECT_ANNOTATION || //
         Annotation == POLYREFLECT_RT_ODR_ANNOTATION))
      Protected.emplace(F);
  });
  for (llvm::Function &F : M)
    if (F.hasFnAttribute(POLYREFLECT_RT_PROTECT_ANNOTATION)) Protected.emplace(&F);
  // XXX Transitive close: any function reachable from a protected one is also protected, else
  // the alloca walk below instruments stdlib helpers (e.g. std::atomic::load) inlined or called
  // from _rt_record's body and the inserted _rt_record calls recurse.
  std::vector<llvm::Function *> WorkList(Protected.begin(), Protected.end());
  while (!WorkList.empty()) {
    llvm::Function *F = WorkList.back();
    WorkList.pop_back();
    if (F->isDeclaration()) continue;
    for (llvm::BasicBlock &BB : *F) {
      for (llvm::Instruction &I : BB) {
        const auto *CB = llvm::dyn_cast<llvm::CallBase>(&I);
        if (!CB || CB->getIntrinsicID() != llvm::Intrinsic::not_intrinsic) continue;
        if (auto *Callee = CB->getCalledFunction()) {
          if (!Callee->isDeclaration() && Protected.emplace(Callee).second) WorkList.push_back(Callee);
        } else if (verbose) {
          // XXX Indirect call - we can't statically prove the callee is safe. The alloca walk
          // proceeds anyway; if recursion shows up at runtime, the indirect callee needs an
          // explicit polyreflect-rt-protect annotation.
          llvm::errs() << "[ReflectStackPass] Indirect call in protected function " << F->getName()
                       << "; unable to extend Protected set transitively\n";
        }
      }
    }
  }

  for (llvm::Function &F : M) {
    if (F.isDeclaration()) continue;
    if (Protected ^ contains(&F)) {
      if (verbose) llvm::errs() << "[ReflectStackPass] Skipping protected function " << F.getName() << "\n";
      continue;
    }

    const auto Allocas = F.getEntryBlock() | collect([](auto &I) -> std::optional<llvm::AllocaInst *> {
                           if (auto *AI = llvm::dyn_cast<llvm::AllocaInst>(&I)) return AI;
                           return {};
                         }) //
                         | to_vector();
    if (Allocas.empty()) continue;

    const llvm::DILocation *zeroDebugLoc{};
    if (auto *const SP = F.getSubprogram()) zeroDebugLoc = llvm::DILocation::get(C, 0, 0, SP);

    if (verbose) llvm::errs() << "[ReflectStackPass] In " << F.getName() << " (" << Allocas.size() << " allocas)\n";

    const std::unordered_set<const llvm::Value *> Tracked(Allocas.begin(), Allocas.end());
    const auto Markers = llvm::instructions(F) | collect([&](auto &I) -> std::optional<llvm::IntrinsicInst *> {
                           auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(&I);
                           if (II && II->isLifetimeStartOrEnd() && Tracked ^ contains(llvm::getUnderlyingObject(II->getArgOperand(0))))
                             return II;
                           return {};
                         }) //
                         | to_vector();
    for (auto *II : Markers)
      II->eraseFromParent();

    // XXX Anchor record/release on the alloca and on each return, not on llvm.lifetime_*. clang
    // only emits lifetime intrinsics at -O1+, and an alloca-scoped record is correct (just less
    // precise) for any opt level - polyreflect only needs the pointer to be tracked while the
    // kernel can observe it, which the function-scoped window always covers.
    for (auto *AI : Allocas) {
      llvm::IRBuilder B(AI->getNextNode());
      const auto sizeBytes = AI->getAllocationSize(M.getDataLayout()).value_or(llvm::TypeSize::getFixed(0)).getFixedValue();
      if (sizeBytes == 1) B.CreateMemSet(AI, B.getInt8(0), B.getInt64(1), AI->getAlign());
      auto *const Call =
          B.CreateCall(RecordFn, {AI, llvm::ConstantInt::get(sizeTy, sizeBytes), B.getInt8(to_integral(rt_reflect::Type::StackAlloc))});
      if (zeroDebugLoc) Call->setDebugLoc(zeroDebugLoc);
    }
    for (llvm::BasicBlock &BB : F) {
      if (auto *Ret = llvm::dyn_cast<llvm::ReturnInst>(BB.getTerminator())) {
        llvm::IRBuilder B(Ret);
        auto *const dealloc = B.getInt8(to_integral(rt_reflect::Type::StackFree));
        for (auto *AI : Allocas) {
          auto *const Call = B.CreateCall(ReleaseFn, {AI, dealloc});
          if (zeroDebugLoc) Call->setDebugLoc(zeroDebugLoc);
        }
      }
    }
  }
  recordGlobals(M, RecordFn, ReleaseFn, verbose);
  return true;
}

polyreflect::ReflectStackPass::ReflectStackPass(const bool verbose) : verbose(verbose) {}
llvm::PreservedAnalyses polyreflect::ReflectStackPass::run(llvm::Module &M, llvm::ModuleAnalysisManager &) const {
  if (runSplice(M, verbose)) return llvm::PreservedAnalyses::none();
  return llvm::PreservedAnalyses::all();
}
