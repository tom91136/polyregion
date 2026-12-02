#include "reflect-mem.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stack>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "llvm/ADT/MapVector.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LazyCallGraph.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/MemoryLocation.h"
#include "llvm/Analysis/ModuleSummaryAnalysis.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/AbstractCallSite.h"
#include "llvm/IR/Argument.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/ConstantFold.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/EHPersonalities.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/ModuleSlotTracker.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Value.h"
#include "llvm/Pass.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/LoopSimplify.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"

#include "aspartame/all.hpp"
#include "aspartame/ext/llvm.hpp"

#include "polyregion/conventions.h"
#include "polyregion/interval.hpp"
#include "polyregion/llvm_dyn.hpp"
#include "polyregion/llvm_ir.hpp"

namespace {

using namespace aspartame;
using namespace polyregion;

const llvm::ConstantInt *getConstantInt(llvm::Value *v, const llvm::DataLayout &DL) {
  if (const auto *CI = dyn_cast<llvm::ConstantInt>(v)) return CI;
  if (const auto *CE = dyn_cast<llvm::Constant>(v)) {
    if (llvm::Constant *C = llvm::ConstantFoldConstant(CE, DL)) return dyn_cast<llvm::ConstantInt>(C);
  }
  if (const auto *Inst = dyn_cast<llvm::Instruction>(v)) {
    if (llvm::Constant *C = llvm::ConstantFoldInstruction(Inst, DL)) return dyn_cast<llvm::ConstantInt>(C);
  }
  return {};
}

struct MemAccess {
  enum class Kind : char { ReadOnly = 'R', WriteOnly = 'W', ReadWrite = 'B' };

  Kind kind;
  llvm::Value *origin;
  llvm::Value *unitInBytes;
  llvm::Value *sizeInBytes;

  static Kind combine(const Kind &l, const Kind &r) {
    if (l == Kind::ReadOnly && r == Kind::ReadOnly) return Kind::ReadOnly;
    if (l == Kind::WriteOnly && r == Kind::WriteOnly) return Kind::WriteOnly;
    return Kind::ReadWrite;
  }

  static std::optional<MemAccess> resolve(llvm::LLVMContext &C, llvm::Instruction *I) {

    const bool isRead = I->mayReadFromMemory();
    const bool isWrite = I->mayWriteToMemory();
    if (!(isRead || isWrite)) return {}; // doesn't touch memory

    auto access = Kind::ReadWrite;
    if (isRead && !isWrite) access = Kind::ReadOnly;
    if (!isRead && isWrite) access = Kind::WriteOnly;

    const auto intConst = [&](const size_t size, const size_t value) {
      auto *const ty = llvm::IntegerType::getIntNTy(C, size);
      return llvm::ConstantInt::get(ty, llvm::APInt(ty->getBitWidth(), value));
    };

    const auto singleUnit = [&](llvm::Value *operand, const llvm::Type *tpe) {
      auto *const unitSize = intConst(64, tpe->getScalarSizeInBits() / 8);
      return MemAccess{
          .kind = access,
          .origin = operand,
          .unitInBytes = unitSize, //
          .sizeInBytes = unitSize  // unitSize * 1
      };
    };
    // XXX GEP doesn't actually have memory effects
    if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(I)) return singleUnit(LI->getPointerOperand(), LI->getAccessType());
    else if (auto *SI = llvm::dyn_cast<llvm::StoreInst>(I)) return singleUnit(SI->getPointerOperand(), SI->getAccessType());
    else if (auto *ARMWI = llvm::dyn_cast<llvm::AtomicRMWInst>(I)) return singleUnit(ARMWI->getPointerOperand(), ARMWI->getAccessType());
    else if (auto *ACXI = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(I)) return singleUnit(ACXI->getPointerOperand(), ACXI->getAccessType());
    else if (auto *VAI = llvm::dyn_cast<llvm::VAArgInst>(I)) return singleUnit(VAI->getPointerOperand(), VAI->getAccessType());
    else {
      if (const auto *CI = llvm::dyn_cast<llvm::CallInst>(I)) {
        switch (CI->getIntrinsicID()) {
          case llvm::Intrinsic::memcpy: [[fallthrough]];
          case llvm::Intrinsic::memmove: [[fallthrough]];
          case llvm::Intrinsic::memset: {
            return MemAccess{.kind = access,                 //
                             .origin = CI->getArgOperand(0), //
                             .unitInBytes = intConst(64, 1), //
                             .sizeInBytes = CI->getArgOperand(2)};
          }
          default: break;
        }
      }
    }
    return {};
  }
};

// XXX Value::print without a tracker renumbers the whole module on every call
class ValuePrinter {
  const llvm::Module &M;
  std::optional<llvm::ModuleSlotTracker> mst;

public:
  explicit ValuePrinter(const llvm::Module &M) : M(M) {}
  // the tracker numbers each function once, so values created after that need a fresh one
  void invalidate() { mst.reset(); }
  std::string operator()(const llvm::Value &V) {
    if (llvm::isa<llvm::Function>(V)) return V.getName().str();
    if (!mst) mst.emplace(&M, false);
    std::string s;
    llvm::raw_string_ostream os(s);
    V.print(os, *mst);
    return s;
  }
};

class CoarseGrainedTaintAnalysis {

  std::unordered_set<llvm::Value *> tainted;
  std::stack<llvm::Value *> workList;
  std::unordered_multimap<llvm::Value *, llvm::Value *> globals;
  std::function<bool(llvm::Function *)> fnPredicate = [](const auto &) { return true; };
  bool debug = false;
  std::optional<ValuePrinter> show;

  bool isTainted(llvm::Value *V) const { return tainted ^ contains(V); }

  bool isReturnTainted(llvm::Function *F) const {
    return llvm::make_range(F->begin(), F->end()) ^ exists([&](const llvm::BasicBlock &BB) {
             const auto *const RI = llvm::dyn_cast<llvm::ReturnInst>(BB.getTerminator());
             return RI && RI->getReturnValue() && isTainted(RI->getReturnValue());
           });
  }

  void taint(llvm::Value *V) {

    if (llvm::isa<llvm::ConstantPointerNull>(V)) return;

    if (const auto *const GV = llvm::dyn_cast<llvm::GlobalVariable>(V)) { // skip LLVM globals
      if (GV->getSection() == "llvm.metadata") return;
      if (const auto name = GV->getName();      //
          name == "@llvm.global.annotations" || //
          name == "@llvm.used")
        return;
    }

    if (const auto *const F = llvm::dyn_cast<llvm::Function>(V)) {
      switch (F->getIntrinsicID()) {
        case llvm::Intrinsic::annotation: [[fallthrough]];
        case llvm::Intrinsic::ptr_annotation: [[fallthrough]];
        case llvm::Intrinsic::var_annotation: [[fallthrough]];
        case llvm::Intrinsic::lifetime_start: [[fallthrough]];
        case llvm::Intrinsic::lifetime_end: return;
        default: break;
      }
    }

    if (auto *const I = llvm::dyn_cast<llvm::Instruction>(V)) {
      if (!fnPredicate(I->getFunction())) return;
      if (debug) llvm::errs() << "[CGTA]       marking ins `" << (*show)(*I) << "` (from: " << I->getFunction()->getName() << ")\n";
    } else if (auto *const A = llvm::dyn_cast<llvm::Argument>(V)) {
      if (!fnPredicate(A->getParent())) return;
      if (debug) llvm::errs() << "[CGTA]       marking arg `" << (*show)(*A) << "` (from: " << A->getParent()->getName() << ")\n";
    } else if (auto *const F = llvm::dyn_cast<llvm::Function>(V)) {
      if (!fnPredicate(F)) return;
      if (debug) llvm::errs() << "[CGTA]       marking fn  `" << (*show)(*F) << "`\n";
    } else {
      if (debug) llvm::errs() << "[CGTA]       marking val`" << (*show)(*V) << "`\n";
    }

    if (tainted.insert(V).second) workList.push(V);
  }

  void propagateForward() {
    using Deferred = std::unordered_multimap<llvm::Function *, llvm::CallBase *>;

    const auto forwards = [&](Deferred &deferred) -> bool {
      while (!workList.empty()) {
        llvm::Value *V = workList.top();
        workList.pop();
        if (debug) llvm::errs() << "[CGTA]   propagating value `" << (*show)(*V) << "`\n";
        // 0. forwarding propagation
        if (debug) llvm::errs() << "[CGTA]     globals:\n";
        for (auto [it, end] = globals.equal_range(V); it != end; ++it) {
          taint(it->second);
        }
        // 1. spanning propagation
        if (debug) llvm::errs() << "[CGTA]     spanning:\n";
        llvm_shared::visitDyn0(
            V, //
            [&](llvm::ConstantAggregate *C) {
              for (auto &op : C->operands()) // possibly a vtable
                if (op->getType()->isPointerTy()) taint(op);
            },
            [&](llvm::GetElementPtrInst *I) { taint(I->getPointerOperand()); }, //
            [&](llvm::LoadInst *I) { taint(I->getPointerOperand()); },          //
            [&](llvm::StoreInst *I) {
              taint(I->getPointerOperand());
              if (I->getValueOperand()->getType()->isPointerTy()) taint(I->getValueOperand());
            },
            [&](llvm::ExtractValueInst *I) { taint(I->getAggregateOperand()); }, //
            [&](llvm::InsertValueInst *I) { taint(I->getAggregateOperand()); },  //
            [&](llvm::IntToPtrInst *I) { taint(I->getOperand(0)); },             //
            [&](llvm::PtrToIntInst *I) { taint(I->getOperand(0)); },             //
            [&](llvm::PHINode *I) {
              for (const auto &U : I->incoming_values())
                taint(U.get());
            },
            [&](llvm::SelectInst *I) {
              taint(I->getTrueValue());
              taint(I->getFalseValue());
            });
        // 2. forwarding propagation
        for (llvm::User *U : V->users()) {
          if (debug) llvm::errs() << "[CGTA]     uses: `" << (*show)(*U) << "`\n";
          //  XXX do not taint the unwrapped instruction directly as it may be a constant
          llvm_shared::visitDyn0( //
              U,                  //

              [&](llvm::ConstantExpr *C) {
                // XXX do not use C->getAsInstruction() as it will insert it into the module!
                switch (C->getOpcode()) {
                  case llvm::Instruction::GetElementPtr: [[fallthrough]];
                  case llvm::Instruction::IntToPtr: [[fallthrough]];
                  case llvm::Instruction::PtrToInt: [[fallthrough]];
                  case llvm::Instruction::BitCast: [[fallthrough]];
                  case llvm::Instruction::PHI: [[fallthrough]];
                  case llvm::Instruction::Select: [[fallthrough]];
                  case llvm::Instruction::InsertValue: [[fallthrough]];
                  case llvm::Instruction::ExtractValue: [[fallthrough]];
                  case llvm::Instruction::Ret: [[fallthrough]];
                  case llvm::Instruction::Load: [[fallthrough]];
                  case llvm::Instruction::Store: taint(C);
                  default: break;
                }
              },                                            //
              [&](llvm::GetElementPtrInst *) { taint(U); }, //
              [&](llvm::IntToPtrInst *) { taint(U); },      //
              [&](llvm::PtrToIntInst *) { taint(U); },      //
              [&](llvm::BitCastInst *) { taint(U); },       //
              [&](llvm::PHINode *) { taint(U); },           //
              [&](llvm::SelectInst *) { taint(U); },        //
              [&](llvm::InsertValueInst *) { taint(U); },   //
              [&](llvm::ExtractValueInst *) { taint(U); },  //
              [&](llvm::ReturnInst *) { taint(U); },        //
              [&](llvm::LoadInst *) { taint(U); },          //
              [&](llvm::StoreInst *) { taint(U); },         //
              [&](llvm::CallBase *CB) {
                // XXX it's impossible to get a CallInst in a ConstantExpr, so this should be safe
                auto *F = CB->getCalledFunction();
                if (!fnPredicate(F)) return;
                if (!F) return; // XXX handle indirect calls later
                bool defer = false;
                for (size_t i = 0; i < CB->arg_size(); ++i) {
                  if (!isTainted(CB->getArgOperand(i))) continue;
                  if (i < F->arg_size()) {
                    taint(F->getArg(i));
                    defer = true;
                  }
                }
                if (defer && F->willReturn() && !F->getReturnType()->isVoidTy()) deferred.emplace(F, CB);
              });
        }
      }
      return !deferred.empty();
    };
    Deferred deferred;
    while (forwards(deferred)) {
      for (auto &[F, CB] : deferred) {
        if (!fnPredicate(F)) continue;
        if (isReturnTainted(F)) taint(CB);
      }
      deferred.clear();
    }
  }

public:
  static std::unordered_set<llvm::Value *> propagate(llvm::Module &M,                            //
                                                     const std::vector<llvm::Function *> &Roots, //
                                                     const std::vector<llvm::Value *> &Values,   //
                                                     const std::function<bool(llvm::Function *)> &fnPredicate, const bool debug = false) {
    CoarseGrainedTaintAnalysis t;
    t.debug = debug;
    if (debug) t.show.emplace(M);
    t.fnPredicate = fnPredicate;
    std::unordered_set<llvm::Function *> visited;
    std::stack<llvm::Function *> workList;
    for (auto *const R : Roots)
      workList.emplace(R);
    for (auto *const V : Values)
      t.taint(V);

    if (debug) llvm::errs() << "[CGTA] resolving globals for " << M.getName() << "\n";
    for (auto &G : M.globals()) {
      // if (debug) llvm::errs() << "[CGTA]   global: " << G << "\n";
      if (!G.hasInitializer()) continue;
      auto *init = G.getInitializer();
      if (llvm::isa<llvm::GlobalValue>(init)) continue;
      for (auto &op : init->operands()) {
        t.globals.emplace(op, &G);
        if (auto *AGG = llvm::dyn_cast<llvm::ConstantAggregate>(op)) {
          for (const auto &aggOps : AGG->operands())
            t.globals.emplace(aggOps, AGG);
        }
      }
    }
    if (debug) llvm::errs() << "[CGTA] found " << t.globals.size() << " globals\n";
    t.propagateForward();
    while (!workList.empty()) {
      auto *F = workList.top();
      workList.pop();
      if (!visited.insert(F).second) continue;
      if (debug) llvm::errs() << "[CGTA] function: `" << (*t.show)(*F) << "`\n";
      if (F->hasAddressTaken()) {
        t.taint(F);
        for (auto &a : F->args()) {
          t.taint(&a);
        }
      }
      t.propagateForward();
      for (auto &arg : F->args()) {
        if (!t.isTainted(&arg)) continue;
        if (debug) llvm::errs() << "[CGTA]   tainted arg: `" << (*t.show)(arg) << "`\n";
        for (const auto &U : F->uses()) {
          if (const auto ACS = llvm::AbstractCallSite(&U)) {
            t.taint(ACS.getCallArgOperand(arg.getArgNo()));

            auto *const call = ACS.getInstruction();
            if (auto *next = call->getFunction(); next && fnPredicate(next)) {
              if (t.isReturnTainted(next)) t.taint(call);
              if (debug) llvm::errs() << "[CGTA]   push next: `" << next->getName() << "`\n";
              workList.push(next);
            }
          } else if (debug) {

            if (const auto *const fnNoACS = llvm::dyn_cast<llvm::Function>(&U)) {
              llvm::errs() << "[CGTA]   unknown use (failed ACS, usage is a function): " << fnNoACS->getName() << "\n";
            } else {
              llvm::errs() << "[CGTA]   unknown use (failed ACS): \n";
              U->print(llvm::errs());
              llvm::errs() << "\n";
            }
          }
        }
      }
      t.propagateForward();
    }
    return t.tainted;
  }
};

struct Target {
  MemAccess::Kind access;
  llvm::Instruction *insertPoint;
  llvm::Value *origin;
  llvm::Value *sizeInBytes;
  llvm::Value *unitInBytes;
};

llvm::Instruction *laterInsertPoint(llvm::Instruction *a, llvm::Instruction *b, const llvm::DominatorTree &DT) {
  if (a->getParent() == b->getParent()) return !a->comesBefore(b) ? a : b;
  if (DT.dominates(a, b)) return b;
  if (DT.dominates(b, a)) return a;
  return DT.findNearestCommonDominator(a->getParent(), b->getParent())->getTerminator();
}

struct CoalescedTarget {
  MemAccess::Kind access;
  llvm::Instruction *insertPoint;
  llvm::Value *origin;
};

void callMap(llvm::IRBuilder<> &B, llvm::Module &M, llvm::Value *origin, llvm::Value *sizeInBytes, llvm::Value *unitInBytes,
             MemAccess::Kind kind, llvm::ArrayRef<llvm::OperandBundleDef> bundles) {
  auto *intPtrTy = B.getIntPtrTy(M.getDataLayout());
  auto *const mapFnTy = llvm::FunctionType::get(B.getVoidTy(), llvm::ArrayRef<llvm::Type *>{B.getPtrTy(), intPtrTy, intPtrTy}, false);
  const auto fn = M.getOrInsertFunction(
      [&] {
        switch (kind) {
          case MemAccess::Kind::ReadOnly: return "polyrt_map_read";
          case MemAccess::Kind::WriteOnly: return "polyrt_map_write";
          case MemAccess::Kind::ReadWrite: [[fallthrough]];
          default: return "polyrt_map_readwrite";
        }
      }(),
      mapFnTy);
  // XXX size/unit resolve as i64; narrow to IntPtrTy or aarch32 sig-mismatches at call site
  B.CreateCall(fn, {origin, B.CreateZExtOrTrunc(sizeInBytes, intPtrTy), B.CreateZExtOrTrunc(unitInBytes, intPtrTy)}, bundles);
}

void insertMapCalls(llvm::Module &M, //
                    llvm::FunctionAnalysisManager &FAM, std::vector<std::pair<llvm::Function *, std::vector<llvm::Value *>>> groups,
                    const bool verbose) {

  if (verbose) llvm::errs() << "[ReflectMemPass] Inserting map calls for " << groups.size() << " functions\n";
  ValuePrinter show(M);

  // XXX order tainted values by module position so instrumentation is deterministic
  llvm::DenseMap<const llvm::Instruction *, size_t> instrPos;
  {
    size_t n = 0;
    for (const auto &F : M)
      for (const auto &BB : F)
        for (const auto &I : BB)
          instrPos[&I] = n++;
  }
  const auto posOf = [&](llvm::Value *V) -> size_t {
    if (const auto *I = llvm::dyn_cast<llvm::Instruction>(V)) return instrPos.lookup(I);
    if (const auto *A = llvm::dyn_cast<llvm::Argument>(V)) return A->getArgNo(); // args sort ahead of body
    return 0;
  };
  // total order (module position, then first-seen index) for deterministic sorting
  for (auto &[F, Vs] : groups) {
    llvm::DenseMap<llvm::Value *, size_t> seen;
    for (auto *V : Vs)
      seen.try_emplace(V, seen.size());
    Vs ^= sort([&](llvm::Value *a, llvm::Value *b) {
      const size_t pa = posOf(a), pb = posOf(b);
      return pa != pb ? pa < pb : seen.lookup(a) < seen.lookup(b);
    });
  }

  llvm::MapVector<llvm::BasicBlock *, std::vector<Target>> targets;
  for (auto &[F, Vs] : groups) {
    // TODO we need to run AA to group pointers that alias, with the following possible outcomes:
    //  a. Single group: ideal outcome
    //  b. More than one group:
    //    1. A single group has direct use from the argument, that group wins
    //    2. Multiple groups have direct use from argument, emit error
    if (verbose) llvm::errs() << "[ReflectMemPass] In " << (F ? F->getName() : llvm::StringRef("(top-level)")) << "\n";
    for (auto &V : Vs) {
      auto *I = llvm::dyn_cast<llvm::Instruction>(V);
      if (!I) continue;

      const auto access = MemAccess::resolve(M.getContext(), I);
      if (!access) continue;
      auto &SE = FAM.getResult<llvm::ScalarEvolutionAnalysis>(*F);

      const auto emplaceNonSCEV = [&](const std::string &prefix) {
        if (verbose)
          llvm::errs() << "[ReflectMemPass]   " << static_cast<char>(access->kind) << " " << prefix << "@`" << show(*I) << "`"
                       << " origin=`" << show(*access->origin) << "`"
                       << " size=`" << show(*access->sizeInBytes) << "`"
                       << " unit=`" << show(*access->unitInBytes) << "`"
                       << "\n";
        targets[I->getParent()].emplace_back(Target{
            .access = access->kind,             //
            .insertPoint = I,                   //
            .origin = access->origin,           //
            .sizeInBytes = access->sizeInBytes, //
            .unitInBytes = access->unitInBytes, //
        });
      };

      if (const auto *AddRec = llvm::dyn_cast_if_present<llvm::SCEVAddRecExpr>(SE.getSCEV(access->origin))) {
        if (!SE.hasLoopInvariantBackedgeTakenCount(AddRec->getLoop())) {
          emplaceNonSCEV("SCEV");
          continue;
        }
        const auto scLB = AddRec->getStart();
        const auto scStride = AddRec->getStepRecurrence(SE);
        const auto *const scExitCount = SE.getExitCount(AddRec->getLoop(), AddRec->getLoop()->getExitingBlock());
        if (llvm::isa<llvm::SCEVCouldNotCompute>(scExitCount)) {
          emplaceNonSCEV("SCEVNoExit");
          continue;
        }
        // XXX EvalTy = scStride width; hard-coded i64 or LLVM's 65-bit APInt default trips getMulExpr
        auto *scStrideTy = scStride->getType();
        const auto *const scTripCount = SE.getTripCountFromExitCount(
            /*ExitCount*/ scExitCount,
            /*EvalTy*/ scStrideTy,
            /*L*/ AddRec->getLoop());
        if (llvm::isa<llvm::SCEVCouldNotCompute>(scTripCount)) {
          emplaceNonSCEV("SCEVNoTrip");
          continue;
        }
        const auto *const scUB = SE.getAddExpr(scLB, SE.getMulExpr(scStride, scTripCount));
        auto *const loopPredecessor = AddRec->getLoop()->getLoopPredecessor();
        if (!loopPredecessor) {
          emplaceNonSCEV("SCEVNoPredecessor");
          continue;
        }
        auto *const predecessor = loopPredecessor->getTerminator();
        if (!predecessor->getType()->isVoidTy()) {
          emplaceNonSCEV("SCEVValueTerminator");
          continue;
        }
        // LLVM 22 dropped the DataLayout parameter from SCEVExpander; the expander now pulls
        // it from `SE.getDataLayout()` directly.
        llvm::SCEVExpander Expander(SE, "scev");
        Expander.setInsertPoint(predecessor);
        auto *const lb = Expander.expandCodeFor(scLB);
        auto *const ub = Expander.expandCodeFor(scUB);
        llvm::IRBuilder<> B(predecessor);
        // ptr-diff width = IntPtrTy; SCEVExpander folds via getMulExpr on aarch32
        auto *diffTy = B.getIntPtrTy(M.getDataLayout());
        auto *const ptrDiff = B.CreateSub(B.CreatePtrToInt(ub, diffTy), B.CreatePtrToInt(lb, diffTy));
        show.invalidate();
        if (verbose)
          llvm::errs() << "[ReflectMemPass]   " << static_cast<char>(access->kind) << " InvariantSCEV@`" << show(*predecessor) << "`"
                       << " origin=`" << show(*lb) << "`"
                       << " size=`" << show(*ptrDiff) << "`"
                       << " unit=`" << show(*access->unitInBytes) << "`"
                       << "\n";
        targets[I->getParent()].emplace_back(Target{
            .access = access->kind,     //
            .insertPoint = predecessor, //
            .origin = lb,               //
            .sizeInBytes = ptrDiff,     //
            .unitInBytes = access->unitInBytes,
        });
      } else emplaceNonSCEV("Direct");
    }
  }

  llvm::DenseMap<llvm::Function *, llvm::DenseMap<llvm::BasicBlock *, llvm::ColorVector>> funcletColours;
  const auto funcletBundle = [&](llvm::Instruction *I) -> llvm::SmallVector<llvm::OperandBundleDef, 1> {
    auto *F = I->getFunction();
    if (!F->hasPersonalityFn() || !llvm::isScopedEHPersonality(llvm::classifyEHPersonality(F->getPersonalityFn()))) return {};
    auto [it, fresh] = funcletColours.try_emplace(F);
    if (fresh) it->second = llvm::colorEHFunclets(*F);
    if (const auto colour = it->second.lookup(I->getParent()); colour.size() == 1)
      if (const auto pad = colour.front()->getFirstNonPHIIt(); pad->isEHPad()) return {llvm::OperandBundleDef("funclet", &*pad)};
    return {};
  };

  for (auto &[BB, ts] : targets) {
    auto &DT = FAM.getResult<llvm::DominatorTreeAnalysis>(*BB->getParent());
    std::vector<Target> independent;
    IntervalMap<CoalescedTarget> coalesced;
    for (const auto &t : ts) {
      int64_t offset = -1;
      auto *const base = GetPointerBaseWithConstantOffset(t.origin, offset, M.getDataLayout());
      if (const auto *const constSize = getConstantInt(t.sizeInBytes, M.getDataLayout()); offset != -1 && constSize) {
        coalesced.insert({.offset = offset, .size = constSize->getSExtValue()},
                         CoalescedTarget{.access = t.access, .insertPoint = t.insertPoint, .origin = base},
                         [&DT](const CoalescedTarget &l, const CoalescedTarget &r) {
                           return CoalescedTarget{.access = MemAccess::combine(l.access, r.access),
                                                  .insertPoint = laterInsertPoint(l.insertPoint, r.insertPoint, DT),
                                                  .origin = l.origin};
                         });
      } else independent.emplace_back(t);
    }

    llvm::IRBuilder<> B(M.getContext());
    for (const auto &[range, ct] : coalesced.map) {
      if (verbose)
        llvm::errs() << "[ReflectMemPass] Insert coalesced: [" << range.offset << ", " << range.end() << ") ["
                     << static_cast<char>(ct.access) << "] `" << show(*ct.origin) << "`\n";
      B.SetInsertPoint(ct.insertPoint);
      callMap(B, M, //
              B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), ct.origin, range.offset), B.getInt64(range.size), B.getInt64(1), ct.access,
              funcletBundle(ct.insertPoint));
      show.invalidate();
    }
    for (const auto &t : independent) {

      if (verbose)
        llvm::errs() << "[ReflectMemPass] Insert independent: [" << static_cast<char>(t.access) << "] `" << show(*t.origin) << "`\n";
      B.SetInsertPoint(t.insertPoint);
      callMap(B, M, t.origin, t.sizeInBytes, t.unitInBytes, t.access, funcletBundle(t.insertPoint));
      show.invalidate();
    }
  }
}

bool runSplice(llvm::Module &M, llvm::FunctionAnalysisManager &FAM, const bool verbose) {
  ValuePrinter show(M);
  std::vector<llvm::Function *> roots;
  std::vector<llvm::Value *> values;
  llvm_shared::findValuesWithStringAnnotations(M, [&](llvm::Function &F, llvm::Value *V, llvm::StringRef Annotation) {
    if (!Annotation.starts_with(POLYREFLECT_TRACK_ANNOTATION)) return;
    auto *const U = llvm::getUnderlyingObject(V, 0);
    if (auto *GV = llvm::dyn_cast<llvm::GlobalVariable>(U)) {
      if (verbose) llvm::errs() << "[ReflectMemPass] Found annotated (GV) in " << F.getName() << ": `" << show(*GV) << "`\n";
      roots.emplace_back(&F);
      values.emplace_back(GV);
    } else if (auto *I = llvm::dyn_cast<llvm::Instruction>(U)) {
      if (verbose) llvm::errs() << "[ReflectMemPass] Found annotated (Ins) in " << F.getName() << ": `" << show(*I) << "`\n";
      roots.emplace_back(&F);
      values.emplace_back(I);
    } else {
      if (verbose) llvm::errs() << "[ReflectMemPass] Skipping unknown annotated in " << F.getName() << ": `" << show(*V) << "`\n";
    }
  });
  std::unordered_set<const llvm::Function *> ignored;
  // XXX populate unconditionally: empty `ignored` lets CGTA tag polyreflect-rt's own functions,
  // and LTO-inlined polyrt_map_* then recurses through SMA and overflows the stack at dispatch.
  llvm_shared::findFunctionsWithStringAnnotations(M, [&](llvm::Function *F, llvm::StringRef Annotation) {
    if (F &&                                                //
        (Annotation == POLYREFLECT_RT_PROTECT_ANNOTATION || //
         Annotation == POLYREFLECT_RT_ODR_ANNOTATION))
      ignored.emplace(F);
  });
  if (verbose) llvm::errs() << "[ReflectMemPass] Found " << ignored.size() << " ignored functions values in module " << M.getName() << "\n";

  if (verbose) {
    llvm::errs() << "[ReflectMemPass] Found " << values.size() << " annotated values in module " << M.getName() << "\n";
    llvm::errs() << "[ReflectMemPass] Running CGTA\n";
  }

  const auto tainted =
      CoarseGrainedTaintAnalysis::propagate(M, roots, values, [&](const llvm::Function *F) { return !(ignored ^ contains(F)); }, verbose);

  if (verbose) llvm::errs() << "[ReflectMemPass] CGTA yielded " << tainted.size() << " tainted values\n";

  const std::vector<std::pair<llvm::Function *, std::vector<llvm::Value *>>> groups =
      tainted ^ group_by([](const auto &V) -> llvm::Function * {
        if (auto I = llvm::dyn_cast<llvm::Instruction>(V)) return I->getFunction();
        if (auto A = llvm::dyn_cast<llvm::Argument>(V)) return A->getParent();
        return {};
      })                                                                                          //
      ^ to_vector()                                                                               //
      ^ sort_by([](const auto &F, const auto &) { return F ? F->getName() : llvm::StringRef{}; }) //
      ^ map([](const auto &F, const auto &Ins) { return std::pair{F, Ins ^ to_vector()}; });

  if (verbose) {
    size_t cgtaLoads = 0, cgtaStores = 0;
    llvm::errs() << "[ReflectMemPass] CGTA summary:\n";
    for (const auto &[F, Vs] : groups) {
      llvm::errs() << "[ReflectMemPass]   - " << (F ? F->getName() : llvm::StringRef("(top-level)")) << "\n";
      for (const auto &V : Vs) {
        llvm::errs() << "[ReflectMemPass]     `" << show(*V) << "`\n";
        if (llvm::isa<llvm::LoadInst>(V)) cgtaLoads++;
        else if (llvm::isa<llvm::StoreInst>(V)) cgtaStores++;
      }
    }
    size_t moduleLoads = 0, moduleStores = 0;
    for (const auto &F : M) {
      for (const auto &BB : F)
        for (const auto &I : BB) {
          if (llvm::isa<llvm::LoadInst>(I)) moduleLoads++;
          if (llvm::isa<llvm::StoreInst>(I)) moduleStores++;
        }
    }
    llvm::errs() << "[ReflectMemPass] Module Loads = " << moduleLoads << ", Stores = " << moduleStores << "\n";
    llvm::errs() << "[ReflectMemPass] CGTA   Loads = " << cgtaLoads << ", Stores = " << cgtaStores << "\n";
    llvm::errs() << "[ReflectMemPass] Module/CGTA Loads  = " << llvm::format("%.2f", (static_cast<float>(cgtaLoads) / moduleLoads) * 100)
                 << "%\n";
    llvm::errs() << "[ReflectMemPass] Module/CGTA Stores = " << llvm::format("%.2f", (static_cast<float>(cgtaStores) / moduleStores) * 100)
                 << "%\n";
  }

  insertMapCalls(M, FAM, groups, verbose);

  if (verbose) llvm::errs() << "[ReflectMemPass] Completed for module " << M.getName() << "\n";
  return !groups.empty();
}

} // namespace

polyreflect::ReflectMemPass::ReflectMemPass(const bool verbose) : verbose(verbose) {}
llvm::PreservedAnalyses polyreflect::ReflectMemPass::run(llvm::Module &M, llvm::ModuleAnalysisManager &MAM) const {
  auto &FAM = MAM.getResult<llvm::FunctionAnalysisManagerModuleProxy>(M).getManager();
  if (runSplice(M, FAM, verbose)) return llvm::PreservedAnalyses::none();
  return llvm::PreservedAnalyses::all();
}
