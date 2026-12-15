#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "llvm/Analysis/ValueTracking.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Passes/PassBuilder.h"

#include <catch2/catch_test_macros.hpp>

#include "reflect-stack.h"

static constexpr auto IR = R"(
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)

define i32 @fill(i32 %seed) {
entry:
  %a = alloca [32 x i32], align 4
  %b = alloca [32 x i32], align 4
  call void @llvm.lifetime.start.p0(i64 128, ptr %a)
  store i32 %seed, ptr %a, align 4
  %s = load i32, ptr %a, align 4
  call void @llvm.lifetime.end.p0(i64 128, ptr %a)
  %bp = getelementptr i8, ptr %b, i64 0
  call void @llvm.lifetime.start.p0(i64 128, ptr %b)
  store i32 %s, ptr %b, align 4
  %t = load i32, ptr %b, align 4
  call void @llvm.lifetime.end.p0(i64 128, ptr %bp)
  ret i32 %t
}
)";

TEST_CASE("lifetime markers of tracked allocas are dropped") {
  llvm::LLVMContext C;
  llvm::SMDiagnostic Err;
  auto M = llvm::parseAssemblyString(IR, Err, C);
  REQUIRE(M);

  llvm::ModuleAnalysisManager MAM;
  polyregion::polyreflect::ReflectStackPass Pass(false);
  Pass.run(*M, MAM);

  const auto *Fn = M->getFunction("fill");
  REQUIRE(Fn);

  std::size_t records = 0, markers = 0;
  for (const auto &I : llvm::instructions(*Fn)) {
    if (const auto *CB = llvm::dyn_cast<llvm::CallBase>(&I))
      if (const auto *Callee = CB->getCalledFunction(); Callee && Callee->getName() == "_rt_record") ++records;
    if (const auto *II = llvm::dyn_cast<llvm::IntrinsicInst>(&I))
      if (II->isLifetimeStartOrEnd() && llvm::isa<llvm::AllocaInst>(llvm::getUnderlyingObject(II->getArgOperand(0)))) ++markers;
  }
  CHECK(records == 2);
  CHECK(markers == 0);
}

static constexpr auto GlobalsIR = R"(
@zeroed = global [16 x i32] zeroinitializer
@seeded = internal global [4 x i64] [i64 1, i64 2, i64 3, i64 4]
@pair = global { double, double } zeroinitializer
@limit = constant i32 4
@local = thread_local global i32 0
@empty = global [0 x i32] zeroinitializer
@declared = external global [8 x i32]
)";

namespace {
std::vector<std::pair<std::string, std::uint64_t>> recordedBy(llvm::Module &M, const unsigned structor, const llvm::StringRef callee) {
  const auto *Table = M.getGlobalVariable(structor == 0 ? "llvm.global_ctors" : "llvm.global_dtors");
  REQUIRE(Table);
  const auto *Entries = llvm::cast<llvm::ConstantArray>(Table->getInitializer());
  REQUIRE(Entries->getNumOperands() == 1);
  const auto *Entry = llvm::cast<llvm::ConstantStruct>(Entries->getOperand(0));
  CHECK(llvm::cast<llvm::ConstantInt>(Entry->getOperand(0))->getZExtValue() == 101);
  const auto *Fn = llvm::cast<llvm::Function>(Entry->getOperand(1));
  std::vector<std::pair<std::string, std::uint64_t>> out;
  for (const auto &I : llvm::instructions(*Fn))
    if (const auto *CB = llvm::dyn_cast<llvm::CallBase>(&I);
        CB && CB->getCalledFunction() && CB->getCalledFunction()->getName() == callee) {
      const auto *Size = CB->arg_size() == 3 ? llvm::cast<llvm::ConstantInt>(CB->getArgOperand(1)) : nullptr;
      out.emplace_back(CB->getArgOperand(0)->getName().str(), Size ? Size->getZExtValue() : 0);
    }
  return out;
}
} // namespace

TEST_CASE("defined writable globals are recorded with their size by a constructor and released by a destructor") {
  llvm::LLVMContext C;
  llvm::SMDiagnostic Err;
  auto M = llvm::parseAssemblyString(GlobalsIR, Err, C);
  REQUIRE(M);

  llvm::ModuleAnalysisManager MAM;
  polyregion::polyreflect::ReflectStackPass Pass(false);
  Pass.run(*M, MAM);

  using Recorded = std::vector<std::pair<std::string, std::uint64_t>>;
  CHECK(recordedBy(*M, 0, "_rt_record") == Recorded{{"zeroed", 64}, {"seeded", 32}, {"pair", 16}});
  CHECK(recordedBy(*M, 1, "_rt_release") == Recorded{{"zeroed", 0}, {"seeded", 0}, {"pair", 0}});
}
