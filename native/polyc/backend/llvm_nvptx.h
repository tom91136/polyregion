#pragma once

#include "llvm.h"

namespace polyregion::backend::details {

inline constexpr llvm::StringRef PolycDynSharedGlobal = "polyc_dyn_shared";

class NVPTXTargetCodeGen final : public TargetCodeGen {
  void configureFn(CodeGen &, llvm::Function &, const Function &source) override;
  ValPtr mkSpecVal(CodeGen &, const Expr::SpecOp &) override;
  ValPtr mkMathVal(CodeGen &, const Expr::MathOp &) override;
  llvm::Value *loopLanes(CodeGen &) override;
  void reconvergeLoopExit(CodeGen &, llvm::Value *lanes) override;
  void postProcessModule(CodeGen &) override;
};

} // namespace polyregion::backend::details