#pragma once

#include "llvm.h"

namespace polyregion::backend::details {

class SPIRVOpenCLTargetCodeGen : public TargetCodeGen {
public:
  void configureFn(CodeGen &, llvm::Function &, const Function &source) override;
  ValPtr mkSpecVal(CodeGen &, const Expr::SpecOp &) override;
  ValPtr mkMathVal(CodeGen &, const Expr::MathOp &) override;
};

class SPIRVVulkanTargetCodeGen final : public SPIRVOpenCLTargetCodeGen {
public:
  void configureFn(CodeGen &, llvm::Function &, const Function &source) override;
  ValPtr mkSpecVal(CodeGen &, const Expr::SpecOp &) override;
  ValPtr mkMathVal(CodeGen &, const Expr::MathOp &) override;
  ValPtr isNaN(CodeGen &, llvm::Value *from) override;
};

} // namespace polyregion::backend::details