#pragma once

#include <string>
#include <tuple>
#include <type_traits>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Value.h"

#include "aspartame/all.hpp"
#include "fmt/core.h"

#include "utils.h"

namespace polyregion::polyfc {

using namespace aspartame;

using namespace mlir;

Location uLoc(OpBuilder &B);
Type i64Ty(OpBuilder &B);
Type i32Ty(OpBuilder &B);
Type i8Ty(OpBuilder &B);
LLVM::LLVMPointerType ptrTy(MLIRContext *C);
LLVM::LLVMPointerType ptrTy(const OpBuilder &B);
Value nullConst(OpBuilder &B);
Value intConst(OpBuilder &B, Type ty, int64_t value);
Value boolConst(OpBuilder &B, bool value);
Value idxConst(OpBuilder &B, int64_t value);
Value zeroConst(OpBuilder &B, Type ty);
Value strConst(OpBuilder &B, ModuleOp &m, const std::string &value, bool nullTerminate = true);
void emitMirrorBcGlobal(ModuleOp &m, const std::string &bitcode);
LLVM::LLVMFuncOp defineFunc(ModuleOp &m, const std::string &name, Type rtnTy, const std::vector<Type> &argTys,
                            LLVM::Linkage linkage = LLVM::Linkage::External,
                            const std::function<void(OpBuilder &, LLVM::LLVMFuncOp &)> &f = {});

void defineGlobalCtor(ModuleOp &m, const std::string &name, const std::function<void(OpBuilder &, LLVM::LLVMFuncOp &)> &f);

struct DynamicAggregateMirror {

  MLIRContext *C;
  LLVM::LLVMStructType ty;

  explicit DynamicAggregateMirror(MLIRContext *C, const std::string &name, const std::vector<Type> &types);

  Value local(OpBuilder &B, const std::vector<std::vector<Value>> &fieldGroups) const;
};

template <size_t N, typename Derived> struct AggregateMirror {

  using Init = std::array<Value, N>;
  using Group = std::vector<Init>;

  template <typename T, size_t Idx> struct Field {
    static size_t index() { return Idx; }
    T type;
    explicit Field(ModuleOp &M)
        : type([&] {
            if constexpr (std::is_same_v<T, LLVM::LLVMPointerType>) {
              return LLVM::LLVMPointerType::get(M.getContext());
            } else {
              static_assert(sizeof(T) == 0, "Unsupported field type");
            }
          }()) {}

    Field(ModuleOp &M, const size_t width)
        : type([&] {
            if constexpr (std::is_same_v<T, IntegerType>) {
              return IntegerType::get(M.getContext(), width);
            } else {
              static_assert(sizeof(T) == 0, "Unsupported field type");
            }
          }()) {}
    [[nodiscard]] Type widen() const { return type; }
  };

  struct Global {
    static Value gepUnsafe(OpBuilder &B0, LLVM::GlobalOp &global, const size_t index, const std::optional<size_t> field = {}) {
      const auto baseIdx = intConst(B0, i64Ty(B0), 0);
      const auto indexIdx = intConst(B0, i64Ty(B0), index);
      return LLVM::GEPOp::create(B0, uLoc(B0), LLVM::LLVMPointerType::get(B0.getContext()), global.getType(),
                                 LLVM::AddressOfOp::create(B0, uLoc(B0), global),
                                 field ? ValueRange{baseIdx, indexIdx, intConst(B0, i64Ty(B0), *field)} : ValueRange{baseIdx, indexIdx});
    }
    LLVM::GlobalOp global;
    Value gep(OpBuilder &B0, const size_t index = 0) { return gepUnsafe(B0, global, index); }
    template <typename T, size_t I> //
    Value gep(OpBuilder &B0, const size_t index, const Field<T, I> &field) {
      return gepUnsafe(B0, global, index, field.index());
    }
  };

  ModuleOp &M;

  explicit AggregateMirror(ModuleOp &M) : M(M) {}

  virtual const char *typeName() const = 0;
  std::array<Type, N> types() const {
    std::array<Type, N> out{};
    std::apply([&](const auto &...field) { ((out[std::decay_t<decltype(field)>::index()] = field.widen()), ...); },
               static_cast<const Derived &>(*this).fields());
    return out;
  }
  virtual ~AggregateMirror() = default;

  template <typename T> void validateMirrorSize() const {
    if (sizeof(T) != mlir::DataLayout(M).getTypeSize(structTy())) {
      raise("Mirror type size mismatch");
    }
  }

  void validateMirrorOffsets(const std::array<size_t, N> &expected) const {
    const mlir::DataLayout layout(M);
    const auto fieldTypes = types();
    size_t offset = 0;
    for (size_t i = 0; i < N; ++i) {
      const size_t align = layout.getTypeABIAlignment(fieldTypes[i]);
      offset = (offset + align - 1) / align * align;
      if (offset != expected[i])
        raise("Mirror field " + std::to_string(i) + " of " + typeName() + " at offset " + std::to_string(offset) + ", expected "
              + std::to_string(expected[i]));
      offset += layout.getTypeSize(fieldTypes[i]);
    }
  }

  mutable std::optional<LLVM::LLVMStructType> cachedStructTy;

  LLVM::LLVMStructType structTy() const {
    if (!cachedStructTy) cachedStructTy = LLVM::LLVMStructType::getNewIdentified(M.getContext(), typeName(), types());
    return *cachedStructTy;
  }

  Value local(OpBuilder &B, const std::vector<std::array<Value, N>> &fieldGroups) const {
    const auto ty = structTy();
    auto alloca = LLVM::AllocaOp::create(B, uLoc(B), ptrTy(B), intConst(B, i64Ty(B), fieldGroups.size()), B.getI64IntegerAttr(1), ty);
    fieldGroups | zip_with_index() | for_each([&](const auto &fields, const auto &group) {
      fields | zip_with_index() | for_each([&](const auto &field, const auto &idx) {
        LLVM::StoreOp::create(B, uLoc(B), field,
                              LLVM::GEPOp::create(B, uLoc(B), ptrTy(B), ty, alloca,
                                                  llvm::ArrayRef{intConst(B, i64Ty(B), group), intConst(B, i64Ty(B), idx)}));
      });
    });
    return alloca;
  }

  Global global(ModuleOp &m, const std::function<std::vector<std::array<Value, N>>(OpBuilder &)> &f) const {
    static size_t id = 0;
    const auto ty = structTy();
    OpBuilder B(m);
    B.setInsertionPointToStart(m.getBody());
    // use placeholder size before we know the actual size
    auto global = LLVM::GlobalOp::create(B, uLoc(B), LLVM::LLVMArrayType::get(ty, 1), false, LLVM::Linkage::Private,
                                         fmt::format("{}_arr_{}", typeName(), ++id), Attribute{});
    {
      const OpBuilder::InsertionGuard initGuard(B);
      B.createBlock(&global.getRegion(), global.getRegion().end(), {}, {});
      B.setInsertionPointToEnd(&global.getRegion().back());
      const auto groups = f(B);
      const auto arrayTy = LLVM::LLVMArrayType::get(ty, groups.size());
      LLVM::ReturnOp::create(
          B, uLoc(B),
          groups                          //
              | zip_with_index<int64_t>() //
              | fold_left<Value>(LLVM::UndefOp::create(B, uLoc(B), arrayTy), [&](const auto &acc, const auto &group) {
                  const Value structInit =
                      group.first                 //
                      | zip_with_index<int64_t>() //
                      | fold_left<Value>(LLVM::UndefOp::create(B, uLoc(B), ty), [&](const auto &acc, const auto &value) {
                          return LLVM::InsertValueOp::create(B, uLoc(B), ty, acc, value.first, llvm::ArrayRef<int64_t>{value.second});
                        });
                  return LLVM::InsertValueOp::create(B, uLoc(B), arrayTy, acc, structInit, llvm::ArrayRef<int64_t>{group.second});
                }));
      global.setGlobalType(arrayTy);
    }
    return Global{std::move(global)};
  }
};
} // namespace polyregion::polyfc
