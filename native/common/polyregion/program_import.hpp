#pragma once

#include <optional>
#include <string>
#include <vector>

#include "aspartame/all.hpp"

#include "ast.h"

namespace polyregion::program {

enum class ImportArgumentMode { OmittedCallable, DirectPointer, AddressOfValue };

[[nodiscard]] inline ImportArgumentMode importArgumentMode(const polyast::Type::Any &type) {
  if (type.is<polyast::Type::FnRef>()) return ImportArgumentMode::OmittedCallable;
  if (type.is<polyast::Type::Ptr>()) return ImportArgumentMode::DirectPointer;
  return ImportArgumentMode::AddressOfValue;
}

[[nodiscard]] inline polyast::Function importRoot(const std::string &entryName, const polyast::Sym &declaration,
                                                  const std::vector<polyast::Type::Any> &argumentTypes,
                                                  const polyast::Type::Any &returnType) {
  auto arguments =
      argumentTypes | aspartame::zip_with_index<size_t>() | aspartame::map([](const auto &argumentType, const auto index) {
        return polyast::Arg(polyast::Named("arg" + std::to_string(index), argumentType), std::optional<polyast::SourcePosition>{});
      })
      | aspartame::to_vector();
  const auto declarationType =
      polyast::FunctionDecl(polyast::Sym({entryName}), {}, {}, std::move(arguments), {}, {}, returnType, polyast::FunctionAffinity::Host());
  return polyast::Function(declarationType, {}, polyast::FunctionVisibility::Exported(), polyast::FunctionFpMode::Relaxed(),
                           polyast::CallConvention::RegularCall(), declaration);
}

} // namespace polyregion::program
