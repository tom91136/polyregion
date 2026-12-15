#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "aspartame/all.hpp"
#include "spirv/unified1/spirv.hpp"

#include "polyregion/conventions.h"
#include "polyregion/spirv.hpp"

namespace polyregion::invoke::spirv {

inline std::vector<uint32_t> words(const std::string_view text) {
  std::vector<uint32_t> out((text.size() + sizeof(uint32_t) - 1) / sizeof(uint32_t), 0);
  std::memcpy(out.data(), text.data(), text.size());
  return out;
}

inline std::optional<size_t> arenaViewStart(const std::string_view bytes) {
  using namespace aspartame;
  constexpr std::string_view marker = polyregion::conventions::ArenaViewStartMarker;
  constexpr std::string_view prefix = polyregion::conventions::ArenaViewPrefix;
  const polyregion::spirv::SpirvView view(bytes);
  if (!view.valid()) return std::nullopt;
  std::unordered_map<uint32_t, uint32_t> viewIndex, binding;
  for (const auto &inst : view) {
    const auto count = inst.wordCount(), op = inst.opcode();
    if (op == spv::OpModuleProcessed && count >= 2) {
      const auto *text = reinterpret_cast<const char *>(inst.begin() + 1);
      const std::string_view processed(text, strnlen(text, (count - 1) * sizeof(uint32_t)));
      if (processed ^ starts_with(marker)) return size_t(std::stoul(std::string(processed.substr(marker.size()))));
    } else if (op == spv::OpName && count >= 3) {
      const auto *name = reinterpret_cast<const char *>(inst.begin() + 2);
      const std::string_view text(name, strnlen(name, (count - 2) * sizeof(uint32_t)));
      const auto digits = text.substr(std::min(prefix.size(), text.size()));
      if ((text ^ starts_with(prefix)) && !digits.empty() && (digits ^ forall([](const char c) { return c >= '0' && c <= '9'; })))
        viewIndex[inst[1]] = uint32_t(std::stoul(std::string(digits)));
    } else if (op == spv::OpDecorate && count >= 4 && inst[2] == spv::DecorationBinding) binding[inst[1]] = inst[3];
  }
  return viewIndex //
         | collect([&](const uint32_t id, const uint32_t index) {
             return binding ^ get_maybe(id) ^ filter([&](const uint32_t at) { return at >= index; })
                    ^ map([&](const uint32_t at) { return size_t(at - index); });
           }) //
         | head_maybe();
}

} // namespace polyregion::invoke::spirv
