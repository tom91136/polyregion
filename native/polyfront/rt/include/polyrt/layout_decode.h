#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "polyregion/types.h"

namespace polyregion::polyrt::layout_decode {

inline std::vector<std::string> split(const std::string &text, const char sep, const size_t limit = 0) {
  std::vector<std::string> out;
  size_t from = 0;
  for (;;) {
    if (limit && out.size() + 1 == limit) {
      out.push_back(text.substr(from));
      break;
    }
    const auto at = text.find(sep, from);
    out.push_back(text.substr(from, at == std::string::npos ? at : at - from));
    if (at == std::string::npos) break;
    from = at + 1;
  }
  return out;
}

inline std::string unescape(const std::string &text) {
  std::string out;
  for (size_t i = 0; i < text.size(); ++i)
    if (text[i] == '%' && i + 4 < text.size()) {
      out.push_back(static_cast<char>(std::stoul(text.substr(i + 1, 4), nullptr, 16)));
      i += 4;
    } else out.push_back(text[i]);
  return out;
}

struct DecodedLayout {
  std::string name;
  std::vector<std::string> names, descriptors, elements;
  std::vector<char> kinds;
  std::vector<runtime::AggregateMember> members;
  runtime::TypeLayout layout{};
};

inline size_t componentBytes(const std::string &descriptor) {
  if (descriptor.size() < 2 || descriptor[0] != '[') return 8;
  switch (descriptor[1]) {
    case 'Z':
    case 'B': return 1;
    case 'C':
    case 'S': return 2;
    case 'I':
    case 'F': return 4;
    default: return 8;
  }
}

inline std::vector<std::unique_ptr<DecodedLayout>> decode(const std::string &text) {
  const auto parts = split(text, '~');
  const bool depthPerField = !parts.empty() && parts[0] == "TL4";
  if (parts.empty() || (!depthPerField && parts[0] != "TL2")) throw std::runtime_error("unsupported layout text for marshalled launch");
  std::vector<std::unique_ptr<DecodedLayout>> decoded;
  for (const auto &[code, bytes] : {std::pair{'Z', 1}, std::pair{'B', 1}, std::pair{'C', 2}, std::pair{'S', 2}, std::pair{'I', 4},
                                    std::pair{'F', 4}, std::pair{'J', 8}, std::pair{'D', 8}}) {
    auto prim = std::make_unique<DecodedLayout>();
    prim->name = std::string("#prim_") + code;
    prim->layout.name = prim->name.c_str();
    prim->layout.sizeInBytes = static_cast<size_t>(bytes);
    prim->layout.alignmentInBytes = static_cast<size_t>(bytes);
    prim->layout.attrs = runtime::LayoutAttrs::Primitive;
    decoded.push_back(std::move(prim));
  }
  for (size_t i = 1; i < parts.size(); ++i) {
    if (parts[i].empty()) continue;
    const auto head = split(parts[i], ':', depthPerField ? 8 : 7);
    if (head.size() != (depthPerField ? 8u : 7u)) throw std::runtime_error("malformed layout record");
    const bool needsCells = head[6].find('c') != std::string::npos;
    auto layout = std::make_unique<DecodedLayout>();
    layout->name = unescape(head[0]);
    const auto &memberText = head[depthPerField ? 7 : 6];
    const auto members = memberText.empty() ? std::vector<std::string>{} : split(memberText, ',');
    std::vector<std::vector<std::string>> parsed;
    parsed.reserve(members.size());
    for (const auto &member : members) {
      const auto at = member.find('@');
      if (at == std::string::npos) throw std::runtime_error("malformed layout member");
      parsed.push_back(split(member.substr(at + 1), ':', depthPerField ? 7 : 6));
      auto &fields = parsed.back();
      if (fields.size() != (depthPerField ? 7u : 6u) || fields[2].size() != 1) throw std::runtime_error("malformed layout member");
      layout->names.push_back(unescape(member.substr(0, at)));
      layout->kinds.push_back(fields[2][0]);
      layout->descriptors.push_back(unescape(fields[3]));
      layout->elements.push_back(unescape(fields[4]));
    }
    for (size_t j = 0; j < parsed.size(); ++j) {
      const auto &fields = parsed[j];
      layout->members.push_back(runtime::AggregateMember{
          layout->names[j].c_str(), static_cast<size_t>(std::stoull(fields[0])), static_cast<size_t>(std::stoull(fields[1])),
          (depthPerField ? static_cast<uint32_t>(std::stoull(fields[6])) : (layout->kinds[j] == 'a' ? (needsCells ? 2u : 1u) : 0u)),
          layout->kinds[j] == 'a'
              ? (depthPerField && std::stoull(fields[6]) > 1 ? sizeof(uintptr_t) : componentBytes(layout->descriptors[j]))
              : 0u,
          nullptr, fields[5].find('w') == std::string::npos && fields[5].find('r') != std::string::npos, nullptr});
    }
    layout->layout.name = layout->name.c_str();
    layout->layout.sizeInBytes = static_cast<size_t>(std::stoull(head[2]));
    layout->layout.alignmentInBytes = static_cast<size_t>(std::stoull(head[3]));
    layout->layout.attrs = runtime::LayoutAttrs::None;
    layout->layout.memberCount = layout->members.size();
    layout->layout.members = layout->members.data();
    const auto tagOffset = static_cast<long long>(std::stoll(head[4]));
    layout->layout.tagOffsetInBytes = tagOffset < 0 ? 0 : static_cast<size_t>(tagOffset);
    layout->layout.tagMask = tagOffset < 0 ? 0 : ~size_t{0};
    layout->layout.tagValue = tagOffset < 0 ? 0 : static_cast<size_t>(std::stoll(head[5]));
    decoded.push_back(std::move(layout));
  }
  const auto find = [&](const std::string &name) -> runtime::TypeLayout * {
    for (auto &entry : decoded)
      if (entry->name == name) return &entry->layout;
    return nullptr;
  };
  for (auto &entry : decoded)
    for (size_t i = 0; i < entry->members.size(); ++i) {
      const auto &element = entry->elements[i];
      runtime::TypeLayout *nested = element.empty() ? nullptr : find(element);
      if (!nested && entry->kinds[i] == 'a' && entry->descriptors[i].size() >= 2)
        nested = find(std::string("#prim_") + entry->descriptors[i][1]);
      if (!nested && !element.empty()) throw std::runtime_error("unresolved element layout " + element + " in " + entry->name);
      entry->members[i].type = nested;
      if (entry->kinds[i] == 'a' && entry->descriptors[i].size() >= 2 && entry->descriptors[i][0] == '[' && nested
          && nested->memberCount > 0)
        entry->members[i].componentSize = nested->sizeInBytes;
    }
  return decoded;
}

} // namespace polyregion::polyrt::layout_decode
