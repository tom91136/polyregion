#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace polyregion::spirv {

class SpirvView {
public:
  static constexpr size_t HeaderWords = 5;

  struct Instruction {
    size_t index;
    const uint32_t *words;

    [[nodiscard]] uint16_t opcode() const { return static_cast<uint16_t>(words[0] & 0xFFFF); }
    [[nodiscard]] uint16_t wordCount() const { return static_cast<uint16_t>(words[0] >> 16); }
    uint32_t operator[](const size_t i) const { return words[i]; }
    [[nodiscard]] const uint32_t *begin() const { return words; }
    [[nodiscard]] const uint32_t *end() const { return words + wordCount(); }
  };

  class Iterator {
    const uint32_t *words;
    size_t index;

  public:
    Iterator(const uint32_t *words, const size_t index) : words(words), index(index) {}
    Instruction operator*() const { return Instruction{.index = index, .words = words + index}; }
    Iterator &operator++() {
      index += words[index] >> 16;
      return *this;
    }
    bool operator!=(const Iterator &other) const { return index != other.index; }
  };

  explicit SpirvView(const std::string_view bytes)
      : data(reinterpret_cast<const uint32_t *>(bytes.data())), size(bytes.size() / sizeof(uint32_t)) {
    if (bytes.size() % sizeof(uint32_t) != 0 || size < HeaderWords) return;
    valid_ = true;
    for (size_t i = HeaderWords; i < size;) {
      const auto count = static_cast<uint16_t>(data[i] >> 16);
      if (count == 0 || i + count > size) {
        valid_ = false;
        break;
      }
      i += count;
    }
  }

  [[nodiscard]] bool valid() const { return valid_; }
  [[nodiscard]] const uint32_t *header() const { return data; }
  [[nodiscard]] size_t wordCount() const { return size; }

  Iterator begin() const { return Iterator(data, HeaderWords); }
  Iterator end() const { return Iterator(data, size); }

private:
  const uint32_t *data;
  size_t size;
  bool valid_ = false;
};

} // namespace polyregion::spirv
