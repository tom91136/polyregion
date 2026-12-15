#pragma once

#include <cstdlib>
#include <optional>
#include <string>
#include <utility>

namespace polyregion::env {

inline unsigned jobs(const char *name, const unsigned fallback = 0) {
  if (const char *value = std::getenv(name); value && *value) {
    char *end = nullptr;
    const auto parsed = std::strtoul(value, &end, 10);
    if (end != value && *end == '\0') return static_cast<unsigned>(parsed);
  }
  return fallback;
}

inline void put(const char *name, const char *value, bool replace) {
#ifdef _WIN32
  if (!replace && getenv(name)) return;
  _putenv_s(name, value);
#else
  setenv(name, value, replace ? 1 : 0);
#endif
}

inline void unset(const char *name) {
#ifdef _WIN32
  _putenv_s(name, "");
#else
  unsetenv(name);
#endif
}

inline std::optional<const char *> get(const char *name) {
  if (const char *value = std::getenv(name); value && *value) return value;
  return {};
}

class ScopedEnv {
  std::string name;
  std::optional<std::string> previous;

public:
  ScopedEnv(std::string name, const char *value) : ScopedEnv(std::move(name), std::optional<std::string>(value)) {}
  ScopedEnv(std::string name, const std::optional<std::string> &value) : name(std::move(name)) {
    if (const char *old = getenv(this->name.c_str())) previous = old;
    if (value) put(this->name.c_str(), value->c_str(), true);
    else unset(this->name.c_str());
  }
  ScopedEnv(const ScopedEnv &) = delete;
  ScopedEnv &operator=(const ScopedEnv &) = delete;
  ~ScopedEnv() {
    if (previous) put(name.c_str(), previous->c_str(), true);
    else unset(name.c_str());
  }
};

} // namespace polyregion::env
