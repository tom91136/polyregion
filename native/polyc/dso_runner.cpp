#include "dso_runner.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>

#include "aspartame/all.hpp"
#include "fmt/format.h"

#include "polyregion/dl.h"
#include "polyregion/env.h"
#include "polyregion/polypackage.h"
#include "polyregion/polypackage_symbols.h"
#include "polyregion/polypass.h"

#include "generated/polypass_symbols.h"

namespace polyregion::polypass {

using namespace aspartame;

struct DsoPassRunner::Impl {
  std::string path;
  std::string tag;
  polyregion_dl_handle dso = nullptr;
  abi::AbiVersionFn abi = nullptr;
  abi::PassCountFn count = nullptr;
  abi::PassNameFn name = nullptr;
  abi::PassDescrFn descr = nullptr;
  abi::RunPassesFn run = nullptr;
  abi::LastErrorFn err = nullptr;
  abi::FreeFn free = nullptr;
  polypackage::abi::AbiVersionFn packageAbi = nullptr;
  polypackage::abi::LinkPackageFn linkPackage = nullptr;
  polypackage::abi::LinkProgramFn linkProgram = nullptr;
  polypackage::abi::SelectImplementationsFn selectImplementations = nullptr;
  polypackage::abi::LastErrorFn packageErr = nullptr;
  polypackage::abi::FreeFn packageFree = nullptr;
  Vector<String> names;
  std::unordered_map<String, String> descrs;
  bool loaded = false;

  std::thread anchor;
  std::mutex anchorMutex;
  std::condition_variable anchorChanged;
  bool anchorReleased = false;
  std::mutex callMutex;

  // XXX the plugin's collector registers its loading thread for good, so load and first call run on a thread that outlives every caller
  String initialiseOnAnchor(const std::function<String()> &first) {
    std::promise<String> initialised;
    auto result = initialised.get_future();
    anchor = std::thread([&] {
      const auto failure = first();
      initialised.set_value(failure);
      if (!failure.empty()) return;
      std::unique_lock lock(anchorMutex);
      anchorChanged.wait(lock, [&] { return anchorReleased; });
    });
    auto failure = result.get();
    if (!failure.empty()) anchor.join();
    return failure;
  }
};

DsoPassRunner::DsoPassRunner(std::string path) : impl(std::make_unique<Impl>()) {
  impl->path = std::move(path);
  impl->tag = "PolyPass[" + impl->path + "]";
}
DsoPassRunner::~DsoPassRunner() {
  {
    const std::scoped_lock lock(impl->anchorMutex);
    impl->anchorReleased = true;
  }
  impl->anchorChanged.notify_all();
  if (impl->anchor.joinable()) impl->anchor.join();
}

String DsoPassRunner::load() {
  if (impl->loaded) return {};
  // XXX set before dlopen: Boehm's GC_INIT runs from the DSO's .init_array.
  env::put("GC_INITIAL_HEAP_SIZE", "512M", false);
  env::put("GC_FREE_SPACE_DIVISOR", "4", false);
  bool completePass = false;
  uint32_t abiVersion = 0;
  const auto open = [&]() -> String {
    impl->dso = polyregion_dl_open(impl->path.c_str());
    if (!impl->dso) {
      const char *e = polyregion_dl_error();
      return fmt::format("dlopen({}): {}", impl->path, e ? e : "<no error>");
    }
    const auto bind = [&](auto &slot, const char *symbol) {
      slot = reinterpret_cast<std::decay_t<decltype(slot)>>(polyregion_dl_find(impl->dso, symbol));
    };
    const auto anyOf = [](const auto &...slots) { return ((slots != nullptr) || ...); };
    const auto allOf = [](const auto &...slots) { return ((slots != nullptr) && ...); };
    bind(impl->abi, abi::AbiVersion);
    bind(impl->count, abi::PassCount);
    bind(impl->name, abi::PassName);
    bind(impl->descr, abi::PassDescr);
    bind(impl->run, abi::RunPasses);
    bind(impl->err, abi::LastError);
    bind(impl->free, abi::Free);
    namespace packageAbi = polypackage::abi;
    bind(impl->packageAbi, packageAbi::AbiVersion);
    bind(impl->linkPackage, packageAbi::LinkPackage);
    bind(impl->linkProgram, packageAbi::LinkProgram);
    bind(impl->selectImplementations, packageAbi::SelectImplementations);
    bind(impl->packageErr, packageAbi::LastError);
    bind(impl->packageFree, packageAbi::Free);

    const bool anyPass = anyOf(impl->abi, impl->count, impl->name, impl->descr, impl->run, impl->err, impl->free);
    completePass = allOf(impl->abi, impl->count, impl->name, impl->run, impl->err, impl->free);
    if (anyPass && !completePass) return fmt::format("dlsym polypass_*: incomplete pass capability in {}", impl->path);
    const bool anyPackage =
        anyOf(impl->packageAbi, impl->linkPackage, impl->linkProgram, impl->selectImplementations, impl->packageErr, impl->packageFree);
    const bool completePackage =
        allOf(impl->packageAbi, impl->linkPackage, impl->linkProgram, impl->selectImplementations, impl->packageErr, impl->packageFree);
    if (anyPackage && !completePackage) return fmt::format("dlsym polypackage_*: incomplete package capability in {}", impl->path);
    if (!completePass && !completePackage) return fmt::format("{} exposes neither polypass_* nor polypackage_*", impl->path);

    abiVersion = completePass ? impl->abi() : impl->packageAbi();
    return {};
  };
  if (const auto failure = impl->initialiseOnAnchor(open); !failure.empty()) return failure;

  if (completePass) {
    if (abiVersion != POLYPASS_ABI_VERSION)
      return fmt::format("PolyPass ABI mismatch in {}: plugin={} polyc={}", impl->path, abiVersion, POLYPASS_ABI_VERSION);
    const size_t n = impl->count();
    impl->names.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const char *nm = impl->name(i);
      if (!nm) return fmt::format("polypass_pass_name({}) returned NULL in {}", i, impl->path);
      impl->names.emplace_back(nm);
      if (impl->descr)
        if (const char *d = impl->descr(i); d && *d) impl->descrs.emplace(impl->names.back(), d);
    }
  }
  impl->loaded = true;
  return {};
}

const Vector<String> &DsoPassRunner::passNames() const { return impl->names; }

std::optional<String> DsoPassRunner::passDescr(std::string_view name) const {
  const auto it = impl->descrs.find(String(name));
  if (it == impl->descrs.end()) return std::nullopt;
  return it->second;
}

Vector<uint8_t> DsoPassRunner::runPasses(const Vector<String> &steps, const Vector<uint8_t> &programBytes, String &error) {
  const std::scoped_lock lock(impl->callMutex);
  if (!impl->loaded) {
    error = "DSO not loaded; call load() first";
    return {};
  }
  // XXX steps as a NUL-terminated C-string array, as the ABI expects.
  auto raw = steps ^ map([](const auto &s) { return s.c_str(); });
  raw.push_back(nullptr);
  uint8_t *out = nullptr;
  size_t out_len = 0;
  const ::polypass_status_t rc = impl->run(raw.data(), programBytes.data(), programBytes.size(), &out, &out_len);
  if (rc != POLYPASS_OK) {
    const char *m = impl->err();
    error = fmt::format("polypass_run_passes rc={}: {}", static_cast<int>(rc), m ? m : "<null>");
    if (out) impl->free(out);
    return {};
  }
  Vector<uint8_t> result(out, out + out_len);
  if (out) impl->free(out);
  return result;
}

std::optional<uint32_t> DsoPassRunner::packageAbiVersion() const {
  if (!impl->loaded || !impl->packageAbi) return std::nullopt;
  return impl->packageAbi();
}

Vector<uint8_t> DsoPassRunner::runPackage(const std::string_view operation, const Vector<uint8_t> &request, String &error) {
  const std::scoped_lock lock(impl->callMutex);
  if (!impl->loaded) {
    error = "DSO not loaded; call load() first";
    return {};
  }
  const auto invoke = [&]() -> decltype(impl->linkPackage) {
    if (operation == polypackage::abi::LinkPackage) return impl->linkPackage;
    if (operation == polypackage::abi::LinkProgram) return impl->linkProgram;
    if (operation == polypackage::abi::SelectImplementations) return impl->selectImplementations;
    return nullptr;
  }();
  if (!invoke) {
    error = fmt::format("unknown or unavailable package operation {}", operation);
    return {};
  }
  uint8_t *output = nullptr;
  size_t outputSize = 0;
  const auto status = invoke(request.data(), request.size(), &output, &outputSize);
  if (status != POLYPACKAGE_OK) {
    const char *message = impl->packageErr();
    error = message ? message : fmt::format("package operation returned status {}", static_cast<int>(status));
    if (output) impl->packageFree(output);
    return {};
  }
  if (outputSize > 0 && !output) {
    error = "package operation returned a null result with non-zero size";
    return {};
  }
  Vector<uint8_t> result;
  if (outputSize > 0) result.assign(output, output + outputSize);
  if (output) impl->packageFree(output);
  return result;
}

std::string_view DsoPassRunner::tag() const { return impl->tag; }

} // namespace polyregion::polypass
