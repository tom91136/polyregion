#pragma once

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include "aspartame/all.hpp"

#include "polyfront/package.hpp"

namespace polyregion::polyfront::package {

using namespace aspartame;

namespace detail {

struct EncodedImplementation {
  std::string declaration;
  std::string implementation;
  std::vector<uint8_t> header;
  uint64_t rawSize;
  std::vector<uint8_t> compressed;
};

struct PackageIndex {
  const polyast::Package &package;
  std::unordered_map<polyast::Sym, std::vector<const polyast::Function *>> functionsByName;
  std::unordered_map<polyast::Sym, std::vector<const polyast::StructDef *>> definitionsByName;

  explicit PackageIndex(const polyast::Package &package) : package(package) {
    for (const auto &function : package.program.functions)
      functionsByName[function.decl.name].emplace_back(&function);
    for (const auto &definition : package.program.defs)
      definitionsByName[definition.name].emplace_back(&definition);
  }
};

inline Checked<std::vector<uint8_t>> compress(llvm::ArrayRef<uint8_t> input) {
  std::vector<uint8_t> output(::ZSTD_compressBound(input.size()));
  const auto outputSize = ::ZSTD_compress(output.data(), output.size(), input.data(), input.size(), 3);
  if (::ZSTD_isError(outputSize))
    return {.value = {},
            .errors = {"cannot compress package archive payload (zstd: " + std::string(::ZSTD_getErrorName(outputSize)) + ")"}};
  output.resize(outputSize);
  return {.value = std::move(output), .errors = {}};
}

inline Checked<polyast::Program> implementationClosure(const PackageIndex &index, const polyast::Function &root) {
  std::unordered_set<polyast::Sym> functionNames;
  std::vector<polyast::Sym> functionFrontier{root.decl.name};
  while (!functionFrontier.empty()) {
    auto name = std::move(functionFrontier.back());
    functionFrontier.pop_back();
    if (!functionNames.emplace(name).second) continue;
    const auto matches = index.functionsByName.find(name);
    if (matches == index.functionsByName.end() || matches->second.empty())
      return {.value = {}, .errors = {"package implementation closure is missing function `" + polyast::fqcn(name) + "`"}};
    for (const auto *function : matches->second)
      functionFrontier ^=
          concat(function->template collect_all<polyast::Type::FnRef>() | map([](const auto &reference) { return reference.name; }));
  }

  std::vector<polyast::Function> functions;
  std::vector<const polyast::Function *> sourceFunctions;
  for (const auto &function : index.package.program.functions) {
    if (!functionNames.contains(function.decl.name)) continue;
    sourceFunctions.emplace_back(&function);
    if (function.decl == root.decl) functions.emplace_back(function);
    else
      functions.emplace_back(
          function.withVisibility(polyast::FunctionVisibility::Internal()).withImplements({}).withRequiredCapabilities({}));
  }

  std::unordered_set<polyast::Sym> definitionNames;
  auto definitionFrontier =
      sourceFunctions | flat_map([](const auto *function) {
        return function->template collect_all<polyast::Type::Struct>() | map([](const auto &type) { return type.name; }) | to_vector();
      })
      | to_vector();
  while (!definitionFrontier.empty()) {
    auto name = std::move(definitionFrontier.back());
    definitionFrontier.pop_back();
    if (!definitionNames.emplace(name).second) continue;
    const auto matches = index.definitionsByName.find(name);
    if (matches == index.definitionsByName.end() || matches->second.empty())
      return {.value = {}, .errors = {"package implementation closure is missing struct `" + polyast::fqcn(name) + "`"}};
    for (const auto *definition : matches->second)
      definitionFrontier ^=
          concat(definition->template collect_all<polyast::Type::Struct>() | map([](const auto &type) { return type.name; }));
  }

  auto definitions =
      index.package.program.defs | filter([&](const auto &definition) { return definitionNames.contains(definition.name); }) | to_vector();
  return {.value = polyast::Program({}, std::move(functions), std::move(definitions), index.package.program.phase,
                                    index.package.program.metadata),
          .errors = {}};
}

inline Checked<EncodedImplementation> encodeImplementation(const PackageIndex &index, const polyast::Function &root) {
  if (!root.implements) return {.value = {}, .errors = {"package archive root has no public declaration"}};
  auto closure = implementationClosure(index, root);
  if (!closure) return {.value = {}, .errors = std::move(closure.errors)};
  const auto raw = polyast::hashed_program_to_msgpack(*closure.value);
  auto compressed = compress(raw);
  if (!compressed) return {.value = {}, .errors = std::move(compressed.errors)};
  return {.value = EncodedImplementation{.declaration = polyast::fqcn(*root.implements),
                                         .implementation = polyast::fqcn(root.decl.name),
                                         .header = encodeHeader(root),
                                         .rawSize = static_cast<uint64_t>(raw.size()),
                                         .compressed = std::move(*compressed.value)},
          .errors = {}};
}

inline Checked<std::vector<EncodedImplementation>> encodeImplementations(const polyast::Package &package) {
  const PackageIndex packageIndex(package);
  const auto roots = package.program.functions ^ collect([](const auto &function) -> std::optional<const polyast::Function *> {
                       return function.implements ? std::optional<const polyast::Function *>{&function} : std::nullopt;
                     });
  std::vector<std::optional<EncodedImplementation>> encoded(roots.size());
  std::vector<std::string> errors;
  std::mutex errorsMutex;
  std::exception_ptr workerFailure;
  std::atomic<size_t> next = 0;
  const auto worker = [&] {
    try {
      for (;;) {
        const auto index = next.fetch_add(1, std::memory_order_relaxed);
        if (index >= roots.size()) return;
        auto result = encodeImplementation(packageIndex, *roots[index]);
        if (result) encoded[index] = std::move(*result.value);
        else {
          const std::scoped_lock lock(errorsMutex);
          errors.insert(errors.end(), std::make_move_iterator(result.errors.begin()), std::make_move_iterator(result.errors.end()));
        }
      }
    } catch (...) {
      const std::scoped_lock lock(errorsMutex);
      if (!workerFailure) workerFailure = std::current_exception();
    }
  };
  const auto workerCount = std::min<size_t>(roots.size(), std::max(1U, std::thread::hardware_concurrency()));
  std::optional<std::string> startError;
  {
    std::vector<std::thread> workers;
    const auto joinWorkers = llvm::scope_exit([&] {
      for (auto &thread : workers)
        thread.join();
    });
    try {
      workers.reserve(workerCount);
      for (size_t index = 0; index < workerCount; ++index)
        workers.emplace_back(worker);
    } catch (const std::exception &error) {
      startError = "cannot start package encoder workers: " + std::string(error.what());
    }
  }
  if (startError) return {.value = {}, .errors = {std::move(*startError)}};
  if (workerFailure) {
    try {
      std::rethrow_exception(workerFailure);
    } catch (const std::exception &error) {
      return {.value = {}, .errors = {"package encoder worker failed: " + std::string(error.what())}};
    } catch (...) {
      return {.value = {}, .errors = {"package encoder worker failed"}};
    }
  }
  if (!errors.empty()) return {.value = {}, .errors = std::move(errors)};

  std::vector<EncodedImplementation> out;
  out.reserve(encoded.size());
  for (auto &item : encoded)
    out.emplace_back(std::move(*item));
  return {.value = std::move(out), .errors = {}};
}

inline Checked<std::vector<uint8_t>> encodeArchive(const polyast::Interface &interface, const std::vector<EncodedImplementation> &encoded) {
  const auto interfaceRaw = polyast::interface_to_msgpack(interface);
  auto interfaceCompressed = compress(interfaceRaw);
  if (!interfaceCompressed) return {.value = {}, .errors = std::move(interfaceCompressed.errors)};

  auto entries = encoded ^ map([](const auto &item) {
                   return ArchiveEntry{.declaration = item.declaration,
                                       .implementation = item.implementation,
                                       .header = item.header,
                                       .offset = 0,
                                       .compressedSize = item.compressed.size(),
                                       .uncompressedSize = item.rawSize};
                 });
  const auto appendIndex = [](std::vector<uint8_t> &out, const ArchiveEntry &entry) {
    appendString(out, entry.declaration);
    appendString(out, entry.implementation);
    appendBytes(out, entry.header);
    appendU64(out, entry.offset);
    appendU64(out, entry.compressedSize);
    appendU64(out, entry.uncompressedSize);
  };
  std::vector<uint8_t> index;
  for (const auto &entry : entries)
    appendIndex(index, entry);
  uint64_t offset = sizeof(ArchiveMagic) + 4 + 8 + 8 + 4 + index.size() + interfaceCompressed.value->size();
  index.clear();
  for (auto &entry : entries) {
    entry.offset = offset;
    offset += entry.compressedSize;
    appendIndex(index, entry);
  }

  std::vector<uint8_t> out;
  out.reserve(static_cast<size_t>(offset));
  out.insert(out.end(), std::begin(ArchiveMagic), std::end(ArchiveMagic));
  appendU32(out, ArchiveVersion);
  appendU64(out, interfaceCompressed.value->size());
  appendU64(out, interfaceRaw.size());
  appendU32(out, static_cast<uint32_t>(entries.size()));
  out.insert(out.end(), index.begin(), index.end());
  out.insert(out.end(), interfaceCompressed.value->begin(), interfaceCompressed.value->end());
  for (const auto &item : encoded)
    out.insert(out.end(), item.compressed.begin(), item.compressed.end());
  return {.value = std::move(out), .errors = {}};
}

} // namespace detail

struct ValidatedArchiveFragment {
  Archive archive;
  std::vector<polyast::Program> implementations;
};

inline Checked<ValidatedArchiveFragment> validateArchiveFragment(Archive archive) {
  if (!archive.storage) return {.value = {}, .errors = {"package fragment `" + archive.path + "` has no backing storage"}};
  const auto data = archive.storage->getBuffer();
  const auto bytes = llvm::ArrayRef(reinterpret_cast<const uint8_t *>(data.data()), data.size());
  std::vector<polyast::Program> implementations;
  implementations.reserve(archive.entries.size());
  for (const auto &entry : archive.entries) {
    auto decoded = detail::decodeValidatedImplementation(entry, bytes);
    if (!decoded) return {.value = {}, .errors = std::move(decoded.errors)};
    implementations.emplace_back(std::move(*decoded.value));
  }
  return {.value = ValidatedArchiveFragment{.archive = std::move(archive), .implementations = std::move(implementations)}, .errors = {}};
}

class ArchiveBuilder {
public:
  explicit ArchiveBuilder(polyast::Interface interface) : interface(std::move(interface)) {
    declarationsByName = this->interface.declarations | zip_with_index<size_t>()
                         | group_map([](const auto &declaration, const auto &) { return declaration.name; },
                                     [](const auto &, const auto index) { return index; });
  }

  Checked<bool> addPackage(const polyast::Package &package) {
    auto declarations = declarationIndexes(package.interface);
    if (!declarations) return {.value = {}, .errors = std::move(declarations.errors)};
    auto additions = detail::encodeImplementations(package);
    if (!additions) return {.value = {}, .errors = std::move(additions.errors)};
    return addEncodedAndCover(std::move(*additions.value), *declarations.value);
  }

  Checked<bool> addArchive(const ValidatedArchiveFragment &fragment) {
    const auto &archive = fragment.archive;
    auto declarations = declarationIndexes(archive.interface);
    if (!declarations) return {.value = {}, .errors = std::move(declarations.errors)};
    if (!archive.storage) return {.value = {}, .errors = {"package fragment `" + archive.path + "` has no backing storage"}};
    const auto data = archive.storage->getBuffer();
    const auto bytes = llvm::ArrayRef(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    auto additions = archive.entries ^ map([&](const auto &entry) {
                       const auto compressed = bytes.slice(static_cast<size_t>(entry.offset), static_cast<size_t>(entry.compressedSize));
                       return detail::EncodedImplementation{.declaration = entry.declaration,
                                                            .implementation = entry.implementation,
                                                            .header = entry.header,
                                                            .rawSize = entry.uncompressedSize,
                                                            .compressed = std::vector<uint8_t>(compressed.begin(), compressed.end())};
                     });
    return addEncodedAndCover(std::move(additions), *declarations.value);
  }

  Checked<Archive> publishFile(const std::string &path) const {
    if (auto errors = archiveInterfaceErrors(interface); !errors.empty()) return {.value = {}, .errors = std::move(errors)};
    if (const auto errors = completenessErrors(); !errors.empty()) return {.value = {}, .errors = errors};
    auto encoded = detail::encodeArchive(interface, implementations);
    if (!encoded) return {.value = {}, .errors = std::move(encoded.errors)};

    Checked<Archive> out;
    llvm::SmallString<256> temporaryModel(path);
    temporaryModel.append(".tmp-%%%%%%");
    llvm::SmallString<256> temporary;
    int temporaryFd = -1;
    if (const auto error = llvm::sys::fs::createUniqueFile(temporaryModel, temporaryFd, temporary))
      return {.value = {}, .errors = {"cannot create temporary package: " + error.message()}};
    const auto cleanup = llvm::scope_exit([&] { (void)llvm::sys::fs::remove(temporary, false); });
    const auto fail = [&](std::string error) {
      out.errors.emplace_back(std::move(error));
      return out;
    };

    llvm::raw_fd_ostream stream(temporaryFd, true);
    stream.write(reinterpret_cast<const char *>(encoded.value->data()), encoded.value->size());
    stream.close();
    if (stream.has_error()) return fail("cannot write temporary package: " + stream.error().message());
    auto staged = loadPackageFile(temporary.str().str());
    if (!staged) return fail("cannot verify temporary package: " + (staged.errors ^ mk_string("; ")));
    if (staged.value->interface != interface) return fail("temporary package interface differs after serialisation");
#ifdef _WIN32
    // Windows cannot replace a file while the verification mapping is open. Preserve this publisher's exact
    // snapshot in an owned buffer after the rename instead.
    staged.value->storage.reset();
#endif
    if (const auto error = llvm::sys::fs::rename(temporary, path)) return fail("cannot emit package: " + error.message());
#ifndef _WIN32
    staged.value->path = path;
    return staged;
#else
    const auto bytes = llvm::StringRef(reinterpret_cast<const char *>(encoded.value->data()), encoded.value->size());
    return detail::decodeArchive(path, std::shared_ptr<const llvm::MemoryBuffer>(llvm::MemoryBuffer::getMemBufferCopy(bytes, path)));
#endif
  }

  Checked<Archive> publish(const std::string &root) const {
    const auto packageName = polyast::fqcn(interface.name);
    if (!safePathComponent(packageName)) return {.value = {}, .errors = {"invalid package identity `" + packageName + "`"}};

    llvm::SmallString<256> directory(root);
    llvm::sys::path::append(directory, packageName);
    if (llvm::sys::fs::exists(directory) && llvm::sys::fs::is_symlink_file(directory))
      return {.value = {}, .errors = {"package emission directory cannot be a symbolic link"}};
    if (const auto error = llvm::sys::fs::create_directories(directory))
      return {.value = {}, .errors = {"cannot create package directory: " + error.message()}};

    llvm::SmallString<256> target(directory);
    llvm::sys::path::append(target, PackageName);
    return publishFile(target.str().str());
  }

private:
  Checked<std::vector<size_t>> declarationIndexes(const polyast::Interface &fragment) const {
    if (auto errors = archiveInterfaceErrors(interface); !errors.empty()) return {.value = {}, .errors = std::move(errors)};
    if (auto errors = archiveInterfaceErrors(fragment); !errors.empty()) return {.value = {}, .errors = std::move(errors)};
    if (fragment.name != interface.name) return {.value = {}, .errors = {"package fragment identity differs"}};
    if (fragment.metadata != interface.metadata) return {.value = {}, .errors = {"package fragment metadata differs"}};
    std::vector<size_t> indexes;
    indexes.reserve(fragment.declarations.size());
    for (const auto &declaration : fragment.declarations) {
      const auto sameName = declarationsByName.find(declaration.name);
      if (sameName != declarationsByName.end()) {
        if (const auto exact = sameName->second ^ find([&](const auto index) { return interface.declarations[index] == declaration; })) {
          indexes.emplace_back(*exact);
          continue;
        }
      }
      return {.value = {},
              .errors = {sameName == declarationsByName.end()
                             ? "package fragment contains unknown declaration `" + polyast::fqcn(declaration.name) + "`"
                             : "package fragment declaration `" + polyast::fqcn(declaration.name) + "` differs"}};
    }
    return {.value = std::move(indexes), .errors = {}};
  }

  Checked<bool> addEncoded(std::vector<detail::EncodedImplementation> additions) {
    for (const auto &addition : additions) {
      const auto existing = implementationByName.find(addition.implementation);
      if (existing != implementationByName.end()) {
        const auto &item = implementations[existing->second];
        if (item.declaration != addition.declaration || item.header != addition.header || item.rawSize != addition.rawSize
            || item.compressed != addition.compressed)
          return {.value = {}, .errors = {"package contains conflicting implementation `" + addition.implementation + "`"}};
      }
    }
    for (auto &addition : additions) {
      if (implementationByName.contains(addition.implementation)) continue;
      implementationByName.emplace(addition.implementation, implementations.size());
      implementations.emplace_back(std::move(addition));
    }
    return {.value = true, .errors = {}};
  }

  Checked<bool> addEncodedAndCover(std::vector<detail::EncodedImplementation> additions, const std::vector<size_t> &declarationIndexes) {
    const auto coveredNames = additions | map([](const auto &addition) { return addition.declaration; }) | to<std::unordered_set>();
    auto added = addEncoded(std::move(additions));
    if (added)
      coveredDeclarations ^= concat(declarationIndexes ^ filter([&](const auto index) {
                                      return coveredNames.contains(polyast::fqcn(interface.declarations[index].name));
                                    }));
    return added;
  }

  std::vector<std::string> completenessErrors() const {
    return interface.declarations | zip_with_index<size_t>()
           | collect([&](const auto &declaration, const auto index) -> std::optional<std::string> {
               if (coveredDeclarations.contains(index)) return {};
               return "public declaration `" + polyast::fqcn(declaration.name) + "` has no compatible implementation";
             })
           | to_vector();
  }

  polyast::Interface interface;
  std::unordered_map<polyast::Sym, std::vector<size_t>> declarationsByName;
  std::vector<detail::EncodedImplementation> implementations;
  std::unordered_map<std::string, size_t> implementationByName;
  std::unordered_set<size_t> coveredDeclarations;
};

inline Checked<Archive> publishPackage(const polyast::Package &package, const std::string &root) {
  ArchiveBuilder builder(package.interface);
  auto added = builder.addPackage(package);
  if (!added) return {.value = {}, .errors = std::move(added.errors)};
  return builder.publish(root);
}

} // namespace polyregion::polyfront::package
