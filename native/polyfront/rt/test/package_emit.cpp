#include "polyfront/package_emit.hpp"

#include <atomic>
#include <charconv>
#include <string>
#include <thread>

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/raw_ostream.h"

#include <catch2/catch_test_macros.hpp>

#include "polyfront/package.hpp"
#include "polyfront/package_program.hpp"

namespace {

using namespace polyregion::polyast;
using namespace polyregion::polyast::dsl;
using namespace polyregion::polyfront;
using namespace polyregion::polyfront::package;
using namespace aspartame;

Package fixture(int32_t increment) {
  const auto i32 = Type::IntS32().widen();
  const auto publicName = Sym({"foo", "bar", "apply"});
  const auto implementationName = Sym({"foo", "implementation", "apply"});
  const auto publicDecl = FunctionDecl(publicName, {}, {}, {Arg(Named("x", i32), {})}, {}, {}, i32, FunctionAffinity::Host());
  const auto implementationDecl = publicDecl.withName(implementationName);
  const auto x = NamedBuilder(Named("x", i32));
  const auto implementation =
      Function(implementationDecl, {ret(call(Intr::Add(x, Term::IntS32Const(increment).widen(), i32)))}, FunctionVisibility::Exported(),
               FunctionFpMode::Relaxed(), CallConvention::RegularCall(), publicName);
  return {Interface(Sym({"foo"}), {publicDecl}, {MetaEntry("increment", std::to_string(increment))}), packageProgram({implementation}, {})};
}

Checked<Package> loadPackageSelection(const Archive &archive, const std::string &declaration) {
  auto headers = loadPackageHeaders(archive, declaration);
  if (!headers) return headers;
  const auto implementations =
      headers.value->program.functions | map([](const auto &function) { return fqcn(function.decl.name); }) | to<std::unordered_set>();
  return hydratePackage(archive, *headers.value, implementations);
}

class TemporaryDirectory {
public:
  TemporaryDirectory() { REQUIRE_FALSE(llvm::sys::fs::createUniqueDirectory("polyregion-package-test", path)); }
  ~TemporaryDirectory() { llvm::sys::fs::remove_directories(path); }

  llvm::SmallString<128> path;
};

bool writeBytes(const llvm::StringRef path, const std::vector<uint8_t> &bytes) {
  std::error_code error;
  llvm::raw_fd_ostream stream(path, error);
  if (error) return false;
  stream.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  stream.close();
  return !stream.has_error();
}

std::string polycExecutable() {
  if (llvm::sys::fs::exists(POLYC_TEST_EXECUTABLE)) return POLYC_TEST_EXECUTABLE;
  if (const auto path = llvm::sys::findProgramByName("polyc")) return *path;
  return POLYC_TEST_EXECUTABLE;
}

Checked<Archive> linkPackage(const PackageLinkRequest &request, const std::string &root) {
  TemporaryDirectory inputs;
  llvm::SmallString<128> interfacePath(inputs.path), errorPath(inputs.path);
  llvm::sys::path::append(interfacePath, "interface.polyast");
  llvm::sys::path::append(errorPath, "stderr.txt");
  if (!writeBytes(interfacePath, interface_to_msgpack(request.interface))) return {{}, {"cannot write package interface input"}};

  const auto executable = polycExecutable();
  std::vector<std::string> ownedArgs{executable, "package", "link"};
  if (!request.capabilities.empty()) ownedArgs.emplace_back("--capabilities=" + (request.capabilities | mk_string(",")));
  ownedArgs.emplace_back(interfacePath.str());
  ownedArgs.emplace_back(root);
  for (size_t index = 0; index < request.fragments.size(); ++index) {
    llvm::SmallString<128> programPath(inputs.path);
    llvm::sys::path::append(programPath, "program-" + std::to_string(index) + ".polyast");
    if (!writeBytes(programPath, hashed_program_to_msgpack(request.fragments[index].program)))
      return {{}, {"cannot write package program input"}};
    ownedArgs.emplace_back(programPath.str());
  }
  const auto args = ownedArgs | map([](const auto &arg) { return llvm::StringRef(arg); }) | to_vector();
  std::string executionError;
  const int code =
      llvm::sys::ExecuteAndWait(executable, args, std::nullopt, {std::nullopt, std::nullopt, errorPath.str()}, 0, 0, &executionError);
  if (code != 0) {
    std::vector<std::string> errors;
    if (const auto buffer = llvm::MemoryBuffer::getFile(errorPath)) {
      std::string diagnostic = (*buffer)->getBuffer().str();
      for (size_t offset = 0; offset <= diagnostic.size();) {
        const auto end = diagnostic.find('\n', offset);
        auto line = diagnostic.substr(offset, end - offset);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) errors.emplace_back(line);
        if (end == std::string::npos) break;
        offset = end + 1;
      }
    }
    if (!executionError.empty()) errors.emplace_back(std::move(executionError));
    if (errors.empty()) errors.emplace_back("polyc package link exited with code " + std::to_string(code));
    return {{}, std::move(errors)};
  }
  return loadPackage(polyregion::polyast::fqcn(request.interface.name), {root});
}

Checked<Archive> emitPackage(const Package &package, const std::string &root) {
  return linkPackage(PackageLinkRequest(package.interface, {PackageFragment("package", package.program)}, {}, false), root);
}

struct PackResult {
  int code;
  std::string errors;
};

PackResult packFragment(const Interface &interface, const Program &program) {
  TemporaryDirectory inputs;
  TemporaryDirectory output;
  REQUIRE(program.functions.size() == 1);
  const auto &root = program.functions.front();
  REQUIRE(root.implements);
  const auto raw = hashed_program_to_msgpack(program);
  const auto compressed = detail::compress(raw);
  REQUIRE(compressed);
  const detail::EncodedImplementation implementation{polyregion::polyast::fqcn(*root.implements), polyregion::polyast::fqcn(root.decl.name),
                                                     detail::encodeHeader(root), raw.size(), *compressed.value};
  const auto archive = detail::encodeArchive(interface, {implementation});
  REQUIRE(archive);
  llvm::SmallString<128> interfacePath(inputs.path), fragmentPath(inputs.path), errorPath(inputs.path);
  llvm::sys::path::append(interfacePath, "interface.polyast");
  llvm::sys::path::append(fragmentPath, "fragment.polyast");
  llvm::sys::path::append(errorPath, "stderr.txt");
  REQUIRE(writeBytes(interfacePath, interface_to_msgpack(interface)));
  REQUIRE(writeBytes(fragmentPath, *archive.value));

  const auto executable = polycExecutable();
  const std::vector<std::string> ownedArgs{
      executable, "package", "pack", interfacePath.str().str(), output.path.str().str(), fragmentPath.str().str()};
  const auto args = ownedArgs | map([](const auto &arg) { return llvm::StringRef(arg); }) | to_vector();
  std::string executionError;
  const auto code =
      llvm::sys::ExecuteAndWait(executable, args, std::nullopt, {std::nullopt, std::nullopt, errorPath.str()}, 0, 0, &executionError);
  std::string errors = executionError;
  if (const auto buffer = llvm::MemoryBuffer::getFile(errorPath)) errors += (*buffer)->getBuffer().str();
  return {code, std::move(errors)};
}

} // namespace

TEST_CASE("packages emit as one file") {
  TemporaryDirectory root;
  const auto first = fixture(1);
  const auto emittedFirst = emitPackage(first, root.path.str().str());
  REQUIRE(emittedFirst);
  CHECK(emittedFirst.value->interface == first.interface);
  const auto selectedFirst = loadPackageSelection(*emittedFirst.value, "foo.bar.apply");
  REQUIRE(selectedFirst);
  CHECK(*selectedFirst.value == first);
  llvm::SmallString<128> path(root.path);
  llvm::sys::path::append(path, "foo", "lib.polyast");
  CHECK(llvm::sys::fs::is_regular_file(path));

  const auto second = fixture(2);
  const auto emittedSecond = emitPackage(second, root.path.str().str());
  REQUIRE(emittedSecond);
  const auto loaded = loadPackage("foo", {root.path.str().str()});
  REQUIRE(loaded);
  const auto selectedSecond = loadPackageSelection(*loaded.value, "foo.bar.apply");
  REQUIRE(selectedSecond);
  CHECK(*selectedSecond.value == second);
}

TEST_CASE("package packing reuses precompressed fragment archives") {
  TemporaryDirectory fragments;
  TemporaryDirectory root;
  const auto value = fixture(7);
  ArchiveBuilder fragmentBuilder(value.interface);
  REQUIRE(fragmentBuilder.addPackage(value));
  llvm::SmallString<128> fragmentPath(fragments.path);
  llvm::sys::path::append(fragmentPath, "fragment.polyast");
  const auto fragment = fragmentBuilder.publishFile(fragmentPath.str().str());
  REQUIRE(fragment);

  ArchiveBuilder packageBuilder(value.interface);
  const auto validated = validateArchiveFragment(std::move(*fragment.value));
  REQUIRE(validated);
  REQUIRE(packageBuilder.addArchive(*validated.value));
  const auto packed = packageBuilder.publish(root.path.str().str());
  REQUIRE(packed);
  const auto selected = loadPackageSelection(*packed.value, "foo.bar.apply");
  REQUIRE(selected);
  CHECK(*selected.value == value);
}

TEST_CASE("package packing tracks overloaded declarations by signature") {
  TemporaryDirectory fragments;
  const auto name = Sym({"foo", "apply"});
  const auto declaration = [&](const Type::Any &type) {
    return FunctionDecl(name, {}, {}, {Arg(Named("value", type), {})}, {}, {}, type, FunctionAffinity::Host());
  };
  const auto implementation = [&](const FunctionDecl &publicDecl, const std::string &suffix) {
    const auto decl = publicDecl.withName(Sym({"foo", "implementation", suffix}));
    return Function(decl, {ret(Term::Select(decl.args.front().named, {}, decl.rtn))}, FunctionVisibility::Exported(),
                    FunctionFpMode::Relaxed(), CallConvention::RegularCall(), name);
  };
  const auto i32 = declaration(Type::IntS32());
  const auto f32 = declaration(Type::Float32());
  const auto interface = Interface(Sym({"foo"}), {i32, f32}, {});
  const auto i32Package = Package(interface.withDeclarations({i32}), packageProgram({implementation(i32, "i32")}, {}));
  ArchiveBuilder fragmentBuilder(i32Package.interface);
  REQUIRE(fragmentBuilder.addPackage(i32Package));
  llvm::SmallString<128> fragmentPath(fragments.path);
  llvm::sys::path::append(fragmentPath, "i32.polyast");
  const auto fragment = fragmentBuilder.publishFile(fragmentPath.str().str());
  REQUIRE(fragment);

  ArchiveBuilder packageBuilder(interface);
  const auto validated = validateArchiveFragment(std::move(*fragment.value));
  REQUIRE(validated);
  REQUIRE(packageBuilder.addArchive(*validated.value));
  llvm::SmallString<128> incompletePath(fragments.path);
  llvm::sys::path::append(incompletePath, "incomplete.polyast");
  const auto incomplete = packageBuilder.publishFile(incompletePath.str().str());
  REQUIRE_FALSE(incomplete);
  CHECK(incomplete.errors == std::vector<std::string>{"public declaration `foo.apply` has no compatible implementation"});
}

TEST_CASE("package headers hold bodyless roots and hydration loads only chosen implementations") {
  TemporaryDirectory root;
  const auto name = Sym({"foo", "apply"});
  const auto declaration = [&](const Type::Any &type) {
    return FunctionDecl(name, {}, {}, {Arg(Named("value", type), {})}, {}, {}, type, FunctionAffinity::Host());
  };
  const auto implementation = [&](const FunctionDecl &publicDecl, const std::string &suffix) {
    const auto decl = publicDecl.withName(Sym({"foo", "implementation", suffix}));
    return Function(decl, {ret(Term::Select(decl.args.front().named, {}, decl.rtn))}, FunctionVisibility::Exported(),
                    FunctionFpMode::Relaxed(), CallConvention::RegularCall(), name, {"gpu"});
  };
  const auto i32 = declaration(Type::IntS32());
  const auto f32 = declaration(Type::Float32());
  const auto linked = linkPackage(PackageLinkRequest(Interface(Sym({"foo"}), {i32, f32}, {}),
                                                     {PackageFragment("i32", packageProgram({implementation(i32, "i32")}, {})),
                                                      PackageFragment("f32", packageProgram({implementation(f32, "f32")}, {}))},
                                                     {"gpu"}, false),
                                  root.path.str().str());
  REQUIRE(linked);
  const auto headers = loadPackageHeaders(*linked.value, "foo.apply");
  REQUIRE(headers);
  REQUIRE(headers.value->program.functions.size() == 2);
  for (const auto &function : headers.value->program.functions) {
    CHECK(function.body.empty());
    CHECK(function.requiredCapabilities == std::vector<std::string>{"gpu"});
  }
  CHECK(satisfiable(*headers.value, "foo.apply", {"gpu"}));
  CHECK_FALSE(satisfiable(*headers.value, "foo.apply", {}));

  const auto hydrated = hydratePackage(*linked.value, *headers.value, {"foo.implementation.i32"});
  REQUIRE(hydrated);
  for (const auto &function : hydrated.value->program.functions)
    CHECK(function.body.empty() == (fqcn(function.decl.name) == "foo.implementation.f32"));
}

TEST_CASE("package linking preserves overloads split across fragments") {
  TemporaryDirectory root;
  const auto name = Sym({"foo", "apply"});
  const auto declaration = [&](const Type::Any &type) {
    return FunctionDecl(name, {}, {}, {Arg(Named("value", type), {})}, {}, {}, type, FunctionAffinity::Host());
  };
  const auto implementation = [&](const FunctionDecl &publicDecl, const std::string &suffix) {
    const auto decl = publicDecl.withName(Sym({"foo", "implementation", suffix}));
    return Function(decl, {ret(Term::Select(decl.args.front().named, {}, decl.rtn))}, FunctionVisibility::Exported(),
                    FunctionFpMode::Relaxed(), CallConvention::RegularCall(), name);
  };
  const auto i32 = declaration(Type::IntS32());
  const auto f32 = declaration(Type::Float32());
  const auto interface = Interface(Sym({"foo"}), {i32, f32}, {});
  const auto linked = linkPackage(PackageLinkRequest(interface,
                                                     {PackageFragment("i32", packageProgram({implementation(i32, "i32")}, {})),
                                                      PackageFragment("f32", packageProgram({implementation(f32, "f32")}, {}))},
                                                     {}, false),
                                  root.path.str().str());
  REQUIRE(linked);
  const auto selected = loadPackageSelection(*linked.value, "foo.apply");
  REQUIRE(selected);
  CHECK(selected.value->interface == interface);
  CHECK((selected.value->program.functions | count([&](const auto &function) {
           return function.implements == name && function.decl.args.front().named.tpe == Type::IntS32();
         }))
        == 1);
  CHECK((selected.value->program.functions | count([&](const auto &function) {
           return function.implements == name && function.decl.args.front().named.tpe == Type::Float32();
         }))
        == 1);
}

TEST_CASE("package packing validates precompressed implementation roots") {
  const auto value = fixture(1);
  const auto root = value.program.functions.front();

  SECTION("visibility") {
    const auto result = packFragment(value.interface, packageProgram({root.withVisibility(FunctionVisibility::Internal())}, {}));
    CHECK(result.code == 4);
    CHECK(result.errors ^ contains_slice("non-exported implementation root"));
  }

  SECTION("signature") {
    const auto mismatched = root.withDecl(root.decl.withRtn(Type::Float32()));
    const auto result = packFragment(value.interface, packageProgram({mismatched}, {}));
    CHECK(result.code == 4);
    CHECK(result.errors ^ contains_slice("matches 0 public declarations"));
  }
}

TEST_CASE("package selection and packing reject a malformed implementation payload") {
  TemporaryDirectory root;
  const auto value = fixture(7);
  const std::vector<uint8_t> malformed{0x81, 0xa3, 'b', 'a', 'd'};
  const auto compressed = detail::compress(malformed);
  REQUIRE(compressed);
  const detail::EncodedImplementation implementation{"foo.bar.apply", "foo.implementation.apply",
                                                     detail::encodeHeader(value.program.functions.front()), malformed.size(),
                                                     *compressed.value};
  const auto encoded = detail::encodeArchive(value.interface, {implementation});
  REQUIRE(encoded);
  llvm::SmallString<128> path(root.path);
  llvm::sys::path::append(path, "malformed.polyast");
  REQUIRE(writeBytes(path, *encoded.value));

  const auto archive = loadPackageFile(path.str().str());
  REQUIRE(archive);
  const auto selected = loadPackageSelection(*archive.value, "foo.bar.apply");
  REQUIRE_FALSE(selected);
  CHECK(selected.errors ^ exists([](const auto &error) { return error ^ contains_slice("cannot decode package implementation"); }));
  ArchiveBuilder builder(value.interface);
  const auto validated = validateArchiveFragment(std::move(*archive.value));
  REQUIRE_FALSE(validated);
  CHECK(validated.errors ^ exists([](const auto &error) { return error ^ contains_slice("cannot decode package implementation"); }));
}

TEST_CASE("package selection rejects a target-qualified required capability") {
  TemporaryDirectory root;
  const auto value = fixture(7);
  const auto qualified = value.program.functions.front().withRequiredCapabilities({"foo.thrust@cuda"});
  const auto raw = hashed_program_to_msgpack(Program({}, {qualified}, {}, PassPhase::Initial(), {}));
  const auto compressed = detail::compress(raw);
  REQUIRE(compressed);
  const detail::EncodedImplementation implementation{"foo.bar.apply", "foo.implementation.apply", detail::encodeHeader(qualified),
                                                     raw.size(), *compressed.value};
  const auto encoded = detail::encodeArchive(value.interface, {implementation});
  REQUIRE(encoded);
  llvm::SmallString<128> path(root.path);
  llvm::sys::path::append(path, "qualified.polyast");
  REQUIRE(writeBytes(path, *encoded.value));

  const auto archive = loadPackageFile(path.str().str());
  REQUIRE(archive);
  const auto selected = loadPackageSelection(*archive.value, "foo.bar.apply");
  REQUIRE_FALSE(selected);
  CHECK(selected.errors ^ exists([](const auto &error) { return error ^ contains_slice("malformed capability `foo.thrust@cuda`"); }));
}

TEST_CASE("package archive decoding rejects inconsistent indexes") {
  TemporaryDirectory root;
  const auto value = fixture(7);
  const auto raw = hashed_program_to_msgpack(value.program);
  const auto compressed = detail::compress(raw);
  REQUIRE(compressed);
  const detail::EncodedImplementation implementation{"foo.bar.apply", "foo.implementation.apply",
                                                     detail::encodeHeader(value.program.functions.front()), raw.size(), *compressed.value};
  const auto writeArchive = [&](const std::string &name, const std::vector<detail::EncodedImplementation> &implementations) {
    const auto encoded = detail::encodeArchive(value.interface, implementations);
    REQUIRE(encoded);
    llvm::SmallString<128> path(root.path);
    llvm::sys::path::append(path, name);
    REQUIRE(writeBytes(path, *encoded.value));
    return path.str().str();
  };

  const auto duplicate = loadPackageFile(writeArchive("duplicate.polyast", {implementation, implementation}));
  REQUIRE_FALSE(duplicate);
  CHECK(duplicate.errors
        ^ exists([](const auto &error) { return error ^ contains_slice("duplicate implementation `foo.implementation.apply`"); }));

  auto undeclared = implementation;
  undeclared.declaration = "foo.missing";
  const auto unknown = loadPackageFile(writeArchive("undeclared.polyast", {undeclared}));
  REQUIRE_FALSE(unknown);
  CHECK(unknown.errors ^ exists([](const auto &error) { return error ^ contains_slice("implements undeclared symbol `foo.missing`"); }));

  auto trailingBytes = detail::encodeArchive(value.interface, {implementation});
  REQUIRE(trailingBytes);
  trailingBytes.value->emplace_back(0);
  llvm::SmallString<128> trailingPath(root.path);
  llvm::sys::path::append(trailingPath, "trailing.polyast");
  REQUIRE(writeBytes(trailingPath, *trailingBytes.value));
  const auto trailing = loadPackageFile(trailingPath.str().str());
  REQUIRE_FALSE(trailing);
  CHECK(trailing.errors ^ exists([](const auto &error) { return error ^ contains_slice("trailing bytes"); }));
}

TEST_CASE("package selection validates its indexed implementation root") {
  TemporaryDirectory root;
  const auto value = fixture(7);
  const auto raw = hashed_program_to_msgpack(value.program);
  const auto compressed = detail::compress(raw);
  REQUIRE(compressed);
  const auto otherRoot =
      value.program.functions.front().withDecl(value.program.functions.front().decl.withName(Sym({"foo", "implementation", "other"})));
  const detail::EncodedImplementation mismatched{"foo.bar.apply", "foo.implementation.other", detail::encodeHeader(otherRoot), raw.size(),
                                                 *compressed.value};
  const auto encoded = detail::encodeArchive(value.interface, {mismatched});
  REQUIRE(encoded);
  llvm::SmallString<128> path(root.path);
  llvm::sys::path::append(path, "mismatched-root.polyast");
  REQUIRE(writeBytes(path, *encoded.value));
  const auto archive = loadPackageFile(path.str().str());
  REQUIRE(archive);
  const auto selected = loadPackageSelection(*archive.value, "foo.bar.apply");
  REQUIRE_FALSE(selected);
  CHECK(selected.errors
        ^ exists([](const auto &error) { return error ^ contains_slice("does not contain its declared implementation root"); }));
}

TEST_CASE("package loading reports a malformed compressed interface") {
  TemporaryDirectory root;
  const std::vector<uint8_t> malformed{0x81, 0xa3, 'b', 'a', 'd'};
  const auto compressed = detail::compress(malformed);
  REQUIRE(compressed);
  std::vector<uint8_t> archive;
  archive.insert(archive.end(), std::begin(detail::ArchiveMagic), std::end(detail::ArchiveMagic));
  detail::appendU32(archive, detail::ArchiveVersion);
  detail::appendU64(archive, compressed.value->size());
  detail::appendU64(archive, malformed.size());
  detail::appendU32(archive, 0);
  archive.insert(archive.end(), compressed.value->begin(), compressed.value->end());
  llvm::SmallString<128> path(root.path);
  llvm::sys::path::append(path, "malformed-interface.polyast");
  REQUIRE(writeBytes(path, archive));

  const auto loaded = loadPackageFile(path.str().str());
  REQUIRE_FALSE(loaded);
  CHECK(loaded.errors ^ exists([](const auto &error) { return error ^ contains_slice("cannot decode package archive interface"); }));
}

TEST_CASE("concurrent package emitters return their own staged package") {
  TemporaryDirectory root;
  std::optional<Checked<Archive>> first;
  std::optional<Checked<Archive>> second;
  const auto firstFixture = fixture(1);
  const auto secondFixture = fixture(2);
  std::thread firstThread([&] { first = publishPackage(firstFixture, root.path.str().str()); });
  std::thread secondThread([&] { second = publishPackage(secondFixture, root.path.str().str()); });
  firstThread.join();
  secondThread.join();
  REQUIRE(first);
  REQUIRE(*first);
  const auto firstSelected = loadPackageSelection(*first->value, "foo.bar.apply");
  REQUIRE(firstSelected);
  CHECK(*firstSelected.value == firstFixture);
  REQUIRE(second);
  REQUIRE(*second);
  const auto secondSelected = loadPackageSelection(*second->value, "foo.bar.apply");
  REQUIRE(secondSelected);
  CHECK(*secondSelected.value == secondFixture);
}

TEST_CASE("package readers tolerate concurrent replacement") {
  TemporaryDirectory root;
  REQUIRE(publishPackage(fixture(0), root.path.str().str()));
  std::atomic<bool> done = false;
  std::vector<std::string> emitterErrors;
  std::vector<std::string> readerErrors;
  std::thread emitter([&] {
    for (int32_t increment = 1; increment <= 50; ++increment)
      if (const auto result = publishPackage(fixture(increment), root.path.str().str()); !result) emitterErrors ^= concat(result.errors);
    done = true;
  });
  std::thread reader([&] {
    do {
      const auto archive = loadPackage("foo", {root.path.str().str()});
      if (!archive) {
        readerErrors ^= concat(archive.errors);
        continue;
      }
      const auto selected = loadPackageSelection(*archive.value, "foo.bar.apply");
      if (!selected) {
        readerErrors ^= concat(selected.errors);
        continue;
      }
      const auto &metadata = archive.value->interface.metadata;
      if (metadata.size() != 1 || metadata.front().key != "increment") {
        readerErrors.emplace_back("loaded archive snapshot has invalid fixture metadata");
        continue;
      }
      int32_t increment = 0;
      const auto parsed =
          std::from_chars(metadata.front().value.data(), metadata.front().value.data() + metadata.front().value.size(), increment);
      if (parsed.ec != std::errc{} || parsed.ptr != metadata.front().value.data() + metadata.front().value.size()
          || *selected.value != fixture(increment))
        readerErrors.emplace_back("selected implementation does not belong to the loaded archive snapshot");
    } while (!done);
  });
  emitter.join();
  reader.join();
  CHECK(emitterErrors.empty());
  CHECK(readerErrors.empty());
}

TEST_CASE("package archive drops functions outside every implementation closure") {
  TemporaryDirectory root;
  const auto publicName = Sym({"bar", "large"});
  const auto publicDecl = FunctionDecl(publicName, {}, {}, {}, {}, {}, Type::Unit0(), FunctionAffinity::Host());
  const auto implementationDecl = publicDecl.withName(Sym({"implementation", "large"}));
  std::vector<Function> functions;
  functions.reserve(4097);
  functions.emplace_back(implementationDecl, std::vector<Stmt::Any>{}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(),
                         CallConvention::RegularCall(), publicName);
  functions ^= concat(iota(int{0}, 4096) | map([&](const int i) {
                        return Function(publicDecl.withName(Sym({"callee", std::to_string(i)})), std::vector<Stmt::Any>(),
                                        FunctionVisibility::Internal(), FunctionFpMode::Relaxed(), CallConvention::RegularCall());
                      })
                      | to_vector());
  const auto request = PackageLinkRequest(Interface(Sym({"large"}), {publicDecl}, {}),
                                          {PackageFragment("large", packageProgram(std::move(functions), {}))}, {}, false);
  const auto result = linkPackage(request, root.path.str().str());
  REQUIRE(result);
  const auto selected = loadPackageSelection(*result.value, "bar.large");
  REQUIRE(selected);
  CHECK(selected.value->program.functions.size() == 1);
  CHECK(selected.value->program.functions.front().decl.name == Sym({"implementation", "large"}));
}

TEST_CASE("package emission rejects incomplete implementations without replacing the emitted package") {
  TemporaryDirectory root;
  const auto current = fixture(1);
  REQUIRE(emitPackage(current, root.path.str().str()));

  auto incomplete = fixture(2);
  incomplete.program = packageProgram({}, {});
  const auto rejected = emitPackage(incomplete, root.path.str().str());
  REQUIRE_FALSE(rejected);
  CHECK(rejected.errors == std::vector<std::string>{"public declaration `foo.bar.apply` has no compatible implementation"});

  const auto loaded = loadPackage("foo", {root.path.str().str()});
  REQUIRE(loaded);
  const auto selected = loadPackageSelection(*loaded.value, "foo.bar.apply");
  REQUIRE(selected);
  CHECK(*selected.value == current);
}

TEST_CASE("package emission rejects unsafe identities") {
  TemporaryDirectory root;
  CHECK(safePathComponent("foo$bar"));
  auto unsafe = fixture(1);
  unsafe.interface = unsafe.interface.withName(Sym({""}));
  const auto unsafeResult = emitPackage(unsafe, root.path.str().str());
  REQUIRE_FALSE(unsafeResult);
  CHECK(unsafeResult.errors == std::vector<std::string>{"package identity contains an empty component"});

  auto reserved = fixture(1);
  reserved.interface = reserved.interface.withName(Sym({"CON"}));
  const auto reservedResult = emitPackage(reserved, root.path.str().str());
  REQUIRE_FALSE(reservedResult);
  CHECK(reservedResult.errors == std::vector<std::string>{"invalid package identity `CON`"});

  auto trailing = fixture(1);
  trailing.interface = trailing.interface.withName(Sym({"foo "}));
  const auto trailingResult = emitPackage(trailing, root.path.str().str());
  REQUIRE_FALSE(trailingResult);
  CHECK(trailingResult.errors == std::vector<std::string>{"invalid package identity `foo `"});

  auto dottedComponent = fixture(1);
  dottedComponent.interface = dottedComponent.interface.withName(Sym({"foo.bar"}));
  const auto dottedComponentResult = emitPackage(dottedComponent, root.path.str().str());
  REQUIRE_FALSE(dottedComponentResult);
  CHECK(dottedComponentResult.errors
        ^ exists([](const auto &error) { return error == "package identity contains `.` within a component"; }));
}

TEST_CASE("package archive decoding rejects ambiguous dotted symbol components") {
  TemporaryDirectory root;
  const auto interface = Interface(Sym({"foo.bar"}), {}, {});
  auto encoded = detail::encodeArchive(interface, {});
  REQUIRE(encoded);
  llvm::SmallString<128> path(root.path);
  llvm::sys::path::append(path, "ambiguous.polyast");
  REQUIRE(writeBytes(path, *encoded.value));
  const auto decoded = loadPackageFile(path.str().str());
  REQUIRE_FALSE(decoded);
  CHECK(decoded.errors == std::vector<std::string>{"package identity contains `.` within a component"});
}

TEST_CASE("package emission rejects invalid type-size constraints") {
  TemporaryDirectory root;
  auto invalid = fixture(1);
  const auto candidate = invalid.program.functions.front();
  invalid.program.functions.front() = candidate.withDecl(candidate.decl.withTpeVars({Type::Var("Missing", 4)}));
  const auto result = emitPackage(invalid, root.path.str().str());
  REQUIRE_FALSE(result);
  CHECK(result.errors ^ exists([](const auto &error) { return error ^ contains_slice("type variable `Missing` is not bound"); }));
  CHECK(result.errors ^ exists([](const auto &error) { return error ^ contains_slice("matches 0 public declarations"); }));
}

TEST_CASE("package emission rejects malformed complete struct binders and applications") {
  TemporaryDirectory root;
  const auto structName = Sym({"foo", "Box"});
  const auto applied = Type::Struct(structName, {Type::IntS32(), Type::Float32()}).widen();
  const auto malformed = StructDef(structName, {Type::Var("T", 4)}, {Named("value", Type::Var("T", 8))}, {}, false);
  const auto publicName = Sym({"foo", "bar", "struct"});
  const auto publicDecl =
      FunctionDecl(publicName, {}, {}, {Arg(Named("box", applied), {})}, {}, {}, Type::Unit0(), FunctionAffinity::Host());
  const auto implementationDecl = publicDecl.withName(Sym({"foo", "implementation", "struct"}));
  const auto implementation = Function(implementationDecl, {ret()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(),
                                       CallConvention::RegularCall(), publicName);
  const auto package = Package(Interface(Sym({"foo"}), {publicDecl}, {}), packageProgram({implementation}, {malformed}));

  const auto result = emitPackage(package, root.path.str().str());
  REQUIRE_FALSE(result);
  CHECK(result.errors ^ exists([](const auto &error) { return error ^ contains_slice("differs from its binder"); }));
  CHECK(result.errors ^ exists([](const auto &error) { return error ^ contains_slice("type-argument count differs"); }));
}

TEST_CASE("package emission rejects partial type-size constraints") {
  TemporaryDirectory root;
  const auto name = Sym({"foo", "bar", "transform"});
  const auto publicDecl = FunctionDecl(name, {Type::Var("T"), Type::Var("U")}, {},
                                       {Arg(Named("in", Type::Var("T")), {}), Arg(Named("out", Type::Var("U")), {})}, {}, {}, Type::Unit0(),
                                       FunctionAffinity::Host());
  const auto implementationDecl =
      FunctionDecl(Sym({"foo", "implementation", "transform"}), {Type::Var("Input", 4), Type::Var("Output")}, {},
                   {Arg(Named("in", Type::Var("Input", 4)), {}), Arg(Named("out", Type::Var("Output")), {})}, {}, {}, Type::Unit0(),
                   FunctionAffinity::Host());
  const auto implementation =
      Function(implementationDecl, {ret()}, FunctionVisibility::Exported(), FunctionFpMode::Relaxed(), CallConvention::RegularCall(), name);
  const auto package = Package(Interface(Sym({"foo"}), {publicDecl}, {}), packageProgram({implementation}, {}));

  const auto result = emitPackage(package, root.path.str().str());
  REQUIRE_FALSE(result);
  CHECK(result.errors
        == std::vector<std::string>{"implementation `foo.implementation.transform` type-size constraints must cover all type variables"});
}

TEST_CASE("package emission rejects an incomplete implementation closure") {
  TemporaryDirectory root;
  auto incomplete = fixture(1);
  const auto i32 = Type::IntS32().widen();
  const auto x = NamedBuilder(Named("x", i32));
  const auto implementation = incomplete.program.functions.front().withBody(
      {ret(Expr::Invoke(Type::FnRef(Sym({"foo", "implementation", "callee"})), {}, {}, {x}, i32).widen())});
  incomplete.program = packageProgram({implementation}, {});
  const auto result = emitPackage(incomplete, root.path.str().str());
  REQUIRE_FALSE(result);
  CHECK(result.errors == std::vector<std::string>{"implementation closure references absent function `foo.implementation.callee`"});
}

TEST_CASE("package emission deduplicates identical implementation callees") {
  TemporaryDirectory root;
  auto ambiguous = fixture(1);
  const auto i32 = Type::IntS32().widen();
  const auto x = NamedBuilder(Named("x", i32));
  const auto calleeName = Sym({"foo", "implementation", "callee"});
  const auto calleeDecl = FunctionDecl(calleeName, {}, {}, {Arg(Named("x", i32), {})}, {}, {}, i32, FunctionAffinity::Host());
  const auto callee =
      Function(calleeDecl, {ret(x)}, FunctionVisibility::Internal(), FunctionFpMode::Relaxed(), CallConvention::RegularCall());
  const auto implementation =
      ambiguous.program.functions.front().withBody({ret(Expr::Invoke(Type::FnRef(calleeName), {}, {}, {x}, i32).widen())});
  ambiguous.program = packageProgram({implementation, callee, callee}, {});
  const auto result = emitPackage(ambiguous, root.path.str().str());
  REQUIRE(result);
  const auto selected = loadPackageSelection(*result.value, "foo.bar.apply");
  REQUIRE(selected);
  CHECK(selected.value->program.functions.size() == 2);
}

TEST_CASE("package emission validates callee declarations") {
  TemporaryDirectory root;
  auto invalid = fixture(1);
  const auto i32 = Type::IntS32().widen();
  const auto calleeName = Sym({"foo", "implementation", "callee"});
  const auto calleeDecl =
      FunctionDecl(calleeName, {}, {}, {Arg(Named("x", Type::Var("Missing")), {})}, {}, {}, i32, FunctionAffinity::Host());
  const auto callee = Function(calleeDecl, {ret(Term::IntS32Const(0))}, FunctionVisibility::Internal(), FunctionFpMode::Relaxed(),
                               CallConvention::RegularCall());
  const auto x = NamedBuilder(Named("x", i32));
  const auto implementation =
      invalid.program.functions.front().withBody({ret(Expr::Invoke(Type::FnRef(calleeName), {}, {}, {x}, i32).widen())});
  invalid.program = packageProgram({implementation, callee}, {});
  const auto result = emitPackage(invalid, root.path.str().str());
  REQUIRE_FALSE(result);
  CHECK(result.errors ^ exists([](const auto &error) { return error ^ contains_slice("undeclared type variable `Missing`"); }));
}

TEST_CASE("package emission distinguishes structural symbols in implementation closure") {
  TemporaryDirectory root;
  auto incomplete = fixture(1);
  const auto i32 = Type::IntS32().widen();
  const auto presentName = Sym({"a.b"});
  const auto absentName = Sym({"a", "b"});
  const auto calleeDecl = FunctionDecl(presentName, {}, {}, {}, {}, {}, i32, FunctionAffinity::Host());
  const auto callee = Function(calleeDecl, {ret(Term::IntS32Const(0))}, FunctionVisibility::Internal(), FunctionFpMode::Relaxed(),
                               CallConvention::RegularCall());
  const auto implementation = incomplete.program.functions.front().withBody(
      {Stmt::Var(Named("present", i32), Expr::Invoke(Type::FnRef(presentName), {}, {}, {}, i32), false),
       Stmt::Var(Named("absent", i32), Expr::Invoke(Type::FnRef(absentName), {}, {}, {}, i32), false), ret(Term::IntS32Const(0))});
  incomplete.program = packageProgram({implementation, callee}, {});
  const auto result = emitPackage(incomplete, root.path.str().str());
  REQUIRE_FALSE(result);
  CHECK(result.errors == std::vector<std::string>{"implementation closure references absent function `a.b`"});
}

TEST_CASE("package emission rejects an incomplete struct closure") {
  TemporaryDirectory root;
  auto incomplete = fixture(1);
  const auto record = Type::Struct(Sym({"foo", "Record"}), {}).widen();
  const auto implementation = incomplete.program.functions.front();
  incomplete.program = packageProgram({implementation.withDecl(implementation.decl.withArgs({Arg(Named("record", record), {})}))}, {});
  const auto publicDecl = incomplete.program.functions.front().decl.withName(incomplete.interface.declarations.front().name);
  incomplete.interface = incomplete.interface.withDeclarations({publicDecl});
  const auto result = emitPackage(incomplete, root.path.str().str());
  REQUIRE_FALSE(result);
  CHECK(result.errors == std::vector<std::string>{"struct definition `foo.Record` is absent"});
}

TEST_CASE("package emission deduplicates identical struct definitions") {
  TemporaryDirectory root;
  auto ambiguous = fixture(1);
  const auto name = Sym({"foo", "Record"});
  const auto record = Type::Struct(name, {}).widen();
  const auto implementation = ambiguous.program.functions.front();
  const auto definition = StructDef(name, {}, {Named("value", Type::IntS32())}, {}, false);
  ambiguous.program =
      packageProgram({implementation.withDecl(implementation.decl.withArgs({Arg(Named("record", record), {})}))}, {definition, definition});
  const auto publicDecl = ambiguous.program.functions.front().decl.withName(ambiguous.interface.declarations.front().name);
  ambiguous.interface = ambiguous.interface.withDeclarations({publicDecl});
  const auto result = emitPackage(ambiguous, root.path.str().str());
  REQUIRE(result);
  const auto selected = loadPackageSelection(*result.value, polyregion::polyast::fqcn(publicDecl.name));
  REQUIRE(selected);
  CHECK(selected.value->program.defs.size() == 1);
}

TEST_CASE("package root search rejects missing and ambiguous packages") {
  TemporaryDirectory first;
  TemporaryDirectory second;
  const auto value = fixture(1);
  REQUIRE(emitPackage(value, first.path.str().str()));
  REQUIRE(emitPackage(value, second.path.str().str()));
  const std::vector<std::string> roots{first.path.str().str(), second.path.str().str()};

  const auto ambiguous = loadPackage("foo", roots);
  REQUIRE_FALSE(ambiguous);
  CHECK(ambiguous.errors == std::vector<std::string>{"library `foo` is ambiguous across 2 package roots"});

  const auto missing = loadPackage("missing", roots);
  REQUIRE_FALSE(missing);
  CHECK(missing.errors == std::vector<std::string>{"no package is available for library `missing`"});

  const auto noRoots = loadPackage("foo", {});
  REQUIRE_FALSE(noRoots);
  CHECK(noRoots.errors == std::vector<std::string>{"no package is available for library `foo`"});
}

TEST_CASE("package root search rejects a package whose identity differs from its directory") {
  TemporaryDirectory root;
  const auto encoded = detail::encodeArchive(Interface(Sym({"bar"}), {}, {}), {});
  REQUIRE(encoded);
  llvm::SmallString<128> directory(root.path);
  llvm::sys::path::append(directory, "foo");
  REQUIRE_FALSE(llvm::sys::fs::create_directory(directory));
  llvm::sys::path::append(directory, PackageName);
  REQUIRE(writeBytes(directory, *encoded.value));

  const auto result = loadPackage("foo", {root.path.str().str()});
  CHECK_FALSE(result);
  CHECK(result.errors == std::vector<std::string>{"package identity differs: expected `foo`, got `bar`"});
}

#ifndef _WIN32
TEST_CASE("package emission rejects a symbolic-link package directory") {
  TemporaryDirectory root;
  TemporaryDirectory external;
  llvm::SmallString<128> directory(root.path);
  llvm::sys::path::append(directory, "foo");
  REQUIRE_FALSE(llvm::sys::fs::create_link(external.path, directory));
  const auto value = fixture(1);
  const auto result = emitPackage(value, root.path.str().str());
  REQUIRE_FALSE(result);
  CHECK(result.errors == std::vector<std::string>{"package emission directory cannot be a symbolic link"});
}
#endif
