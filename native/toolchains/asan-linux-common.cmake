# Shared body of the linux-clang-*-asan toolchains. The including file sets
# POLYREGION_ASAN_ARCH (dist architecture), POLYREGION_ASAN_CFLAGS and
# POLYREGION_ASAN_VCPKG_BUILD_TYPE, and POLYREGION_ASAN_TOOLCHAIN_FILE to its own path.
#
# XXX Enable CMAKE_SYSTEM_NAME only if cross compiling - flang-rt (LLVM 21.1.5) is not yet a
# cross compiler so enabling that will fail. The compiler target is set unconditionally so
# clang finds the multiarch sysroot paths (usr/lib/<triple>/Scrt1.o etc.).
#set(CMAKE_SYSTEM_NAME Linux)
#set(CMAKE_SYSTEM_PROCESSOR ...)
set(CMAKE_C_COMPILER_TARGET ${POLYREGION_ASAN_ARCH}-linux-gnu)
set(CMAKE_CXX_COMPILER_TARGET ${POLYREGION_ASAN_ARCH}-linux-gnu)
set(CMAKE_ASM_COMPILER_TARGET ${POLYREGION_ASAN_ARCH}-linux-gnu)

# XXX Use the project's bundled clang dist so the asan runtime matches what we shipped.
# Run `cmake -P build.cmake -DACTION=DIST` first to populate the dist dir.
set(_POLYREGION_BUILT_CLANG_DIR "${CMAKE_CURRENT_LIST_DIR}/../out/polyregion-Release-${POLYREGION_ASAN_ARCH}-dylib-dist/bin")
if (NOT EXISTS "${_POLYREGION_BUILT_CLANG_DIR}/clang")
    message(FATAL_ERROR "asan toolchain expects a built polyregion clang at ${_POLYREGION_BUILT_CLANG_DIR}; build the dylib dist first")
endif ()
set(CMAKE_C_COMPILER "${_POLYREGION_BUILT_CLANG_DIR}/clang")
set(CMAKE_ASM_COMPILER "${_POLYREGION_BUILT_CLANG_DIR}/clang")
set(CMAKE_CXX_COMPILER "${_POLYREGION_BUILT_CLANG_DIR}/clang++")

find_program(CCACHE_PROGRAM ccache)
if (CCACHE_PROGRAM)
    set(CMAKE_C_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
    set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
    set(CMAKE_ASM_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
endif ()

set(CMAKE_C_FLAGS_INIT "${POLYREGION_ASAN_CFLAGS}")
set(CMAKE_CXX_FLAGS_INIT "${POLYREGION_ASAN_CFLAGS}")
set(CMAKE_ASM_FLAGS_INIT "${POLYREGION_ASAN_CFLAGS}")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include("${CMAKE_CURRENT_LIST_DIR}/../cmake/sysroot_gcc_dir.cmake")
if (POLYREGION_SYSROOT_GCC_INSTALL_DIR)
    string(APPEND CMAKE_C_FLAGS_INIT   " --gcc-install-dir=${POLYREGION_SYSROOT_GCC_INSTALL_DIR}")
    string(APPEND CMAKE_CXX_FLAGS_INIT " --gcc-install-dir=${POLYREGION_SYSROOT_GCC_INSTALL_DIR}")
    string(APPEND CMAKE_ASM_FLAGS_INIT " --gcc-install-dir=${POLYREGION_SYSROOT_GCC_INSTALL_DIR}")
endif ()

set(CMAKE_SHARED_LINKER_FLAGS -fuse-ld=lld)
set(CMAKE_MODULE_LINKER_FLAGS -fuse-ld=lld)
set(CMAKE_EXE_LINKER_FLAGS -fuse-ld=lld)

# XXX the dist's own ld.lld is built without zlib (the AL8 sysroot has no zlib-devel) so it
# cannot read the dist's -gz compressed archives; link with the system lld instead.
# Plain set shadows the -DUSE_LINKER=lld cache entry build.cmake passes.
find_program(_SYSTEM_LLD ld.lld REQUIRED)
set(USE_LINKER "${_SYSTEM_LLD}")

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
# ONLY restricts find_* to the sysroot: correct when cross-building, but with no sysroot ONLY
# resolves to "nowhere" and find_package(ZLIB) etc. fails. Setting CMAKE_SYSROOT=/ as a workaround
# also strips the leading `/` from absolute rpath entries (CMake's sysroot relative-path logic),
# which then breaks the linker runpath that points at libLLVM.so at runtime.
if (DEFINED ENV{CMAKE_SYSROOT} OR CMAKE_SYSROOT)
    set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
    set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
    set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
else ()
    set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY BOTH)
    set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE BOTH)
    set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE BOTH)
endif ()


if (POLYREGION_ASAN_ARCH STREQUAL "aarch64")
    set(VCPKG_TARGET_ARCHITECTURE arm64)
else ()
    set(VCPKG_TARGET_ARCHITECTURE x64)
endif ()
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE static)
set(VCPKG_BUILD_TYPE ${POLYREGION_ASAN_VCPKG_BUILD_TYPE})
set(VCPKG_CMAKE_SYSTEM_NAME Linux)
set(VCPKG_MAKE_BUILD_TRIPLET "--host=${POLYREGION_ASAN_ARCH}-linux-gnu")
set(VCPKG_ENV_PASSTHROUGH CMAKE_SYSROOT)
set(VCPKG_CHAINLOAD_TOOLCHAIN_FILE "${POLYREGION_ASAN_TOOLCHAIN_FILE}")
if (DEFINED ENV{CMAKE_SYSROOT})
    set(CMAKE_SYSROOT "$ENV{CMAKE_SYSROOT}")
endif ()

# ASan+UBSan for offload-runtime debugging; vptr needs RTTI (project builds -fno-rtti) and
# -shared-libsan keeps one dynamic runtime so uninstrumented hosts can LD_PRELOAD it
set(_SAN_BASE "-fsanitize=address,undefined -fno-sanitize=vptr")
set(_SAN_FLAGS "${_SAN_BASE} -fno-omit-frame-pointer -g -Wno-deprecated-declarations")
set(_SAN_LINK_FLAGS "${_SAN_BASE} -shared-libsan -frtlib-add-rpath")
set(CMAKE_C_FLAGS_INIT "${CMAKE_C_FLAGS_INIT} ${_SAN_FLAGS}")
set(CMAKE_CXX_FLAGS_INIT "${CMAKE_CXX_FLAGS_INIT} ${_SAN_FLAGS}")
set(CMAKE_ASM_FLAGS_INIT "${CMAKE_ASM_FLAGS_INIT} ${_SAN_FLAGS}")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${_SAN_LINK_FLAGS}")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "${_SAN_LINK_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${_SAN_LINK_FLAGS}")
