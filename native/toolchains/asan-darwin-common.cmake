# Shared body of the darwin-clang-*-asan toolchains. The including file sets
# POLYREGION_ASAN_ARCH (dist and target architecture) and POLYREGION_ASAN_TOOLCHAIN_FILE
# to its own path.

set(CMAKE_SYSTEM_NAME Darwin)
set(CMAKE_SYSTEM_PROCESSOR ${POLYREGION_ASAN_ARCH})
set(CMAKE_OSX_ARCHITECTURES ${CMAKE_SYSTEM_PROCESSOR})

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

set(CMAKE_C_COMPILER_TARGET ${CMAKE_SYSTEM_PROCESSOR}-apple-darwin)
set(CMAKE_ASM_COMPILER_TARGET ${CMAKE_SYSTEM_PROCESSOR}-apple-darwin)
set(CMAKE_CXX_COMPILER_TARGET ${CMAKE_SYSTEM_PROCESSOR}-apple-darwin)

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)


if (POLYREGION_ASAN_ARCH STREQUAL "arm64")
    set(VCPKG_TARGET_ARCHITECTURE arm64)
else ()
    set(VCPKG_TARGET_ARCHITECTURE x64)
endif ()
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE static)
set(VCPKG_BUILD_TYPE release)
set(VCPKG_CMAKE_SYSTEM_NAME Darwin)
set(VCPKG_OSX_ARCHITECTURES ${CMAKE_SYSTEM_PROCESSOR})
set(VCPKG_MAKE_BUILD_TRIPLET "--host=${CMAKE_SYSTEM_PROCESSOR}-apple-darwin")
set(VCPKG_CHAINLOAD_TOOLCHAIN_FILE "${POLYREGION_ASAN_TOOLCHAIN_FILE}")
if (DEFINED ENV{CMAKE_SYSROOT})
    set(CMAKE_SYSROOT "$ENV{CMAKE_SYSROOT}")
endif ()

set(_SAN_BASE "-fsanitize=address,undefined -fno-sanitize=vptr")
set(_SAN_FLAGS "${_SAN_BASE} -fno-omit-frame-pointer -g")
set(_SAN_LINK_FLAGS "${_SAN_BASE} -frtlib-add-rpath")
add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-mllvm;-asan-globals=0>")
set(CMAKE_C_FLAGS_INIT "${CMAKE_C_FLAGS_INIT} ${_SAN_FLAGS}")
# XXX the bundled libc++ headers outpace the system libc++.dylib the link resolves against
execute_process(COMMAND xcrun --sdk macosx --show-sdk-path
        OUTPUT_VARIABLE _POLYREGION_MACOS_SDK OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(CMAKE_CXX_FLAGS_INIT "${CMAKE_CXX_FLAGS_INIT} ${_SAN_FLAGS} -stdlib++-isystem ${_POLYREGION_MACOS_SDK}/usr/include/c++/v1")
set(CMAKE_ASM_FLAGS_INIT "${CMAKE_ASM_FLAGS_INIT} ${_SAN_FLAGS}")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${_SAN_LINK_FLAGS}")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "${_SAN_LINK_FLAGS}")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${_SAN_LINK_FLAGS}")
