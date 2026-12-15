add_subdirectory(rt)

set(POLYFRONT_VARIANTS "")
if (APPLE)
    set(POLYFRONT_VARIANTS -rtti)
endif ()

foreach (SUFFIX "" ${POLYFRONT_VARIANTS})
    add_library(polyfront-options${SUFFIX} INTERFACE)
    target_link_libraries(polyfront-options${SUFFIX} INTERFACE Aspartame PolyAST${SUFFIX} polycommon LLVMSupport zstd::libzstd_static)
    if (POLYREGION_LLVM_DYLIB)
        target_compile_definitions(polyfront-options${SUFFIX} INTERFACE POLYREGION_JIT_LLVM_DYLIB=1)
    endif ()
    if (POLYREGION_ASAN)
        # Static JIT archives inherit the instrumented native build. Let the frontend add the
        # matching sanitizer runtimes when it links those archives into user executables.
        target_compile_definitions(polyfront-options${SUFFIX} INTERFACE POLYREGION_ASAN_BUILD=1)
    endif ()
    target_sources(polyfront-options${SUFFIX}
            PRIVATE
            PUBLIC FILE_SET HEADERS
            TYPE HEADERS
            BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
            FILES
            polyfront/image_manifest.hpp
            polyfront/options.hpp
            polyfront/options_backend.hpp
            polyfront/options_frontend.hpp
    )

    add_library(polyfront-polyc-client${SUFFIX} STATIC polyc_client.cpp)
    target_link_libraries(polyfront-polyc-client${SUFFIX}
            PUBLIC PolyAST${SUFFIX} polycommon
            PRIVATE fmt::fmt LLVMSupport)
    target_include_directories(polyfront-polyc-client${SUFFIX} SYSTEM PUBLIC ${LLVM_INCLUDE_DIRS})
    target_include_directories(polyfront-polyc-client${SUFFIX} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_definitions(polyfront-polyc-client${SUFFIX} PRIVATE POLYC_DEV_EXECUTABLE="$<TARGET_FILE:polyc-bin>")
    polyregion_apply_common_options(polyfront-polyc-client${SUFFIX})
endforeach ()
polyregion_strip_asan_on_darwin(polyfront-polyc-client) # embedded in the dlopen'd frontend plugins
if (APPLE)
    target_link_libraries(polyfront-polyc-client-rtti PUBLIC polyregion-rtti)
else ()
    add_library(polyfront-options-rtti ALIAS polyfront-options)
    add_library(polyfront-polyc-client-rtti ALIAS polyfront-polyc-client)
endif ()

add_library(polypackage-stale-service MODULE rt/test/package_service_stale.cpp)
target_include_directories(polypackage-stale-service PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../common/generated)
target_compile_definitions(polypackage-stale-service PRIVATE POLYPACKAGE_BUILD)
polyregion_apply_common_options(polypackage-stale-service)

add_library(polypackage-empty-service MODULE rt/test/package_service_empty.cpp)
target_include_directories(polypackage-empty-service PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../common/generated)
target_compile_definitions(polypackage-empty-service PRIVATE POLYPACKAGE_BUILD)
polyregion_apply_common_options(polypackage-empty-service)

if (APPLE)
    set_target_properties(polypackage-stale-service polypackage-empty-service PROPERTIES SUFFIX ".dylib")
endif ()

add_executable(polypackage-service-client rt/test/package_service_client.cpp)
target_link_libraries(polypackage-service-client PRIVATE polyfront-polyc-client-rtti polycommon)
polyregion_apply_common_options(polypackage-service-client)

add_test(
        NAME polypackage-service-stale
        COMMAND ${CMAKE_COMMAND} -E env
        "POLYPASS_PLUGINS=$<TARGET_FILE:polypackage-stale-service>"
        $<TARGET_FILE:polypackage-service-client> "PolyPackage ABI mismatch")
add_test(
        NAME polypackage-service-ambiguous
        COMMAND ${CMAKE_COMMAND} -E env
        "POLYPASS_PLUGINS=$<TARGET_FILE:polypackage-stale-service>"
        $<TARGET_FILE:polypackage-service-client> --duplicate "expected one package-service plugin")
add_test(
        NAME polypackage-service-empty-success
        COMMAND ${CMAKE_COMMAND} -E env
        "POLYPASS_PLUGINS=$<TARGET_FILE:polypackage-empty-service>"
        $<TARGET_FILE:polypackage-service-client> "empty successful result")

add_dependencies(polyrt-tests polyc-bin polypackage-service-client polypackage-stale-service polypackage-empty-service)
target_compile_definitions(polyrt-tests PRIVATE POLYC_TEST_EXECUTABLE="$<TARGET_FILE:polyc-bin>")
