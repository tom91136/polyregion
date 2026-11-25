add_library(polyrt-obj OBJECT jit_policy.hpp skip_reasons.hpp)
target_sources(polyrt-obj
        PRIVATE polyrt.cpp
        PUBLIC FILE_SET HEADERS
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
        FILES
        include/polyrt/rt.h
        include/polyrt/mem.hpp
        include/polyrt/page_guard.hpp
        include/polyrt/sma_runtime.hpp
)
target_link_libraries(polyrt-obj PUBLIC polyinvoke-obj polyreflect-rt Aspartame::Aspartame)
polyregion_apply_common_options(polyrt-obj)
target_include_directories(polyrt-obj PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if (APPLE)
    target_compile_options(polyrt-obj PRIVATE -frtti)
    target_link_options(polyrt-obj PRIVATE LINKER:-undefined,dynamic_lookup,-flat_namespace)
endif ()


add_executable(polyrt-tests test/memory.cpp test/device_heap.cpp test/page_guard.cpp test/package_service.cpp test/package_emit.cpp test/select.cpp test/context.cpp)
target_include_directories(polyrt-tests PRIVATE .. ${CMAKE_SOURCE_DIR}/polyinvoke/test)
target_link_libraries(polyrt-tests PRIVATE polyrt-obj polyinvoke-obj polyfront-options polyfront-polyc-client Catch2::Catch2WithMain
                                           Aspartame::Aspartame)
polyregion_apply_common_options(polyrt-tests)
if (APPLE)
    target_link_options(polyrt-tests PRIVATE LINKER:-undefined,dynamic_lookup,-flat_namespace)
endif ()
if (POLYREGION_HAS_FLANG)
    target_sources(polyrt-tests PRIVATE ${CMAKE_SOURCE_DIR}/../polydco/polydco.cpp)
    target_include_directories(polyrt-tests PRIVATE ${CMAKE_SOURCE_DIR}/..)
    target_compile_definitions(polyrt-tests PRIVATE POLYRT_TESTS_POLYDCO)
endif ()

if (WIN32)
    add_custom_command(TARGET polyrt-tests POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_RUNTIME_DLLS:polyrt-tests>" "$<TARGET_FILE_DIR:polyrt-tests>"
            COMMAND_EXPAND_LISTS)
endif ()

add_test(NAME polyrt-tests COMMAND polyrt-tests)
polyregion_test_dist_record(NAME polyrt-tests COMMAND :bin:polyrt-tests)
