add_library(polytest INTERFACE)
target_sources(polytest
        INTERFACE FILE_SET HEADERS
        TYPE HEADERS
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}
        FILES
        polytest/ctest_emit.hpp
        polytest/profile.hpp
        polytest/lit.hpp
        polytest/pch.hpp
        polytest/skip_proof.hpp
        polytest/skip_report.hpp
        polytest/driver.hpp
        polytest/test_case.hpp
        polytest/test_runner.hpp)
target_link_libraries(polytest INTERFACE Aspartame::Aspartame polycommon LLVMSupport fmt::fmt Catch2::Catch2)
target_include_directories(polytest INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/../polyinvoke/include)
target_include_directories(polytest INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(polytest SYSTEM INTERFACE ${LLVM_INCLUDE_DIRS})

add_executable(polytest-tests test/ctest_emit.cpp test/driver.cpp test/profile.cpp test/skip_report.cpp test/skip_needs.cpp)
target_include_directories(polytest-tests PRIVATE ${fire_SOURCE_DIR})
target_link_libraries(polytest-tests PRIVATE polytest Catch2::Catch2WithMain)
polyregion_apply_common_options(polytest-tests)
target_link_libraries(polytest-tests PRIVATE polyregion-rtti)
add_test(NAME polytest-tests COMMAND polytest-tests)

add_executable(polytest-bin main.cpp)
set_target_properties(polytest-bin PROPERTIES OUTPUT_NAME polytest)
target_include_directories(polytest-bin PRIVATE ${fire_SOURCE_DIR})
target_link_libraries(polytest-bin PRIVATE polytest)
polyregion_apply_common_options(polytest-bin)
target_link_libraries(polytest-bin PRIVATE polyregion-rtti)
install(TARGETS polytest-bin RUNTIME DESTINATION bin COMPONENT polyregion-toolchain)
