set(POLYAST_TARGETS PolyAST)
if (APPLE)
    list(APPEND POLYAST_TARGETS PolyAST-rtti)
endif ()

foreach (TARGET ${POLYAST_TARGETS})
    add_library(${TARGET} generated/polyast.cpp generated/polyast_codec.cpp generated/polyast_repr.cpp ast.cpp msgpack.hpp)
    target_include_directories(${TARGET} PUBLIC . generated)
    polyregion_apply_common_options(${TARGET})
    target_link_libraries(${TARGET}
            PRIVATE
            Aspartame::Aspartame
            fmt::fmt
            PUBLIC
            polycommon
            nlohmann_json::nlohmann_json)

    target_precompile_headers(${TARGET} PUBLIC
            generated/polyast.h
            generated/polyast_codec.h
            ast.h

            <optional>
            <unordered_map>
            <utility>
            <vector>
    )
endforeach ()
polyregion_strip_asan_on_darwin(PolyAST) # embedded in the dlopen'd plugins
if (APPLE)
    target_link_libraries(PolyAST-rtti PUBLIC polyregion-rtti)
else ()
    add_library(PolyAST-rtti ALIAS PolyAST)
endif ()
