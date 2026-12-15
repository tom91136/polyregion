# polytest_discover_tests(<target> NAME_PREFIX <p>
#                         [DIST_BIN <name>] [SUITE <file>] [ENVIRONMENT <pairs>...]
#                         [PROFILE_DIR <dir>] [DEPENDS <deps>...] [TEST_FILES <files>])
function(polytest_discover_tests target)
    cmake_parse_arguments(ARG "" "NAME_PREFIX;DIST_BIN;SUITE;PROFILE_DIR" "TEST_FILES;ENVIRONMENT;DEPENDS" ${ARGN})
    if (NOT ARG_NAME_PREFIX)
        message(FATAL_ERROR "polytest_discover_tests: NAME_PREFIX required")
    endif ()

    set(_profile_key_dep "")
    if (ARG_PROFILE_DIR)
        file(GLOB _profile_files CONFIGURE_DEPENDS "${ARG_PROFILE_DIR}/*.env")
        set(_profile_key "${CMAKE_BINARY_DIR}/polytest-profile.key")
        if (NOT TARGET polytest-profile-key)
            add_custom_target(polytest-profile-key ALL
                    COMMAND ${CMAKE_COMMAND} "-DPROFILE_DIR=${ARG_PROFILE_DIR}" "-DOUT=${_profile_key}"
                            -P "${CMAKE_SOURCE_DIR}/cmake/polytest_profile_key.cmake"
                    BYPRODUCTS "${_profile_key}"
                    COMMENT "Resolving test profile key"
                    VERBATIM)
        endif ()
        set(_profile_key_dep "${_profile_key}")
    endif ()
    set(_stamp_dir "${CMAKE_CURRENT_BINARY_DIR}/polytest-discover")
    # An imported target's name (with ::) cannot name files or targets; a suite is keyed by its prefix.
    if (ARG_SUITE)
        set(_key "${ARG_NAME_PREFIX}")
    else ()
        set(_key "${target}")
    endif ()
    set(_ids_file "${_stamp_dir}/${_key}.ids")
    set(_tests_file "${_stamp_dir}/${_key}-tests.cmake")
    set(_dist_args "")
    set(_dist_outputs "")
    if (ARG_DIST_BIN)
        set(_dist_tests_file "${_stamp_dir}/${_key}-dist-tests.cmake")
        set(_dist_args
                --emit-dist-ctest "${_dist_tests_file}"
                --emit-dist-binary "\${CMAKE_CURRENT_LIST_DIR}/../bin/${ARG_DIST_BIN}${CMAKE_EXECUTABLE_SUFFIX}")
        if (ARG_TEST_FILES)
            list(APPEND _dist_args --emit-dist-subdir "test/${ARG_NAME_PREFIX}")
        endif ()
        set(_dist_outputs "${_dist_tests_file}")
    endif ()
    set(_env_args "")
    if (ARG_ENVIRONMENT)
        set(_env_args ${CMAKE_COMMAND} -E env ${ARG_ENVIRONMENT})
    endif ()
    set(_emit_env_args "")
    foreach (_env IN LISTS ARG_ENVIRONMENT)
        list(APPEND _emit_env_args --emit-env "${_env}")
    endforeach ()
    add_custom_command(
            OUTPUT "${_ids_file}" "${_tests_file}" ${_dist_outputs}
            COMMAND ${CMAKE_COMMAND} -E make_directory "${_stamp_dir}"
            COMMAND ${_env_args} $<TARGET_FILE:${target}> --list-ids > "${_ids_file}"
            COMMAND ${_env_args} $<TARGET_FILE:${target}>
                    --emit-ctest "${_tests_file}"
                    --emit-prefix "${ARG_NAME_PREFIX}"
                    --emit-binary "$<TARGET_FILE:${target}>"
                    ${_emit_env_args}
                    ${_dist_args}
            DEPENDS ${target} ${ARG_TEST_FILES} ${ARG_SUITE} ${ARG_DEPENDS} ${_profile_key_dep}
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
            COMMENT "Discovering ${target} tasks"
            VERBATIM)
    add_custom_target(${_key}-discover ALL DEPENDS "${_ids_file}" "${_tests_file}" ${_dist_outputs})
    if (ARG_PROFILE_DIR)
        add_dependencies(${_key}-discover polytest-profile-key)
    endif ()

    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${_tests_file}")

    if (ARG_DIST_BIN)
        install(FILES "${_ids_file}" DESTINATION test-meta RENAME "${ARG_DIST_BIN}.ids" OPTIONAL)
    endif ()
    if (_dist_outputs)
        install(FILES "${_dist_tests_file}" DESTINATION "${target}" RENAME CTestTestfile.cmake
                COMPONENT test-dist EXCLUDE_FROM_ALL OPTIONAL)
        set_property(GLOBAL APPEND_STRING PROPERTY POLYREGION_TEST_DIST_ENTRIES
                "subdirs(\"${target}\")\n")
        set_property(GLOBAL APPEND PROPERTY POLYREGION_TEST_DISCOVER_TARGETS "${_key}-discover")
    endif ()
endfunction()
