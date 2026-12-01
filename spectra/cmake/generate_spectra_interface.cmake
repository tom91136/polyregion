cmake_minimum_required(VERSION 3.23)

foreach(required SDK SPECTRA_DIR SBTX DIGEST_FILE OUTPUTS)
  if(NOT DEFINED ${required} OR NOT ${required})
    message(FATAL_ERROR "${required} is required")
  endif()
endforeach()

file(GLOB_RECURSE _sdk LIST_DIRECTORIES false "${SDK}/*")
file(GLOB_RECURSE _sources LIST_DIRECTORIES false "${SPECTRA_DIR}/src/main/scala/*.scala")
list(APPEND _sources
     "${SPECTRA_DIR}/build.sbt"
     "${SPECTRA_DIR}/project/build.properties"
     "${SPECTRA_DIR}/project/plugins.sbt")
list(SORT _sdk)
list(SORT _sources)

set(_manifest "")
foreach(_file IN LISTS _sdk _sources)
  file(SHA256 "${_file}" _hash)
  string(APPEND _manifest "${_file} ${_hash}\n")
endforeach()
string(SHA256 _digest "${_manifest}")

set(_recorded "")
if(EXISTS "${DIGEST_FILE}")
  file(READ "${DIGEST_FILE}" _recorded)
endif()
set(_missing FALSE)
foreach(_output IN LISTS OUTPUTS)
  if(NOT EXISTS "${_output}")
    set(_missing TRUE)
  endif()
endforeach()
if(_digest STREQUAL _recorded AND NOT _missing)
  return()
endif()

message(STATUS "Regenerating the Spectra interface package")
execute_process(
  COMMAND ${CMAKE_COMMAND} -E env ${ENV} bash "${SBTX}" -no-colors -batch
          -J-Dsbt.server.autostart=false "-Dpolyregion.maven=${SDK}" genSpectraInterface
  WORKING_DIRECTORY "${SPECTRA_DIR}"
  RESULT_VARIABLE _result)
if(NOT _result EQUAL 0)
  message(FATAL_ERROR "genSpectraInterface failed with exit code ${_result}")
endif()
file(WRITE "${DIGEST_FILE}" "${_digest}")
