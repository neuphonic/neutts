# ggml: ggml-org/ggml at one commit, unchanged, with our files for it on top.
#
# third_party/ggml is the git submodule (git submodule update --init); a tree without it, such as a source archive,
# downloads the same commit here. src/runtime/ggml has our files at their paths in ggml. One that ggml has too takes
# its place, and ggml's own stays beside it as <name>.upstream.<ext>, which ours includes; the others are new. The two
# are put together in <build>/ggml-src, and that is what is compiled: third_party/ggml is only read.

set(NEUTTS_GGML_COMMIT d9fe7bff3d2bf4d077e25c654486d02c321734aa)
set(NEUTTS_GGML_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml CACHE PATH "ggml's sources, at NEUTTS_GGML_COMMIT")

set(ggml_from ${NEUTTS_GGML_DIR})
if(NOT EXISTS ${ggml_from}/include/ggml.h)
    message(STATUS "third_party/ggml is empty (git submodule update --init fills it): downloading ggml")
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    FetchContent_Declare(neutts_ggml
        URL https://github.com/ggml-org/ggml/archive/${NEUTTS_GGML_COMMIT}.tar.gz
        URL_HASH SHA256=e75d2393c50ff10cdce96a0843d05b1ff85cde19376f0cd1a96c4bcf0545aab6
        SOURCE_SUBDIR not-built-from-here)
    FetchContent_MakeAvailable(neutts_ggml)
    set(ggml_from ${neutts_ggml_SOURCE_DIR})
elseif(EXISTS ${ggml_from}/.git)
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(COMMAND ${GIT_EXECUTABLE} -C ${ggml_from} rev-parse HEAD
            OUTPUT_VARIABLE at OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE failed)
        if(NOT failed AND NOT at STREQUAL NEUTTS_GGML_COMMIT)
            message(FATAL_ERROR "${ggml_from} is at ${at}, and src/runtime/ggml is for ${NEUTTS_GGML_COMMIT}: "
                "run git submodule update --init")
        endif()
    endif()
endif()

set(ggml_ours ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/ggml)
set(ggml_tree ${CMAKE_CURRENT_BINARY_DIR}/ggml-src)
file(GLOB_RECURSE ours RELATIVE ${ggml_ours} ${ggml_ours}/*)
file(GLOB theirs RELATIVE ${ggml_from} ${ggml_from}/CMakeLists.txt ${ggml_from}/ggml.pc.in ${ggml_from}/cmake/*
    ${ggml_from}/include/* ${ggml_from}/src/*.*)
file(GLOB_RECURSE cpu RELATIVE ${ggml_from} ${ggml_from}/src/ggml-cpu/*)   # the CPU backend, the only one used
set(written "")
foreach(f IN LISTS theirs cpu)
    set(to ${f})
    if(f IN_LIST ours)
        string(REGEX REPLACE "(\\.[^./]+)$" ".upstream\\1" to ${f})
    endif()
    configure_file(${ggml_from}/${f} ${ggml_tree}/${to} COPYONLY)   # writes only what changed
    list(APPEND written ${to})
endforeach()
foreach(f IN LISTS ours)
    if(NOT f MATCHES "/neurun/" AND NOT f IN_LIST theirs AND NOT f IN_LIST cpu)
        message(FATAL_ERROR "src/runtime/ggml/${f} is for a file that ${ggml_from} doesn't have: another version of ggml?")
    endif()
    configure_file(${ggml_ours}/${f} ${ggml_tree}/${f} COPYONLY)
    list(APPEND written ${f})
endforeach()
file(GLOB_RECURSE there RELATIVE ${ggml_tree} ${ggml_tree}/*)
list(REMOVE_ITEM there ${written})
if(there)   # from an earlier set of files
    list(TRANSFORM there PREPEND ${ggml_tree}/)
    file(REMOVE ${there})
endif()

# Last, so it wins over the source folder's: ggml's messages name its files without the build folder.
add_compile_options("${gnu}-ffile-prefix-map=${ggml_tree}/=third_party/ggml/"
                    "${gnu}-fmacro-prefix-map=${ggml_tree}/=third_party/ggml/")
add_subdirectory(${ggml_tree} ${CMAKE_CURRENT_BINARY_DIR}/third_party/ggml EXCLUDE_FROM_ALL)
