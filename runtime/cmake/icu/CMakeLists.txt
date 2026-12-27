# ICU 78.3 from its own sources, with any compiler CMake finds: the static libraries ICU::uc, ICU::i18n and ICU::data.
# The data is the 20 items of ICU's own that the text front-end reads (data.lst: 0.8 MB of 33), taken out with ICU's
# icupkg, which is built here too and runs on the machine that builds. To build for a machine whose programs this one
# can't run, use src/runtime/text/icu/build_icu.sh and NORMALISER_ICU_PREFIX.
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(neutts_icu
    URL https://github.com/unicode-org/icu/releases/download/release-78.3/icu4c-78.3-sources.tgz
    URL_HASH SHA256=3a2e7a47604ba702f345878308e6fefeca612ee895cf4a5f222e7955fabfe0c0)
FetchContent_MakeAvailable(neutts_icu)
set(src ${neutts_icu_SOURCE_DIR}/source)

find_package(Threads REQUIRED)
foreach(part common i18n)
    file(STRINGS ${src}/${part}/sources.txt files)
    list(TRANSFORM files PREPEND ${src}/${part}/)
    add_library(neutts_icu_${part} STATIC EXCLUDE_FROM_ALL ${files})
    target_include_directories(neutts_icu_${part} PUBLIC ${src}/${part})
    target_compile_definitions(neutts_icu_${part} PUBLIC U_STATIC_IMPLEMENTATION PRIVATE U_ATTRIBUTE_DEPRECATED=)
    set_target_properties(neutts_icu_${part} PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 17)
    if(MSVC)
        target_compile_options(neutts_icu_${part} PRIVATE /utf-8 /GR /EHsc /Gy /w)
    else()
        target_compile_options(neutts_icu_${part} PRIVATE -ffunction-sections -fdata-sections -w)
    endif()
endforeach()
target_compile_definitions(neutts_icu_common PRIVATE U_COMMON_IMPLEMENTATION)
target_compile_definitions(neutts_icu_i18n PRIVATE U_I18N_IMPLEMENTATION)
if(WIN32)
    target_compile_definitions(neutts_icu_common PRIVATE U_PLATFORM_USES_ONLY_WIN32_API=1)
endif()

# icupkg, with ICU's empty stand-in for the data
file(STRINGS ${src}/tools/toolutil/sources.txt files)
list(TRANSFORM files PREPEND ${src}/tools/toolutil/)
add_executable(neutts_icupkg EXCLUDE_FROM_ALL ${src}/tools/icupkg/icupkg.cpp ${files} ${src}/stubdata/stubdata.cpp)
target_include_directories(neutts_icupkg PRIVATE ${src}/tools/toolutil)
target_compile_definitions(neutts_icupkg PRIVATE U_TOOLUTIL_IMPLEMENTATION U_ATTRIBUTE_DEPRECATED=)
target_compile_options(neutts_icupkg PRIVATE $<IF:$<BOOL:${MSVC}>,/utf-8,-w>)
set_target_properties(neutts_icupkg PROPERTIES CXX_STANDARD 17)
target_link_libraries(neutts_icupkg PRIVATE neutts_icu_i18n neutts_icu_common Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
    target_link_libraries(neutts_icupkg PRIVATE advapi32)
endif()

set(NEUTTS_ICU_DATA ${CMAKE_CURRENT_BINARY_DIR}/icudt78l.dat)
set(items ${CMAKE_CURRENT_BINARY_DIR}/items)
file(MAKE_DIRECTORY ${items})
add_custom_command(OUTPUT ${NEUTTS_ICU_DATA}
    COMMAND neutts_icupkg -x ${CMAKE_CURRENT_SOURCE_DIR}/data.lst -d ${items} ${src}/data/in/icudt78l.dat
    COMMAND neutts_icupkg -tl -a ${CMAKE_CURRENT_SOURCE_DIR}/data.lst -s ${items} new ${NEUTTS_ICU_DATA}
    DEPENDS neutts_icupkg data.lst VERBATIM)
add_custom_target(neutts_icu_dat DEPENDS ${NEUTTS_ICU_DATA})
configure_file(data.c.in ${CMAKE_CURRENT_BINARY_DIR}/data.c @ONLY)
add_library(neutts_icu_data STATIC EXCLUDE_FROM_ALL ${CMAKE_CURRENT_BINARY_DIR}/data.c)
set_source_files_properties(${CMAKE_CURRENT_BINARY_DIR}/data.c PROPERTIES OBJECT_DEPENDS ${NEUTTS_ICU_DATA})
set_target_properties(neutts_icu_data PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_dependencies(neutts_icu_data neutts_icu_dat)

target_link_libraries(neutts_icu_i18n PUBLIC neutts_icu_common)
add_library(neutts_icu_uc INTERFACE)   # the library with its data, which icupkg is built without
target_link_libraries(neutts_icu_uc INTERFACE neutts_icu_common neutts_icu_data Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
    target_link_libraries(neutts_icu_uc INTERFACE advapi32)
endif()
add_library(neutts_icu_in INTERFACE)
target_link_libraries(neutts_icu_in INTERFACE neutts_icu_i18n neutts_icu_uc)
add_library(ICU::uc ALIAS neutts_icu_uc)
add_library(ICU::i18n ALIAS neutts_icu_in)
add_library(ICU::data ALIAS neutts_icu_data)
