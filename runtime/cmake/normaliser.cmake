# The text front-end: written-out numbers, dates and symbols for each language, and the Chinese G2P.
# Its data (acronym lists, zh_g2p.bin) is read at run time from the folder neutts_options.data_dir names;
# the build puts a copy in <build>/neutts-data.

set(N ${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/text)

# ICU: by default built here from its sources, with only the data the front-end uses (cmake/icu).
# -DNORMALISER_ICU_PREFIX=<dir> names one that src/runtime/text/icu/build_icu.sh built, -DNEUTTS_ICU=OFF uses the
# system's (-DICU_ROOT=<dir> to point at one).
option(NEUTTS_ICU "Build ICU from its sources" ON)
if(NEUTTS_ICU AND NOT NORMALISER_ICU_PREFIX AND NOT ICU_ROOT AND NOT TARGET ICU::uc)
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/icu ${CMAKE_CURRENT_BINARY_DIR}/icu)
endif()
include(${N}/cmake/icu.cmake)
set(NEUTTS_DATA_OUT ${CMAKE_BINARY_DIR}/neutts-data)

function(neutts_normaliser_target name)
    add_library(${name} STATIC ${ARGN})
    target_include_directories(${name} PUBLIC ${N}/include ${N}/src)
    target_compile_definitions(${name} PRIVATE
        "NORMALISER_RESOURCES_DIR=neutts_data_dir()" "NORMALISER_ZH_G2P_DATA_DIR=neutts_data_dir()"
        "NORMALISER_OPENJTALK_DICT_DIR=neutts_japanese_dir()")
    if(MSVC)
        target_compile_options(${name} PRIVATE "/FI${CMAKE_CURRENT_SOURCE_DIR}/src/data_dir.h" /utf-8 /EHsc)
    else()
        target_compile_options(${name} PRIVATE "SHELL:-include \"${CMAKE_CURRENT_SOURCE_DIR}/src/data_dir.h\"")
    endif()
    target_link_libraries(${name} PUBLIC ICU::uc ICU::i18n ICU::data)
    set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 20)
endfunction()

neutts_normaliser_target(neutts_norm_base
    ${N}/src/base/IcuRegex.cpp ${N}/src/base/normalise.cpp ${N}/src/base/resources/utils.cpp
    ${N}/src/base/resources/number_words_de.cpp ${N}/src/base/resources/number_words_en.cpp
    ${N}/src/base/resources/number_words_es.cpp ${N}/src/base/resources/number_words_it.cpp
    ${N}/src/base/resources/number_words_pt.cpp
    ${N}/src/base/resources/icu_number.cpp
    ${N}/src/base/py_unicode.cpp ${N}/src/base/py_unicode_data.cpp ${N}/src/base/py_regex_ignorecase.cpp
    ${N}/src/base/py_regex_first.cpp ${N}/src/base/py_regex_sets.cpp ${N}/src/base/py_ignorecase_data.cpp)

neutts_normaliser_target(neutts_norm_num2words ${N}/src/num2words/num2words.cpp)

neutts_normaliser_target(neutts_norm_frontend
    ${N}/src/frontend/frontend_for.cpp ${N}/src/frontend/ar_frontend.cpp ${N}/src/frontend/sr_frontend.cpp
    ${N}/src/frontend/py_unicode.cpp)

neutts_normaliser_target(neutts_norm_light ${N}/src/base/light.cpp ${N}/src/light/registry.cpp
    ${N}/src/italian/normalise.cpp)
target_link_libraries(neutts_norm_light PUBLIC neutts_norm_base neutts_norm_num2words PRIVATE neutts_norm_frontend)

set(NEUTTS_LANGS english french german spanish portuguese korean)
foreach(lang IN LISTS NEUTTS_LANGS)
    file(GLOB srcs ${N}/src/${lang}/resources/*.cpp)
    neutts_normaliser_target(neutts_norm_${lang} ${srcs} ${N}/src/${lang}/normalise.cpp)
    target_link_libraries(neutts_norm_${lang} PUBLIC neutts_norm_base)
endforeach()

add_library(neutts_normaliser INTERFACE)
target_link_libraries(neutts_normaliser INTERFACE neutts_norm_base neutts_norm_light neutts_norm_frontend)
foreach(lang IN LISTS NEUTTS_LANGS)
    target_link_libraries(neutts_normaliser INTERFACE neutts_norm_${lang})
endforeach()

file(MAKE_DIRECTORY ${NEUTTS_DATA_OUT})
foreach(dir base ${NEUTTS_LANGS})
    file(COPY ${N}/resources/${dir} DESTINATION ${NEUTTS_DATA_OUT})
endforeach()

if(NEUTTS_CHINESE)
    target_sources(neutts_norm_frontend PRIVATE ${N}/src/frontend/zh_frontend.cpp ${N}/src/frontend/zh_g2p.cpp)
    target_compile_definitions(neutts_norm_frontend PRIVATE NORMALISER_HAVE_ZH_FRONTEND)
    file(GLOB srcs ${N}/src/chinese/resources/*.cpp)
    neutts_normaliser_target(neutts_norm_chinese ${srcs} ${N}/src/chinese/normalise.cpp ${N}/src/chinese/frontend.cpp)
    target_link_libraries(neutts_norm_chinese PUBLIC neutts_norm_base PRIVATE neutts_norm_frontend)
    target_link_libraries(neutts_normaliser INTERFACE neutts_norm_chinese)
    if(NOT EXISTS ${NEUTTS_DATA_OUT}/zh_g2p.bin)
        file(ARCHIVE_EXTRACT INPUT ${N}/resources/zh_g2p/zh_g2p.bin.xz DESTINATION ${NEUTTS_DATA_OUT})
    endif()
endif()

if(NEUTTS_JAPANESE)
    include(${CMAKE_CURRENT_LIST_DIR}/openjtalk.cmake)
    target_sources(neutts_norm_frontend PRIVATE ${N}/src/frontend/ja_frontend.cpp)
    target_compile_definitions(neutts_norm_frontend PRIVATE NORMALISER_HAVE_JA_FRONTEND)
    target_link_libraries(neutts_norm_frontend PRIVATE neutts_openjtalk)
    neutts_normaliser_target(neutts_norm_japanese ${N}/src/japanese/normalise.cpp ${N}/src/japanese/frontend.cpp)
    target_link_libraries(neutts_norm_japanese PUBLIC neutts_norm_base PRIVATE neutts_norm_frontend)
    target_link_libraries(neutts_normaliser INTERFACE neutts_norm_japanese)
endif()
