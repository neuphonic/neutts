# ICU for the normaliser: defines ICU::uc, ICU::i18n and ICU::data. Include it
# before anything links them. normaliser-cpp's own build includes it, and so
# can a package that bundles the normaliser's sources.
#
# If the parent build already defined ICU::uc (for example a prebuilt ICU it
# vendors), nothing happens.
#
# NORMALISER_ICU_PREFIX: an ICU made by icu/build_icu.sh: static libraries with
# the data inside, normally trimmed to what the normaliser uses (see
# icu/README.md). The targets come straight from that directory, with no
# find_package search, which the iOS and Android NDK toolchains re-root into
# their SDK (where it can pick up the SDK's own unicode/ headers).
#
# Otherwise find_package(ICU) finds a system ICU (-DICU_ROOT=... points it at one).
set(NORMALISER_ICU_PREFIX "" CACHE PATH
    "ICU built by icu/build_icu.sh, e.g. build-icu/ios-trimmed (used instead of find_package(ICU))")

if(TARGET ICU::uc)
    return()
endif()

find_package(Threads REQUIRED)
if(NORMALISER_ICU_PREFIX)
    foreach(_icu_component uc i18n data)
        set(_icu_lib ${NORMALISER_ICU_PREFIX}/lib/libicu${_icu_component}.a)
        if(NOT EXISTS ${_icu_lib})
            get_filename_component(_icu_script ${CMAKE_CURRENT_LIST_DIR}/../icu/build_icu.sh ABSOLUTE)
            message(FATAL_ERROR "NORMALISER_ICU_PREFIX: ${_icu_lib} not found (build it with ${_icu_script})")
        endif()
        add_library(ICU::${_icu_component} STATIC IMPORTED GLOBAL)
        set_target_properties(ICU::${_icu_component} PROPERTIES
            IMPORTED_LOCATION ${_icu_lib}
            INTERFACE_INCLUDE_DIRECTORIES ${NORMALISER_ICU_PREFIX}/include)
    endforeach()
    set_property(TARGET ICU::uc APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS U_STATIC_IMPLEMENTATION)
    set_property(TARGET ICU::uc APPEND PROPERTY INTERFACE_LINK_LIBRARIES ICU::data Threads::Threads ${CMAKE_DL_LIBS})
    set_property(TARGET ICU::i18n APPEND PROPERTY INTERFACE_LINK_LIBRARIES ICU::uc)
    file(STRINGS ${NORMALISER_ICU_PREFIX}/BUILD.txt _icu_build_line LIMIT_COUNT 1)
    message(STATUS "ICU: ${NORMALISER_ICU_PREFIX} (${_icu_build_line})")
else()
    find_package(ICU REQUIRED COMPONENTS uc i18n data)
    # A static ICU needs its own dependency order spelled out for linkers that
    # read archives once (i18n -> uc -> data), plus threads. Harmless for a
    # shared ICU.
    set_property(TARGET ICU::i18n APPEND PROPERTY INTERFACE_LINK_LIBRARIES ICU::uc)
    set_property(TARGET ICU::uc APPEND PROPERTY INTERFACE_LINK_LIBRARIES ICU::data Threads::Threads)
    if(ICU_UC_LIBRARY MATCHES "\\.a$")
        set_property(TARGET ICU::uc APPEND PROPERTY INTERFACE_COMPILE_DEFINITIONS U_STATIC_IMPLEMENTATION)
    endif()
endif()
