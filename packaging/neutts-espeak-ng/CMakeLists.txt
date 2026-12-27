# Builds eSpeak NG from src/espeak-ng (see fetch_sources.sh) with the settings neutts 1.2.0-1.4.1 used, and installs
# its library and data into the neutts_espeak_ng package. Called by scikit-build-core from pyproject.toml.
cmake_minimum_required(VERSION 3.26)
project(neutts_espeak_ng LANGUAGES C CXX)

include(ExternalProject)

set(ESPEAKNG_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/espeak-ng)
set(SONIC_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/sonic)
if(NOT EXISTS ${ESPEAKNG_SOURCE_DIR}/CMakeLists.txt OR NOT EXISTS ${SONIC_SOURCE_DIR}/sonic.c)
    message(FATAL_ERROR "src/espeak-ng or src/sonic is missing: run fetch_sources.sh first")
endif()
set(ESPEAKNG_INSTALL_DIR ${CMAKE_BINARY_DIR}/espeak_ng-install)

set(espeak_ng_extra_flags "")
if(MSVC AND MSVC_VERSION GREATER_EQUAL 1950)
    set(espeak_ng_extra_flags " /FI${CMAKE_CURRENT_SOURCE_DIR}/msvc_compat.h")
elseif(UNIX AND NOT APPLE)
    # char is unsigned by default on Linux aarch64, which changes the phonemes of a few words
    string(APPEND espeak_ng_extra_flags " -fsigned-char")
endif()

set(espeak_ng_apple_args "")
if(APPLE)
    set(espeak_ng_apple_args
        -DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}
        -DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET})
endif()

ExternalProject_Add(espeak_ng_external
    SOURCE_DIR ${ESPEAKNG_SOURCE_DIR}
    PREFIX ${CMAKE_BINARY_DIR}/espeak_ng
    CMAKE_ARGS
        -DCMAKE_INSTALL_PREFIX=${ESPEAKNG_INSTALL_DIR}
        -DBUILD_SHARED_LIBS:BOOL=ON
        -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
        # An RPATH into the build folder would let anyone who can create that folder load their own code
        -DCMAKE_SKIP_INSTALL_RPATH:BOOL=ON
        -DUSE_ASYNC:BOOL=OFF
        -DUSE_MBROLA:BOOL=OFF
        -DUSE_LIBSONIC:BOOL=OFF
        -DUSE_LIBPCAUDIO:BOOL=OFF
        -DUSE_KLATT:BOOL=OFF
        -DUSE_SPEECHPLAYER:BOOL=OFF
        -DEXTRA_cmn:BOOL=ON
        -DEXTRA_ru:BOOL=ON
        "-DCMAKE_C_FLAGS=-D_FILE_OFFSET_BITS=64 -I${ESPEAKNG_SOURCE_DIR}/src/ucd-tools/src/include${espeak_ng_extra_flags}"
        "-DCMAKE_CXX_FLAGS=-D_FILE_OFFSET_BITS=64 -I${ESPEAKNG_SOURCE_DIR}/src/ucd-tools/src/include${espeak_ng_extra_flags}"
        # espeak-ng's CMake fetches sonic even with USE_LIBSONIC off (it is not linked): use the local copy
        -DFETCHCONTENT_SOURCE_DIR_SONIC-GIT=${SONIC_SOURCE_DIR}
        ${espeak_ng_apple_args}
)

# One library file, with the symbolic links resolved: wheels cannot hold links.
if(WIN32)
    set(lib_glob "bin/espeak-ng*.dll")
    set(lib_name espeak-ng.dll)
elseif(APPLE)
    set(lib_glob "lib/libespeak-ng.1.dylib")
    set(lib_name libespeak-ng.1.dylib)
else()
    set(lib_glob "lib/libespeak-ng.so.1")
    set(lib_name libespeak-ng.so.1)
endif()
install(CODE "
    file(GLOB lib LIST_DIRECTORIES false \"${ESPEAKNG_INSTALL_DIR}/${lib_glob}\")
    list(LENGTH lib n)
    if(NOT n EQUAL 1)
        message(FATAL_ERROR \"expected one eSpeak NG library at ${lib_glob}, found: \${lib}\")
    endif()
    set(dest \"\${CMAKE_INSTALL_PREFIX}/neutts_espeak_ng\")
    file(MAKE_DIRECTORY \"\${dest}\")
    file(COPY_FILE \"\${lib}\" \"\${dest}/${lib_name}\")
")
install(DIRECTORY ${ESPEAKNG_INSTALL_DIR}/share/espeak-ng-data/ DESTINATION neutts_espeak_ng/espeak-ng-data)
