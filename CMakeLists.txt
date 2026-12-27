# Builds NeuTTS Mini 1's engine (runtime/) for neutts using cmake.
#
# This is called automatically by scikit-build-core from pyproject.toml.
cmake_minimum_required(VERSION 3.26)
project(neutts LANGUAGES C CXX)

include(ExternalProject)

# The daily usage report (runtime/README.md, Telemetry): the address it goes to (empty: nowhere, and nothing is counted
# or kept) and whether this is Neuphonic's release build (.github/workflows/publish.yaml sets it):
#   pip wheel . -Ccmake.define.NEUTTS_TELEMETRY_URL=<address> -Ccmake.define.NEUTTS_OFFICIAL_BUILD=ON
# Who decides and what is sent: runtime/CMakeLists.txt's NEUTTS_TELEMETRY_DEFAULT and NEUTTS_TELEMETRY_FIELDS, passed on
# when set here (-Ccmake.define.NEUTTS_TELEMETRY_DEFAULT=-1 builds without reporting).
set(NEUTTS_TELEMETRY_URL "https://gwyaqyqxbqlunjszxhyf.supabase.co/functions/v1/neutts-telemetry" CACHE STRING
    "where the daily usage report goes; empty: nowhere")
set(neutts_telemetry_settings)
foreach(setting NEUTTS_TELEMETRY_DEFAULT NEUTTS_TELEMETRY_FIELDS)
    if(DEFINED ${setting})
        list(APPEND neutts_telemetry_settings -D${setting}=${${setting}})
    endif()
endforeach()
option(NEUTTS_OFFICIAL_BUILD "Neuphonic's own release build" OFF)

# Bundle the NeuTTS-2E speaker references so NeuTTS2E works from an installed wheel
foreach(speaker emily paul sophie steven)
    install(FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/samples/${speaker}.pt
        ${CMAKE_CURRENT_SOURCE_DIR}/samples/${speaker}.txt
        DESTINATION neutts/samples
    )
endforeach()

# NeuTTS Mini 1's engine: libneutts and its text front-end's data, beside the Python code. For the 64-bit systems PyTorch
# supports; on Windows it needs Visual Studio's C++ Clang tools. -DNEUTTS_MINI=OFF leaves it out.
set(neutts_mini_default OFF)
if(CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|arm64|aarch64)$")
    set(neutts_mini_default ON)
    if(CMAKE_GENERATOR MATCHES "Visual Studio"
            AND NOT EXISTS "${CMAKE_GENERATOR_INSTANCE}/VC/Tools/Llvm/x64/bin/clang-cl.exe")
        message(WARNING "Visual Studio's C++ Clang tools are not installed: building without NeuTTS Mini 1's engine")
        set(neutts_mini_default OFF)
    endif()
endif()
option(NEUTTS_MINI "Build NeuTTS Mini 1's engine" ${neutts_mini_default})
if(NEUTTS_MINI)
    set(NEUTTS_MINI_DIR ${CMAKE_BINARY_DIR}/neutts_mini)
    set(neutts_mini_arch "")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
        set(neutts_mini_arch -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16)
    endif()
    set(neutts_mini_toolset "")
    if(CMAKE_GENERATOR MATCHES "Visual Studio")
        set(neutts_mini_toolset
            CMAKE_GENERATOR ${CMAKE_GENERATOR}
            CMAKE_GENERATOR_INSTANCE ${CMAKE_GENERATOR_INSTANCE}
            CMAKE_GENERATOR_PLATFORM x64
            CMAKE_GENERATOR_TOOLSET ClangCL)
    endif()
    ExternalProject_Add(neutts_mini_external
        SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/runtime
        PREFIX ${NEUTTS_MINI_DIR}
        BINARY_DIR ${NEUTTS_MINI_DIR}/build
        ${neutts_mini_toolset}
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=${NEUTTS_MINI_DIR}/install
            -DCMAKE_INSTALL_LIBDIR=lib
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}
            -DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}
            -DNORMALISER_ICU_PREFIX=${NORMALISER_ICU_PREFIX}
            -DNEUTTS_SHARED=ON
            -DNEUTTS_CLI=OFF
            -DNEUTTS_TELEMETRY_URL=${NEUTTS_TELEMETRY_URL}
            -DNEUTTS_OFFICIAL_BUILD=${NEUTTS_OFFICIAL_BUILD}
            ${neutts_telemetry_settings}
            -DGGML_NATIVE=OFF  # a wheel runs on other machines than the one that builds it
            ${neutts_mini_arch}
        BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --config Release --parallel
        INSTALL_COMMAND ${CMAKE_COMMAND} --install <BINARY_DIR> --config Release --strip
    )
    install(DIRECTORY ${NEUTTS_MINI_DIR}/install/bin/ ${NEUTTS_MINI_DIR}/install/lib/
        DESTINATION neutts
        FILES_MATCHING
        PATTERN "neutts.dll"
        PATTERN "libneutts.so"
        PATTERN "libneutts.dylib"
    )
    install(DIRECTORY ${NEUTTS_MINI_DIR}/install/share/neutts-data DESTINATION neutts)
endif()
