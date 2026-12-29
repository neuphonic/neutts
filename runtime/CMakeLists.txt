cmake_minimum_required(VERSION 3.20)
if(APPLE AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET 13.0 CACHE STRING "")
endif()
project(neutts LANGUAGES C CXX)
if(APPLE)
    enable_language(OBJC OBJCXX)   # OBJC: the usage report's platform layer (src/telemetry_apple.m)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" NEUTTS_VERSION LIMIT_COUNT 1)

option(NEUTTS_CHINESE "Chinese text front-end" ON)
option(NEUTTS_JAPANESE "Japanese text front-end (its dictionary comes with the model files)" ON)
option(NEUTTS_CLI "the neutts command-line tool" ON)
option(NEUTTS_TESTS "the tests (tests/)" OFF)
option(NEUTTS_SHARED "libneutts as a shared library that exports only the neutts_* API" OFF)
set(NEUTTS_CPU_TIERS "" CACHE STRING
    "ggml's CPU code built once per CPU tier and sealed, by scripts/build_apple.sh and scripts/build_android.sh")
# The usage report (README.md, "Telemetry"). Its "build" field says "official" only for Neuphonic's release builds,
# and the Apple layer sends only once it has a URL; the Android AAR takes the URL from build_android.sh.
option(NEUTTS_OFFICIAL_BUILD "Neuphonic's own release build" OFF)
set(NEUTTS_TELEMETRY_URL "https://gwyaqyqxbqlunjszxhyf.supabase.co/functions/v1/neutts-telemetry" CACHE STRING
    "where the platform layers send the daily usage report; empty: nowhere")
# Who decides and what is sent (README.md, "Telemetry").
set(NEUTTS_TELEMETRY_DEFAULT "1" CACHE STRING
    "1: reports unless the app sets neutts_options.telemetry = 0; 0: only if the app sets it to 1; -1: never")
set(NEUTTS_TELEMETRY_FIELDS "2" CACHE STRING "the report's fields: 1 adoption; 2 adoption, speed and errors; 3 all")
if(NOT NEUTTS_TELEMETRY_DEFAULT MATCHES "^(1|0|-1)$")
    message(FATAL_ERROR "NEUTTS_TELEMETRY_DEFAULT must be 1, 0 or -1, not '${NEUTTS_TELEMETRY_DEFAULT}'")
endif()
if(NOT NEUTTS_TELEMETRY_FIELDS MATCHES "^[123]$")
    message(FATAL_ERROR "NEUTTS_TELEMETRY_FIELDS must be 1, 2 or 3, not '${NEUTTS_TELEMETRY_FIELDS}'")
endif()
set(NEUTTS_TELEMETRY_DEFINITIONS NEUTTS_TELEMETRY_DEFAULT=${NEUTTS_TELEMETRY_DEFAULT}
    NEUTTS_TELEMETRY_FIELDS=${NEUTTS_TELEMETRY_FIELDS})

# The usage report's "commit": this tree's own git commit, "-modified" when its tracked files differ from it, or
# "unknown" outside a git checkout of it (never the commit of a repository it happens to sit inside).
set(NEUTTS_COMMIT "unknown")
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --show-toplevel WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE git_top OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE git_rc)
    if(git_rc EQUAL 0 AND git_top)
        file(REAL_PATH "${git_top}" git_top)
        file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}" here)
        if(git_top STREQUAL here)
            execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --short=7 HEAD WORKING_DIRECTORY "${here}"
                OUTPUT_VARIABLE git_head OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE git_rc)
            execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain --untracked-files=no WORKING_DIRECTORY "${here}"
                OUTPUT_VARIABLE git_dirty OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            if(git_rc EQUAL 0 AND git_head)
                set(NEUTTS_COMMIT "${git_head}")
                if(git_dirty)
                    string(APPEND NEUTTS_COMMIT "-modified")
                endif()
            endif()
        endif()
    endif()
endif()
if(NEUTTS_SHARED)
    # Everything static goes into the shared library and stays inside it: only the API (NEUTTS_API) is visible, so ggml,
    # ICU and the C++ runtime don't clash with an app's own copy of any of them.
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(CMAKE_C_VISIBILITY_PRESET hidden)
    set(CMAKE_CXX_VISIBILITY_PRESET hidden)
    set(CMAKE_OBJC_VISIBILITY_PRESET hidden)
    set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
endif()

if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "On Windows the engine is built with clang-cl (Visual Studio's C++ Clang tools): configure with "
        "-T ClangCL, or with CMAKE_C_COMPILER and CMAKE_CXX_COMPILER set to clang-cl")
endif()
if(MSVC)
    set(gnu "/clang:")                                  # clang-cl takes GNU-style options behind this
    set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)       # the C++ runtime inside the library: nothing to install
else()
    set(gnu "")
endif()

# Build paths stay out of the binaries.
add_compile_options("${gnu}-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=" "${gnu}-fmacro-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=")

# On x86 the engine needs AVX2, FMA and F16C (Intel from 2013, AMD from 2015), as ggml's CPU code does by default.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("#if !defined(__x86_64__) && !defined(_M_X64)\n#error\n#endif\nint main() { return 0; }" NEUTTS_X86)

# ggml
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
# The engine runs its own threads; OpenMP would also need libomp.so shipped on Android.
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
if(APPLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_BLAS OFF CACHE BOOL "" FORCE)
endif()
include(cmake/ggml.cmake)
if(NOT NEUTTS_X86)   # its products of unquantized weights are for the CPUs our own kernels don't cover
    target_compile_definitions(ggml-cpu PRIVATE NEURUN_SGEMM_QUANT_ONLY=1)
else()
    target_compile_definitions(ggml-cpu PRIVATE NEURUN_X86_KERNELS=1)   # AVX2, AVX-VNNI or AVX-512, by the CPU
endif()
if(NEUTTS_CPU_TIERS)
    # The tiers take the place of ggml's own CPU library, and cpu_variants.c's ggml_backend_cpu_reg picks one at run time.
    get_target_property(links ggml INTERFACE_LINK_LIBRARIES)
    list(REMOVE_ITEM links ggml-cpu)
    set_target_properties(ggml PROPERTIES INTERFACE_LINK_LIBRARIES "${links}")
endif()

# the engine
set(RT src/runtime)
add_library(neutts_engine STATIC
    ${RT}/src/backend.cpp
    ${RT}/src/bpe_tokenizer.cpp
    ${RT}/src/gguf_file.cpp
    ${RT}/src/matmul.cpp
    ${RT}/src/matmul_accelerate.cpp
    ${RT}/src/matmul_chain.cpp
    ${RT}/src/matmul_sme.cpp
    ${RT}/src/memory.cpp
    ${RT}/src/unigram_tokenizer.cpp
    ${RT}/vendor/unicode/unicode.cpp
    ${RT}/vendor/unicode/unicode-data.cpp
    ${RT}/models/minitts/ops.cpp
    ${RT}/models/minitts/minitts.cpp
    ${RT}/models/minitts/minidec.cpp
    ${RT}/models/minitts/voice_encoder.cpp
    ${RT}/models/minitts/voice_make.cpp
    src/engine/neutts_mini.cpp
)
target_include_directories(neutts_engine PUBLIC ${RT}/include ${RT}/models ${RT}/vendor src/engine)
target_compile_definitions(neutts_engine PRIVATE MTTS_VERSION="${NEUTTS_VERSION}")
if(NEUTTS_X86)
    target_compile_definitions(neutts_engine PRIVATE NEURUN_X86_KERNELS=1)
endif()
if(NEUTTS_CPU_TIERS)
    target_sources(neutts_engine PRIVATE ${RT}/src/cpu_variants.c)
    # the dotprod tier holds the Q8_0 panel kernels; the runtime asks which tier runs (GgufFile::map_q8_0_panels)
    target_compile_definitions(neutts_engine PRIVATE NEURUN_CPU_TIERS=1)
    get_target_property(cpu_links ggml-cpu INTERFACE_LINK_LIBRARIES)   # what the tiers need, Accelerate on Apple
    target_link_libraries(neutts_engine PUBLIC ${cpu_links})
endif()
target_link_libraries(neutts_engine PUBLIC ${NEUTTS_CPU_TIERS} ggml)
if(APPLE)
    # Accelerate for the prefill's products; Core ML runs parts of the model on the Neural Engine when its compiled
    # models (.mlmodelc) are beside the model files.
    target_sources(neutts_engine PRIVATE ${RT}/src/coreml.mm)
    set_source_files_properties(${RT}/src/coreml.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(neutts_engine PUBLIC "-framework Accelerate" "-framework CoreML" "-framework CoreVideo"
                                                "-framework Foundation")
else()
    target_sources(neutts_engine PRIVATE ${RT}/src/coreml_none.cpp)
endif()
set_target_properties(neutts_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
set(engine_options "${gnu}-ffp-contract=off")
if(NEUTTS_X86)
    list(APPEND engine_options -mavx2 -mfma -mf16c)
endif()
set_source_files_properties(
    ${RT}/models/minitts/ops.cpp ${RT}/models/minitts/minitts.cpp ${RT}/models/minitts/minidec.cpp
    ${RT}/models/minitts/voice_encoder.cpp ${RT}/models/minitts/voice_make.cpp
    ${RT}/src/matmul.cpp ${RT}/src/matmul_chain.cpp ${RT}/src/matmul_sme.cpp src/engine/neutts_mini.cpp
    PROPERTIES COMPILE_OPTIONS "${engine_options}")

# The kernels' functions and loops start on cache lines, so their speed doesn't depend on where the linker puts them
# (up to 0.3% of the time to the first audio).
if(NEUTTS_X86 AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_compile_options(ggml-cpu PRIVATE -falign-functions=64 -falign-loops=64)
    target_compile_options(neutts_engine PRIVATE -falign-functions=64 -falign-loops=64)
endif()

# the text front-end
include(cmake/normaliser.cmake)

# the library
set(NEUTTS_SOURCES src/neutts.cpp src/telemetry.cpp src/word_source.cpp src/written_text.cpp)
if(APPLE)
    list(APPEND NEUTTS_SOURCES src/telemetry_apple.m)
    set_source_files_properties(src/telemetry_apple.m PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
endif()
if(NEUTTS_SHARED)
    add_library(neutts SHARED ${NEUTTS_SOURCES})
    if(APPLE)
        target_link_options(neutts PRIVATE "LINKER:-exported_symbol,_neutts_*" "LINKER:-dead_strip"
            "LINKER:-headerpad_max_install_names")
    elseif(NOT WIN32)
        target_link_options(neutts PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/neutts.map"
            "LINKER:--gc-sections")
    endif()
else()
    add_library(neutts STATIC ${NEUTTS_SOURCES})
endif()
target_include_directories(neutts PUBLIC include PRIVATE src)
target_compile_definitions(neutts PRIVATE NEUTTS_VERSION="${NEUTTS_VERSION}" NEUTTS_COMMIT="${NEUTTS_COMMIT}"
    NEUTTS_TELEMETRY_URL="${NEUTTS_TELEMETRY_URL}" ${NEUTTS_TELEMETRY_DEFINITIONS})
if(NEUTTS_SHARED)
    target_compile_definitions(neutts PRIVATE NEUTTS_EXPORTS)   # dllexport on Windows
endif()
if(NEUTTS_OFFICIAL_BUILD)
    target_compile_definitions(neutts PRIVATE NEUTTS_BUILD_KIND="official")
endif()
if(NEUTTS_CPU_TIERS)
    target_compile_definitions(neutts PRIVATE NEUTTS_HAVE_CPU_TIERS)
elseif(NEUTTS_X86)
    target_compile_definitions(neutts PRIVATE NEUTTS_X86_KERNELS)   # the usage report names the kernels picked
endif()
if(APPLE)
    target_link_libraries(neutts PUBLIC "-framework Foundation" "-framework CoreFoundation")
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
        target_link_libraries(neutts PUBLIC "-framework Security")   # the app's entitlements: is it a debug build
    endif()
endif()
target_link_libraries(neutts PUBLIC neutts_engine neutts_normaliser)
if(NEUTTS_CHINESE)
    target_compile_definitions(neutts PRIVATE NEUTTS_HAVE_CHINESE)
endif()
if(NEUTTS_JAPANESE)
    target_compile_definitions(neutts PRIVATE NEUTTS_HAVE_JAPANESE)
    target_sources(neutts PRIVATE src/ja_words.cpp)
    target_link_libraries(neutts PRIVATE neutts_openjtalk)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND GGML_CPU_ARM_ARCH MATCHES "dotprod" AND NOT NEUTTS_CPU_TIERS)
    target_compile_definitions(neutts PRIVATE NEUTTS_NEEDS_DOTPROD)   # checked before the engine runs
endif()
set_target_properties(neutts PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(ANDROID AND NEUTTS_SHARED)
    # The AAR's Java reads the usage report through this small library, which never loads libneutts itself.
    add_library(neutts_telemetry SHARED src/telemetry_probe.c)
    target_link_libraries(neutts_telemetry PRIVATE dl)
    target_link_options(neutts_telemetry PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/telemetry_probe.map"
        "LINKER:--gc-sections")
endif()

if(NEUTTS_CLI)
    add_executable(neutts-cli tools/neutts.cpp)
    set_target_properties(neutts-cli PROPERTIES OUTPUT_NAME neutts)
    target_link_libraries(neutts-cli PRIVATE neutts)
    # Leave out the code nothing calls, most of ICU's among it.
    if(APPLE)
        target_link_options(neutts-cli PRIVATE -Wl,-dead_strip)
    elseif(NOT MSVC)
        target_link_options(neutts-cli PRIVATE -Wl,--gc-sections)
    endif()
endif()

if(NEUTTS_SHARED)
    include(GNUInstallDirs)
    install(TARGETS neutts RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(FILES include/neutts.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(DIRECTORY ${NEUTTS_DATA_OUT} DESTINATION ${CMAKE_INSTALL_DATADIR})
endif()

if(NEUTTS_TESTS)
    add_executable(neutts-telemetry-test tests/telemetry_test.c)
    target_link_libraries(neutts-telemetry-test PRIVATE neutts)
    target_compile_definitions(neutts-telemetry-test PRIVATE ${NEUTTS_TELEMETRY_DEFINITIONS})
    if(NOT NEUTTS_SHARED)
        # telemetry.cpp itself, for the report's size bound on counts no real run reaches
        add_executable(neutts-telemetry-size-test tests/telemetry_size_test.cpp)
        target_link_libraries(neutts-telemetry-size-test PRIVATE neutts)
        target_include_directories(neutts-telemetry-size-test PRIVATE src)
        get_target_property(neutts_defs neutts COMPILE_DEFINITIONS)
        target_compile_definitions(neutts-telemetry-size-test PRIVATE ${neutts_defs})
    endif()
    if(UNIX AND NOT NEUTTS_SHARED)
        add_executable(neutts-cpu-quota-test tests/cpu_quota_test.cpp)
        target_link_libraries(neutts-cpu-quota-test PRIVATE neutts_engine)
    endif()
    if(GGML_CPU_KLEIDIAI AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT NEUTTS_SHARED)
        add_executable(neutts-kleidiai-test tests/kleidiai_test.cpp)
        target_link_libraries(neutts-kleidiai-test PRIVATE neutts_engine)
    endif()
    if(NOT WIN32)
        add_executable(neutts-stream-test tests/stream_test.c)
        target_link_libraries(neutts-stream-test PRIVATE neutts)
    endif()
    if(APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
        # An app as far as the Apple layer can tell: its Info.plist is in the binary.
        add_executable(neutts-telemetry-apple-test tests/telemetry_apple_test.m)
        set_source_files_properties(tests/telemetry_apple_test.m PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        target_compile_definitions(neutts-telemetry-apple-test PRIVATE NEUTTS_TELEMETRY_URL="${NEUTTS_TELEMETRY_URL}"
            ${NEUTTS_TELEMETRY_DEFINITIONS})
        target_link_libraries(neutts-telemetry-apple-test PRIVATE neutts)
        target_link_options(neutts-telemetry-apple-test PRIVATE
            "LINKER:-sectcreate,__TEXT,__info_plist,${CMAKE_CURRENT_SOURCE_DIR}/tests/telemetry_test_info.plist")
    endif()
endif()
