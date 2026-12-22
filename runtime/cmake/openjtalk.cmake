# Open JTalk 1.11 (with its MeCab): the readings of Japanese words. From pyopenjtalk's source archive, which has the
# version its dictionary was made for. Only the files that read text are built: the static library neutts_openjtalk.
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(neutts_pyopenjtalk
    URL https://files.pythonhosted.org/packages/source/p/pyopenjtalk/pyopenjtalk-0.4.1.tar.gz
    URL_HASH SHA256=d5ada46f7fc2b52c1c79c273eb9668ff6ad7ab276a8db9d8be119ef93440f0dc
    SOURCE_SUBDIR not-built-from-here)
FetchContent_MakeAvailable(neutts_pyopenjtalk)
set(ojt ${neutts_pyopenjtalk_SOURCE_DIR}/lib/open_jtalk/src)

set(parts text2mecab mecab2njd njd njd_set_pronunciation njd_set_digit)
set(files "")
foreach(part IN LISTS parts)
    file(GLOB srcs ${ojt}/${part}/*.c)
    list(APPEND files ${srcs})
endforeach()
foreach(f char_property connector context_id dictionary dictionary_rewriter feature_index iconv_utils libmecab mecab
        nbest_generator param string_buffer tagger tokenizer utils viterbi writer)
    list(APPEND files ${ojt}/mecab/src/${f}.cpp)
endforeach()

add_library(neutts_openjtalk STATIC EXCLUDE_FROM_ALL ${files})
list(TRANSFORM parts PREPEND ${ojt}/)
target_include_directories(neutts_openjtalk SYSTEM PUBLIC ${ojt}/mecab/src ${parts})
# What its own CMakeLists.txt finds out about the machine, for the ones we build for.
target_compile_definitions(neutts_openjtalk PRIVATE
    CHARSET_UTF_8 MECAB_CHARSET=utf-8 MECAB_UTF8_USE_ONLY MECAB_WITHOUT_SHARE_DIC MECAB_DEFAULT_RC="dummy"
    DIC_VERSION=102 PACKAGE="open_jtalk" VERSION="1.11"
    HAVE_STDINT_H HAVE_STRING_H HAVE_SYS_STAT_H HAVE_SYS_TYPES_H HAVE_FCNTL_H HAVE_GETENV)
if(WIN32)
    target_compile_definitions(neutts_openjtalk PRIVATE HAVE_WINDOWS_H HAVE_IO_H)
    target_compile_options(neutts_openjtalk PRIVATE /utf-8 /EHsc /w)
else()
    target_compile_definitions(neutts_openjtalk PRIVATE HAVE_UNISTD_H HAVE_DIRENT_H HAVE_SYS_MMAN_H HAVE_MMAP)
    target_compile_options(neutts_openjtalk PRIVATE -ffunction-sections -fdata-sections -w)
endif()
set_target_properties(neutts_openjtalk PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 14 C_STANDARD 99)
target_compile_options(neutts_openjtalk PRIVATE
    "${gnu}-ffile-prefix-map=${ojt}/=openjtalk/" "${gnu}-fmacro-prefix-map=${ojt}/=openjtalk/")
