#!/usr/bin/env bash
#
# android/build.sh - TTSBench's Android executable and the libraries it loads, into OUT/arm64-v8a/:
#
#   libttsbench.so             ttsbench.cpp: an executable named like a library, so the app installs it where it may
#                              run it (TTSBench/), linked with
#   libneutts.so               NeuTTS, as runtime/scripts/build_android.sh builds it (NEUTTS_DIST)
#   libptts_ffi.so             Phonon's C library, built from its source by ../fetch.sh
#   libsherpa-onnx-c-api.so,   Kokoro's runtime: sherpa-onnx's own Android release, fetched by ../fetch.sh
#   libonnxruntime.so
#
#   NEUTTS_DIST=DIR INPUTS=DIR OUT=DIR android/build.sh      (../build.sh runs it)
#
# NEUTTS_DIST: build_android.sh's output (include/neutts.h, libs/arm64-v8a/libneutts.so). INPUTS: fetch.sh's folder.
# ANDROID_NDK: the NDK (README.md says which version).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
API=26

die() { printf 'android/build.sh: %s\n' "$*" >&2; exit 1; }
log() { printf '== %s\n' "$*" >&2; }

: "${NEUTTS_DIST:?NEUTTS_DIST: runtime/scripts/build_android.sh --out}" "${INPUTS:?INPUTS: fetch.sh folder}" "${OUT:?OUT}"
NDK="${ANDROID_NDK:-${ANDROID_NDK_HOME:-}}"
[[ -n "$NDK" && -f "$NDK/build/cmake/android.toolchain.cmake" ]] || die "set ANDROID_NDK to an Android NDK"
TOOLS="$(ls -d "$NDK"/toolchains/llvm/prebuilt/*/bin | head -1)"
CXX="$TOOLS/aarch64-linux-android$API-clang++"
JNI="$OUT/arm64-v8a"
OBJ="$OUT/obj"

for f in "$NEUTTS_DIST/include/neutts.h" "$NEUTTS_DIST/libs/arm64-v8a/libneutts.so" \
         "$INPUTS/phonon/android/libptts_ffi.so" "$INPUTS/phonon/android/ptts.h" \
         "$INPUTS/sherpa/android/libsherpa-onnx-c-api.so" "$INPUTS/sherpa/android/libonnxruntime.so" \
         "$INPUTS/sherpa/include/sherpa-onnx/c-api/c-api.h" "$INPUTS/json/nlohmann/json.hpp"; do
    [[ -f "$f" ]] || die "no $f"
done

rm -rf "$JNI" "$OBJ" && mkdir -p "$JNI" "$OBJ"
cp "$NEUTTS_DIST/libs/arm64-v8a/libneutts.so" "$INPUTS/phonon/android/libptts_ffi.so" \
   "$INPUTS/sherpa/android/libsherpa-onnx-c-api.so" "$INPUTS/sherpa/android/libonnxruntime.so" "$JNI/"

log "ttsbench: compile + link libttsbench.so"
"$CXX" -std=c++17 -O2 -fPIE -Wall -Wextra -Werror \
    -I"$NEUTTS_DIST/include" -I"$INPUTS/phonon/android" -I"$INPUTS/sherpa/include" -I"$INPUTS/json" \
    -c "$HERE/ttsbench.cpp" -o "$OBJ/ttsbench.o"
"$CXX" -pie -o "$JNI/libttsbench.so" "$OBJ/ttsbench.o" -L"$JNI" -lneutts -lptts_ffi -lsherpa-onnx-c-api \
    -Wl,--gc-sections -Wl,-z,max-page-size=16384 -static-libstdc++ -llog -lm -ldl
"$TOOLS/llvm-strip" --strip-unneeded "$JNI/libttsbench.so"
rm -rf "$OBJ"

# Everything each library needs is a system library or in this folder.
system="libc.so libm.so libdl.so liblog.so libandroid.so"
for f in "$JNI"/*.so; do
    for n in $("$TOOLS/llvm-readelf" -d "$f" | awk '/NEEDED/ {print $NF}' | tr -d '[]'); do
        [[ " $system " == *" $n "* || -f "$JNI/$n" ]] || die "$(basename "$f") needs $n, which isn't in $JNI"
    done
done
log "$JNI: $(cd "$JNI" && ls | tr '\n' ' ')"
