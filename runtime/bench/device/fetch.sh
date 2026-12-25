#!/usr/bin/env bash
#
# fetch.sh - the device benchmark's inputs, version 2 (README.md): every model, library and header the three engines
# need, at the versions inputs.sha256 pins, into $BENCH_HOME/inputs. Each comes from where its makers publish it, and
# every file is checked against inputs.sha256 before build.sh will use it.
#
#   fetch.sh              --download, then --build, then --check
#   fetch.sh --download   the downloads: NeuTTS Mini 1 (Hugging Face), Phonon 0.9.0's iPhone library and its 40M
#                         multilingual model (Hugging Face, gated), Kokoro-82M, sherpa-onnx's Android release, ONNX
#                         Runtime for iPhone, nlohmann/json. Any computer with curl, git, python3, unzip and tar
#   fetch.sh --build      the three inputs no one publishes a build of, built from their pinned source: Phonon's
#                         Android library, its model exported for Core ML with Phonon's own exporter, and sherpa-onnx
#                         for iPhone. A Mac with Xcode, cmake, rustup and the Android NDK (README.md: versions)
#   fetch.sh --check      only the check (build.sh does it too)
#
# Files already there and right are kept, so it can be run again after a failure.
#
# Environment: BENCH_HOME (default: build/device-bench in this repository). HF_TOKEN, else the token `hf auth login`
# saved: a Hugging Face account that has accepted the terms of gradium/phonon-40m-multilingual (CC BY-NC 4.0) and of
# neuphonic/neutts-mini-1, on their pages. ANDROID_NDK (or ANDROID_NDK_HOME): the NDK, for --build.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"   # the repository
PINS="$HERE/inputs.sha256"
BENCH_HOME="${BENCH_HOME:-$ROOT/build/device-bench}"
IN="$BENCH_HOME/inputs"
DL="$BENCH_HOME/downloads"
WORK="$BENCH_HOME/work"

# ---- what version 2 is ---------------------------------------------------------------------------------------------
NEUTTS_REPO=neuphonic/neutts-mini-1                                # NeuTTS Mini 1's release files
NEUTTS_REV=eeded0288bec3f564710d46b0227c17d0353403a
PHONON_TAG=v0.9.0                                                  # Phonon (Gradium): github.com/gradium-ai/xn-ptts
PHONON_COMMIT=cdb528cd7569514fbd77830bce31f6fe2233bb68
PHONON_ZIP_SHA=fb1ef764b37834eac8b399176d7e4e51448a79057b9ced52b76ed9fda71118ab   # the release's SHA256SUMS
PHONON_ANDROID_SH=01af71ad889b02d5ffb71e86a5ed36c7e2808e065de3be4d7e00487e7324d5f7   # their android/build.sh
PHONON_MODEL=gradium/phonon-40m-multilingual                       # gated, CC BY-NC 4.0
PHONON_REV=6cd789ef4d045ecaaf164e8c49483f90f7346c48
PHONON_WEIGHTS_SHA=54337d793c7e6ee231a4b24164fe23621cac06a726ddb55d57776ac0f8133210   # model.safetensors (export only)
KOKORO=kokoro-multi-lang-v1_0                                      # Kokoro-82M v1.0 fp32, as sherpa-onnx packs it
KOKORO_SHA=60703707bc05ccd48d60e1eb723f38b07d6e474795a0b6a588d7220400e0f7a4
SHERPA_TAG=v2.0.3                                                  # Kokoro's runtime: github.com/k2-fsa/sherpa-onnx
SHERPA_COMMIT=38016c6e0622e90bf417c35e8b47e0eb805af417
SHERPA_ANDROID_SHA=2a30b222abae6d5cf544df4a1c27944279449c25dbb9c755097189cb45db1df0   # the release's checksum.txt
ORT_VERSION=1.28.2                                                 # ONNX Runtime, as sherpa-onnx builds on it for iPhone
ORT_SHA=2c2299acbb461d26d4bac4bc85985d40e7c7177ed6072703ae0846d88b0b4599
JSON_VERSION=v3.12.0                                               # nlohmann/json, the benchmark's own JSON
# The builds: Phonon's Android library as their android/build.sh builds it, for arm64 and API 26, with its flags.
RUST=1.100.1
CARGO_NDK=4.1.2
NDK_VERSION=29.0.14206865
PHONON_RUSTFLAGS="-C strip=symbols -C link-arg=-Wl,-z,max-page-size=16384 -C target-cpu=generic -C target-feature=+dotprod,+fp16"

die() { printf 'fetch.sh: %s\n' "$*" >&2; exit 1; }
log() { printf '== %s %s\n' "$(date -u +%T)" "$*"; }
sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
pin() { awk -v p="$1" '{ h = $1; sub(/^[0-9a-f]+  /, ""); if ($0 == p) print h }' "$PINS"; }   # PATH: its SHA-256
pinned() { sed 's/^[0-9a-f]*  //' "$PINS" | grep "^$1" || true; }                               # PREFIX: the paths
hf_token() {
    local t="${HF_TOKEN:-}"
    [[ -n "$t" ]] || t="$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token" 2>/dev/null || true)"
    [[ -n "$t" ]] || die "no Hugging Face token: set HF_TOKEN, or run hf auth login"
    printf '%s' "$t"
}

# fetch_url URL FILE [hf]: a download; the Hugging Face token goes to curl on stdin, not on its command line
fetch_url() {
    if [[ "${3:-}" == hf ]]; then
        printf 'header = "Authorization: Bearer %s"\n' "$(hf_token)" | curl -fsSL -K - -o "$2" "$1"
    else
        curl -fsSL -o "$2" "$1"
    fi
}

# get URL PATH [hf]: one pinned input, from URL, checked before it goes into place
get() {
    local url="$1" p="$2" dest="$IN/${2#./}" want
    want="$(pin "$p")"; [[ -n "$want" ]] || die "$p isn't in inputs.sha256"
    [[ -f "$dest" && "$(sha "$dest")" == "$want" ]] && return 0
    mkdir -p "$(dirname "$dest")"
    fetch_url "$url" "$dest.part" "${3:-}" || die "download failed: $url (for $p)"
    [[ "$(sha "$dest.part")" == "$want" ]] || { rm -f "$dest.part"; die "$p from $url isn't version 2's file"; }
    mv "$dest.part" "$dest"
}

# put FILE PATH: a file taken from a checked download (or this repository), checked before it goes into place
put() {
    local dest="$IN/${2#./}" want
    want="$(pin "$2")"; [[ -n "$want" ]] || die "$2 isn't in inputs.sha256"
    [[ "$(sha "$1")" == "$want" ]] || die "$2 isn't version 2's file"
    mkdir -p "$(dirname "$dest")" && cp "$1" "$dest"
}

# download NAME URL SHA [hf]: an archive (or a file only the builds use) into downloads/, checked
download() {
    mkdir -p "$DL/$(dirname "$1")"
    [[ -f "$DL/$1" && "$(sha "$DL/$1")" == "$3" ]] && return 0
    fetch_url "$2" "$DL/$1.part" "${4:-}" || die "download failed: $2"
    [[ "$(sha "$DL/$1.part")" == "$3" ]] || { rm -f "$DL/$1.part"; die "$1 from $2: SHA-256 mismatch"; }
    mv "$DL/$1.part" "$DL/$1"
}

do_download() {
    local p f k=()
    t="$(mktemp -d "${TMPDIR:-/tmp}/fetch.XXXXXX")"   # global: the EXIT trap reads it
    trap 'rm -rf "$t"' EXIT
    mkdir -p "$IN"

    log "NeuTTS Mini 1: $NEUTTS_REPO at $NEUTTS_REV"
    for p in $(pinned ./neutts/models/); do
        get "https://huggingface.co/$NEUTTS_REPO/resolve/$NEUTTS_REV/${p#./neutts/models/}" "$p" hf
    done
    log "NeuTTS Mini 1: voice amelia, from this repository (neutts/voices)"
    put "$ROOT/neutts/voices/amelia.mtv" ./neutts/voice/amelia.mtv
    python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["amelia"]["transcript"])' \
        "$ROOT/neutts/voices/voices.json" >"$t/amelia.txt"
    put "$t/amelia.txt" ./neutts/voice/amelia.txt

    log "Phonon $PHONON_TAG: PhononCore (iPhone) from the release; ptts.h from its source"
    download "PhononCore-$PHONON_TAG.xcframework.zip" \
        "https://github.com/gradium-ai/xn-ptts/releases/download/$PHONON_TAG/PhononCore.xcframework.zip" "$PHONON_ZIP_SHA"
    unzip -q -o "$DL/PhononCore-$PHONON_TAG.xcframework.zip" 'PhononCore.xcframework/ios-arm64/*' -d "$t"
    for p in $(pinned ./phonon/ios/libptts_ffi.a) $(pinned ./phonon/ios/Headers/); do
        put "$t/PhononCore.xcframework/ios-arm64/${p#./phonon/ios/}" "$p"
    done
    get "https://raw.githubusercontent.com/gradium-ai/xn-ptts/$PHONON_COMMIT/ptts-ffi/include/ptts.h" ./phonon/android/ptts.h
    log "Phonon: the 40M multilingual model at $PHONON_REV (Android's CPU engine loads the q8_0 GGUF)"
    for p in $(pinned ./phonon/android/phonon-40m-multilingual/); do
        get "https://huggingface.co/$PHONON_MODEL/resolve/$PHONON_REV/${p##*/}" "$p" hf
    done
    # The checkpoint the Core ML export starts from: the same config, tokenizer and voice, and the full-precision weights
    local ck=phonon-40m-multilingual-checkpoint
    download "$ck/model.safetensors" "https://huggingface.co/$PHONON_MODEL/resolve/$PHONON_REV/model.safetensors" \
        "$PHONON_WEIGHTS_SHA" hf
    for f in config.json tokenizer.json default-voice.safetensors; do
        cp "$IN/phonon/android/phonon-40m-multilingual/$f" "$DL/$ck/$f"
    done

    log "Kokoro: $KOKORO from sherpa-onnx's releases"
    download "$KOKORO.tar.bz2" "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/$KOKORO.tar.bz2" "$KOKORO_SHA"
    for p in $(pinned ./kokoro/); do [[ "$p" == */lexicon-extra.txt ]] || k+=("$KOKORO/${p#./kokoro/}"); done
    tar xjf "$DL/$KOKORO.tar.bz2" -C "$t" "${k[@]}" || die "$KOKORO.tar.bz2 lacks some of: ${k[*]}"
    for p in $(pinned ./kokoro/); do
        f="${p#./kokoro/}"
        if [[ "$f" == lexicon-extra.txt ]]; then put "$HERE/lexicon-extra.txt" "$p"; else put "$t/$KOKORO/$f" "$p"; fi
    done

    log "sherpa-onnx $SHERPA_TAG: its C header and Android release; ONNX Runtime $ORT_VERSION for iPhone"
    get "https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/$SHERPA_COMMIT/sherpa-onnx/c-api/c-api.h" \
        ./sherpa/include/sherpa-onnx/c-api/c-api.h
    download "sherpa-onnx-$SHERPA_TAG-android.tar.bz2" \
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/$SHERPA_TAG/sherpa-onnx-$SHERPA_TAG-android.tar.bz2" \
        "$SHERPA_ANDROID_SHA"
    tar xjf "$DL/sherpa-onnx-$SHERPA_TAG-android.tar.bz2" -C "$t" ./jniLibs/arm64-v8a
    for p in $(pinned ./sherpa/android/); do put "$t/jniLibs/arm64-v8a/${p##*/}" "$p"; done
    download "onnxruntime-ios-$ORT_VERSION.zip" \
        "https://github.com/csukuangfj/onnxruntime-libs/releases/download/v$ORT_VERSION/onnxruntime-ios-static-xcframework-$ORT_VERSION.xcframework.zip" \
        "$ORT_SHA"
    unzip -q -o "$DL/onnxruntime-ios-$ORT_VERSION.zip" -d "$t/ort"
    f="$(find "$t/ort" -type d -path '*ios-arm64/onnxruntime.framework' | head -1)"
    [[ -n "$f" ]] || die "no ios-arm64/onnxruntime.framework in ONNX Runtime's zip"
    for p in $(pinned ./sherpa/ios/onnxruntime.framework/); do put "$f/${p#./sherpa/ios/onnxruntime.framework/}" "$p"; done

    log "nlohmann/json $JSON_VERSION"
    get "https://github.com/nlohmann/json/releases/download/$JSON_VERSION/json.hpp" ./json/nlohmann/json.hpp
    put "$HERE/sentences.txt" ./sentences.txt
}

# ---- the builds ----------------------------------------------------------------------------------------------------
# Each build maps its folders to fixed names (--remap-path-prefix, -ffile-prefix-map) and zeroes archive dates, so the
# bytes don't depend on where it ran.

check_build_tools() {   # before the downloads, which take minutes
    local ndk="${ANDROID_NDK:-${ANDROID_NDK_HOME:-}}"
    command -v rustup >/dev/null || die "--build needs rustup (rustup.rs, or brew install rustup)"
    command -v cmake >/dev/null || die "--build needs cmake"
    grep -qxF "Pkg.Revision = $NDK_VERSION" "$ndk/source.properties" 2>/dev/null || die "set ANDROID_NDK to the NDK $NDK_VERSION"
}

rust_toolchain() {
    export RUSTUP_TOOLCHAIN="$RUST"
    rustup toolchain install "$RUST" --profile minimal --target aarch64-linux-android >"$WORK/rust.log" 2>&1 \
        || die "rustup failed: $WORK/rust.log"
    [[ -x "$WORK/tools/bin/cargo-ndk" ]] || cargo install -q --root "$WORK/tools" --version "$CARGO_NDK" --locked cargo-ndk \
        >>"$WORK/rust.log" 2>&1 || die "cargo-ndk failed: $WORK/rust.log"
}

phonon_source() {
    local src="$WORK/xn-ptts"
    [[ -d "$src/.git" ]] || git -c advice.detachedHead=false clone -q --depth 1 --branch "$PHONON_TAG" \
        https://github.com/gradium-ai/xn-ptts.git "$src"
    [[ "$(git -C "$src" rev-parse HEAD)" == "$PHONON_COMMIT" ]] || die "xn-ptts $PHONON_TAG isn't $PHONON_COMMIT"
    [[ -z "$(git -C "$src" status --porcelain)" ]] || die "$src has local changes"
    [[ "$(sha "$src/android/build.sh")" == "$PHONON_ANDROID_SH" ]] || die "their android/build.sh changed: recheck the flags"
}

build_phonon_android() {
    local ndk="${ANDROID_NDK:-${ANDROID_NDK_HOME:-}}" remap
    log "Phonon: the Android library (arm64-v8a, API 26), Rust $RUST, cargo-ndk $CARGO_NDK, NDK $NDK_VERSION"
    remap="--remap-path-prefix=$WORK/xn-ptts=/xn-ptts --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"
    remap+=" --remap-path-prefix=$(rustc --print sysroot)=/rust"
    # RUSTFLAGS and CARGO_ENCODED_RUSTFLAGS unset, not empty: set at all, even empty, they replace the target's flags
    (cd "$WORK/xn-ptts" && env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS PATH="$WORK/tools/bin:$PATH" \
        ANDROID_NDK_HOME="$ndk" CARGO_TARGET_DIR="$WORK/target" \
        CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="$PHONON_RUSTFLAGS $remap" \
        cargo ndk -t arm64-v8a --platform 26 build --release --locked -p ptts-ffi) >"$WORK/phonon-android.log" 2>&1 \
        || die "Phonon's Android build failed: $WORK/phonon-android.log"
    local so="$WORK/target/aarch64-linux-android/release/libptts_ffi.so" bin
    bin="$(echo "$ndk"/toolchains/llvm/prebuilt/*/bin)"
    # Their flags took: stripped (strip=symbols), dotprod code (+dotprod), 16 KB pages; and no folder of this machine
    [[ "$("$bin/llvm-nm" "$so" 2>&1)" == *"no symbols"* ]] || die "$so has symbols: Phonon's RUSTFLAGS didn't apply"
    [[ "$("$bin/llvm-objdump" -d --no-show-raw-insn "$so" | grep -cw sdot || true)" -gt 0 ]] || die "$so: no dotprod code"
    "$bin/llvm-readelf" -lW "$so" | awk '$1 == "LOAD" { n++; if ($NF != "0x4000") bad = 1 } END { exit bad || !n }' \
        || die "$so: LOAD segments not 16 KB aligned"
    ! strings "$so" | grep -qF "$HOME" || die "$so holds paths of this machine: the remapping didn't apply"
    mkdir -p "$IN/phonon/android"
    cp "$so" "$IN/phonon/android/"
}

export_phonon_coreml() {
    local out="$IN/phonon/ios/phonon-40m-multilingual" ck="$DL/phonon-40m-multilingual-checkpoint"
    [[ -f "$ck/model.safetensors" && -f "$ck/config.json" ]] || die "no $ck: fetch.sh --download first"
    log "Phonon: its Core ML exporter, then the 40M multilingual model"
    (cd "$WORK/xn-ptts" && CARGO_TARGET_DIR="$WORK/target" cargo build --release --locked -p ptts --example export_coreml) \
        >"$WORK/phonon-exporter.log" 2>&1 || die "the exporter's build failed: $WORK/phonon-exporter.log"
    rm -rf "$out" && mkdir -p "$(dirname "$out")"
    "$WORK/target/release/examples/export_coreml" --model "$ck" "$out" >"$WORK/phonon-export.log" 2>&1 \
        || die "the export failed: $WORK/phonon-export.log"
}

build_sherpa_ios() {
    local S="$WORK/sherpa"
    log "sherpa-onnx $SHERPA_TAG for iPhone, on ONNX Runtime $ORT_VERSION"
    [[ -d "$S/src/.git" ]] || git -c advice.detachedHead=false clone -q --depth 1 --branch "$SHERPA_TAG" \
        https://github.com/k2-fsa/sherpa-onnx.git "$S/src"
    [[ "$(git -C "$S/src" rev-parse HEAD)" == "$SHERPA_COMMIT" ]] || die "sherpa-onnx $SHERPA_TAG isn't $SHERPA_COMMIT"
    [[ -f "$DL/onnxruntime-ios-$ORT_VERSION.zip" ]] || die "no ONNX Runtime download: fetch.sh --download first"
    rm -rf "$S/ort" "$S/os64" && mkdir -p "$S/ort" && unzip -q "$DL/onnxruntime-ios-$ORT_VERSION.zip" -d "$S/ort"
    export SHERPA_ONNXRUNTIME_LIB_DIR="$S/ort/onnxruntime.xcframework/ios-arm64"
    export SHERPA_ONNXRUNTIME_INCLUDE_DIR="$SHERPA_ONNXRUNTIME_LIB_DIR/onnxruntime.framework/Headers"
    local map="-ffile-prefix-map=$S=/sherpa"
    ZERO_AR_DATE=1 cmake -S "$S/src" -B "$S/os64" -DCMAKE_TOOLCHAIN_FILE="$S/src/toolchains/ios.toolchain.cmake" \
        -DPLATFORM=OS64 -DENABLE_BITCODE=0 -DENABLE_ARC=1 -DENABLE_VISIBILITY=0 -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="$map" -DCMAKE_CXX_FLAGS="$map" \
        -DCMAKE_INSTALL_PREFIX="$S/install" -DBUILD_SHARED_LIBS=OFF -DSHERPA_ONNX_ENABLE_PYTHON=OFF \
        -DSHERPA_ONNX_ENABLE_BINARY=OFF -DSHERPA_ONNX_ENABLE_TESTS=OFF -DSHERPA_ONNX_ENABLE_CHECK=OFF \
        -DSHERPA_ONNX_ENABLE_PORTAUDIO=OFF -DSHERPA_ONNX_ENABLE_JNI=OFF -DSHERPA_ONNX_ENABLE_C_API=ON \
        -DSHERPA_ONNX_ENABLE_WEBSOCKET=OFF -DDEPLOYMENT_TARGET=13.0 >"$WORK/sherpa-configure.log" 2>&1 \
        || die "sherpa-onnx configure failed: $WORK/sherpa-configure.log"
    ZERO_AR_DATE=1 cmake --build "$S/os64" -j 8 >"$WORK/sherpa-build.log" 2>&1 \
        || die "sherpa-onnx build failed: $WORK/sherpa-build.log"
    mkdir -p "$IN/sherpa/ios"
    (cd "$S/os64/lib" && ZERO_AR_DATE=1 libtool -static -D -o "$IN/sherpa/ios/libsherpa-onnx.a" $(ls *.a | sort)) 2>/dev/null
}

do_build() {
    mkdir -p "$WORK" && WORK="$(cd "$WORK" && pwd)"
    rust_toolchain
    phonon_source
    build_phonon_android
    export_phonon_coreml
    build_sherpa_ios
}

# ---- the check -----------------------------------------------------------------------------------------------------
check() {   # every pinned file right, nothing else (pins.py: five files of the Core ML export are pinned by a form)
    [[ -d "$IN" ]] || die "no $IN: fetch.sh first"
    python3 -I "$HERE/pins.py" check "$IN" || die "the inputs in $IN aren't version 2's (above)"
    log "all $(wc -l <"$PINS" | tr -d ' ') files in $IN are version 2's: build.sh next"
}

case "${1:-}" in
    "") check_build_tools; do_download; do_build; check ;;
    --download) do_download ;;
    --build) check_build_tools; do_build ;;
    --check) check ;;
    *) sed -n '3,/^set -eu/p' "$0" | sed '$d' >&2; exit 2 ;;
esac
