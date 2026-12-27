#!/usr/bin/env bash
#
# build.sh - the device benchmark's apps, version 2 (README.md): NeuTTS built from this checkout, Phonon and Kokoro
# from the inputs fetch.sh fetched (checked against inputs.sha256 first), all three in one app per platform.
#
#   build.sh [android] [ios]     (default both), into $BENCH_HOME/pkg/<platform>/, with cases.json (the case list it
#                                carries) and MANIFEST.txt (what it was built from):
#     android   TTSBench.apk (the app: every engine's libraries and models) and TTSBench-test.apk (the
#               instrumentation test that runs the cases): run-android.sh installs both, as would a device cloud
#     ios       TTSBench.ipa and TTSBenchUITests.ipa (for a device cloud, which signs them), and Products/ (xcodebuild's
#               own, with the .xctestrun file) for run-ios.sh. Signed only when DEVELOPMENT_TEAM is set
#
# Environment: BENCH_HOME (default build/device-bench in this repository); RUN_ID, the token in each row (default
# <platform>-<UTC time>); TTSBENCH_ENGINES, to carry only some engines' cases (cases.py); ANDROID_HOME (the Android SDK) and ANDROID_NDK (README.md: which version); DEVELOPMENT_TEAM, an
# Apple team id to sign the iPhone apps with (automatic signing), for run-ios.sh on your own iPhone.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME="$(cd "$HERE/../.." && pwd)"
ROOT="$(cd "$RUNTIME/.." && pwd)"
BENCH_HOME="${BENCH_HOME:-$ROOT/build/device-bench}"
IN="$BENCH_HOME/inputs"
W="$BENCH_HOME/work"
APP_ID="ai.neuphonic.tts.bench"
PHONON=phonon-40m-multilingual

die() { printf 'build.sh: %s\n' "$*" >&2; exit 1; }
log() { printf '== %s %s\n' "$(date -u +%T)" "$*"; }
clone() { cp -cR "$@" 2>/dev/null || cp -R "$@"; }   # APFS clones where it can: the models are large
manifest() { (cd "$1" && find . -type f ! -name MANIFEST.txt -print0 | sort -z | xargs -0 shasum -a 256 >MANIFEST.txt); }

# What NeuTTS was built from: the commit, and how many of the runtime's files differ from it.
engine_id() {
    local dirty
    git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1 || { echo "neutts $(cat "$RUNTIME/VERSION"), not a git checkout"; return; }
    dirty="$(git -C "$ROOT" status --porcelain -- runtime ':!runtime/bench' | wc -l | tr -d ' ')"
    echo "neutts $(tr -d '[:space:]' <"$RUNTIME/VERSION") at $(git -C "$ROOT" rev-parse HEAD)$([[ $dirty == 0 ]] || echo " + $dirty changed files")"
}

# finish PLATFORM CASES FILE...: the package, into place at once
finish() {
    local plat="$1" cases="$2" p="$BENCH_HOME/pkg/$1" new="$BENCH_HOME/pkg/.$1.new"
    shift 2
    rm -rf "$new" && mkdir -p "$new"
    clone "$@" "$new/"
    cp "$cases" "$new/cases.json"
    {
        echo "tts-device-bench/2 $plat, built $(date -u +%FT%TZ)"
        echo "engine: $(engine_id)"
        echo "inputs: inputs.sha256 = $(shasum -a 256 <"$HERE/inputs.sha256" | cut -c1-16)"
        (cd "$new" && find . -maxdepth 1 -type f ! -name MANIFEST.txt | sort | sed 's|^\./||' | xargs shasum -a 256)
    } >"$new/MANIFEST.txt"
    rm -rf "$p" && mv "$new" "$p"
    cat "$p/MANIFEST.txt"
}

# data DIR PLATFORM: what the app carries as ttsbench-data/ (every engine's models, the voice, the sentences)
data() {
    local d="$1" plat="$2"
    rm -rf "$d" && mkdir -p "$d/neutts/models" "$d/phonon"
    if [[ "$plat" == android ]]; then
        clone "$IN"/neutts/models/neutts-*.gguf "$d/neutts/models/"
        clone "$W/neutts-android/neutts-data" "$d/neutts/"   # the text front-end's data (in the framework on iPhone)
    else
        clone "$IN"/neutts/models/neutts-* "$d/neutts/models/"   # and the Neural Engine models beside them
    fi
    clone "$IN/neutts/voice" "$d/neutts/"
    clone "$IN/phonon/$plat/$PHONON" "$d/phonon/"
    clone "$IN/kokoro" "$d/"
    cp "$IN/sentences.txt" "$d/"
    find "$d" -name .DS_Store -delete
    manifest "$d"
}

android() {
    local stage="$W/android-stage" g="$HERE/android/TTSBench" apk signer
    export ANDROID_HOME="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
    export ANDROID_NDK="${ANDROID_NDK:-${ANDROID_NDK_HOME:-}}"
    [[ -n "$ANDROID_NDK" ]] || die "set ANDROID_NDK (README.md: which version)"
    log "android: NeuTTS (runtime/scripts/build_android.sh)"
    "$RUNTIME/scripts/build_android.sh" --abi arm64-v8a --out "$W/neutts-android"
    log "android: the benchmark executable"
    NEUTTS_DIST="$W/neutts-android" INPUTS="$IN" OUT="$W/android-jni" "$HERE/android/build.sh"
    log "android: the data"
    rm -rf "$stage" && mkdir -p "$stage/assets" "$stage/test-assets"
    data "$stage/assets/ttsbench-data" android
    python3 -I "$HERE/cases.py" android "$RUN_ID_ANDROID" >"$W/cases-android.json"
    cp "$W/cases-android.json" "$stage/test-assets/ttsbench-cases.json"
    log "android: the app and its test (Gradle)"
    "$g/gradlew" -p "$g" --project-cache-dir "$W/gradle-cache" --console=plain -q \
        -PttsbenchAssets="$stage/assets" -PttsbenchJni="$W/android-jni" -PttsbenchTestAssets="$stage/test-assets" \
        -PttsbenchAppId="$APP_ID" assembleDebug assembleDebugAndroidTest >"$W/gradle.log" 2>&1 \
        || die "the Android build failed: $W/gradle.log"
    apk="$ROOT/build/device-bench/gradle/app/outputs/apk"   # android/TTSBench/build.gradle's build folder
    cp "$apk/debug/app-debug.apk" "$W/TTSBench.apk"
    cp "$apk/androidTest/debug/app-debug-androidTest.apk" "$W/TTSBench-test.apk"
    signer="$(ls -d "$ANDROID_HOME"/build-tools/*/ | sort -V | tail -1)apksigner"
    [[ "$("$signer" verify --print-certs "$W/TTSBench.apk" | grep -m1 SHA-256)" == \
       "$("$signer" verify --print-certs "$W/TTSBench-test.apk" | grep -m1 SHA-256)" ]] \
        || die "the app and its test are signed differently: Android refuses the pair"
    rm -rf "$stage"   # Gradle keeps its own copies of the assets
    finish android "$W/cases-android.json" "$W/TTSBench.apk" "$W/TTSBench-test.apk"
}

ios() {
    local deps="$W/deps" d="$W/data-ios" dd="$W/derived-data" p sign=(CODE_SIGNING_ALLOWED=NO) app
    log "ios: NeuTTS (runtime/scripts/build_apple.sh)"
    "$RUNTIME/scripts/build_apple.sh" --slices ios --out "$W/neutts-apple"
    rm -rf "$deps" && mkdir -p "$deps/neutts" "$deps/phonon" "$deps/sherpa"
    clone "$W/neutts-apple/NeuTTS.xcframework/ios-arm64/NeuTTS.framework" "$deps/neutts/"
    cp "$IN/phonon/ios/libptts_ffi.a" "$deps/phonon/"
    clone "$IN/phonon/ios/Headers" "$deps/phonon/"
    cp "$IN/sherpa/ios/libsherpa-onnx.a" "$deps/sherpa/"
    clone "$IN/sherpa/ios/onnxruntime.framework" "$IN/sherpa/include" "$deps/sherpa/"
    log "ios: the data"
    data "$d" ios
    python3 -I "$HERE/cases.py" ios "$RUN_ID_IOS" >"$W/cases-ios.json"
    [[ -n "${DEVELOPMENT_TEAM:-}" ]] && sign=(-allowProvisioningUpdates DEVELOPMENT_TEAM="$DEVELOPMENT_TEAM")
    log "ios: the app and its XCUITest runner ($([[ -n ${DEVELOPMENT_TEAM:-} ]] && echo "signed by $DEVELOPMENT_TEAM" || echo unsigned))"
    rm -rf "$dd"
    xcodebuild -project "$HERE/ios/TTSBench.xcodeproj" -scheme TTSBench -configuration Release \
        -destination 'generic/platform=iOS' -derivedDataPath "$dd" "${sign[@]}" \
        TTSBENCH_APP_ID="$APP_ID" TTSBENCH_DEPS="$deps" TTSBENCH_DATA_DIR="$d" TTSBENCH_CASES="$W/cases-ios.json" \
        build-for-testing >"$W/xcodebuild.log" 2>&1 || die "the iPhone build failed: $W/xcodebuild.log"
    p="$dd/Build/Products/Release-iphoneos"
    for app in TTSBench TTSBenchUITests-Runner; do   # zipped as device clouds take them
        rm -rf "$W/ipa" && mkdir -p "$W/ipa/Payload"
        clone "$p/$app.app" "$W/ipa/Payload/"
        rm -f "$W/${app%-Runner}.ipa"
        (cd "$W/ipa" && zip -qry1 "$W/${app%-Runner}.ipa" Payload)
    done
    rm -rf "$W/ipa"
    finish ios "$W/cases-ios.json" "$W/TTSBench.ipa" "$W/TTSBenchUITests.ipa"
    clone "$dd/Build/Products" "$BENCH_HOME/pkg/ios/"   # the .xctestrun and the apps, for run-ios.sh
}

[[ -f "$RUNTIME/third_party/ggml/CMakeLists.txt" ]] || die "no ggml: git submodule update --init runtime/third_party/ggml"
"$HERE/fetch.sh" --check
stamp="$(date -u +%Y%m%dT%H%MZ)"
RUN_ID_ANDROID="${RUN_ID:-android-$stamp}"
RUN_ID_IOS="${RUN_ID:-ios-$stamp}"
mkdir -p "$W"
for x in ${*:-android ios}; do
    case "$x" in android) android ;; ios) ios ;; *) die "android or ios, not $x" ;; esac
done
log "BUILD-OK"
