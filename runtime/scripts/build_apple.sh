#!/usr/bin/env bash
# build_apple.sh - NeuTTS.xcframework: the C API (neutts.h, Swift module NeuTTS) as a dynamic framework per Apple slice,
# exporting only the neutts_* API, with the text front-end's data inside (the folder neutts_options.data_dir names).
#
#   scripts/build_apple.sh [--slices "macos ios ios-sim"] [--out dist/apple]     # on a Mac with Xcode
#
# Slices: macos (arm64, macOS 13+), ios (arm64 iPhone and iPad, iOS 16+), ios-sim (arm64 simulator on Apple silicon).
# ios and ios-sim hold ggml's CPU code three times, once per CPU tier, and src/runtime/src/cpu_variants.c runs the
# newest tier the chip supports:
#   baseline  armv8-a                   any arm64 chip
#   a11       armv8.2-a+fp16            Apple A11 and later
#   a13       armv8.2-a+fp16+dotprod    Apple A13 and later; int8 matrix instructions (i8mm) are picked at run time
# NEUTTS_CPU_TIER=<tier> in the environment forces a tier the chip supports, for testing. The macos slice is built for
# the M1 and later, whose features are a13's and more.
#
# Each framework, and <out> beside the XCFramework, holds LICENSE, THIRD_PARTY_NOTICES.md and licenses/.
# Each slice's ICU is built on first use (src/runtime/text/icu/build_icu.sh, into build-icu/). The framework's
# data folder: Bundle(for:) / Bundle(identifier: "com.neuphonic.NeuTTS"), path(forResource: "neutts-data", ofType: nil).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAME=NeuTTS
VERSION="$(tr -d '[:space:]' < "$ROOT/VERSION")"
SLICES="macos ios ios-sim"
OUT="$ROOT/dist/apple"
BUILD="$ROOT/build-apple"
MACOS_MIN=13.0
IOS_MIN=16.0
export ICU_WORK_DIR="${ICU_WORK_DIR:-$ROOT/build-icu}"
TIERS=("baseline:" "a11:armv8.2-a+fp16" "a13:armv8.2-a+fp16+dotprod")   # src/runtime/src/cpu_variants.c's
# The usage report (README.md, "Telemetry"): NEUTTS_OFFICIAL_BUILD=ON only for Neuphonic's releases;
# NEUTTS_TELEMETRY_URL, where the framework sends the reports (empty: its layer never starts).
# It, NEUTTS_TELEMETRY_DEFAULT and NEUTTS_TELEMETRY_FIELDS override CMakeLists.txt's when set (the URL also when
# empty); unset, CMakeLists.txt's apply, also in a build folder kept from an earlier run (-U drops its cached value).
OFFICIAL="${NEUTTS_OFFICIAL_BUILD:-OFF}"
TELEMETRY_SET=()
if [[ -n "${NEUTTS_TELEMETRY_URL+set}" ]]; then
    TELEMETRY_SET+=("-DNEUTTS_TELEMETRY_URL=$NEUTTS_TELEMETRY_URL")
else
    TELEMETRY_SET+=("-UNEUTTS_TELEMETRY_URL")
fi
for setting in NEUTTS_TELEMETRY_DEFAULT NEUTTS_TELEMETRY_FIELDS; do
    if [[ -n "${!setting:-}" ]]; then TELEMETRY_SET+=("-D$setting=${!setting}"); else TELEMETRY_SET+=("-U$setting"); fi
done

die() { printf 'build_apple.sh: %s\n' "$*" >&2; exit 1; }
log() { printf '== %s\n' "$*" >&2; }

while (($#)); do
    case "$1" in
        --slices) SLICES="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        *) die "unknown argument: $1" ;;
    esac
done
[[ "$(uname -s)" == Darwin ]] || die "Apple slices build on a Mac"
GEN=(); command -v ninja >/dev/null 2>&1 && GEN=(-G Ninja)
JOBS="$(sysctl -n hw.ncpu)"

run() {   # run <log> <command...>: quiet unless it fails
    local logf="$1"; shift
    "$@" > "$logf" 2>&1 || { tail -30 "$logf" >&2; die "failed: $* (log: $logf)"; }
}

seal_tier() {   # seal_tier <libggml-cpu.a> <tier> <sealed .o> <sdk>: one object whose only global is ggml_backend_cpu_reg__<tier>
    local lib="$1" tier="$2" obj="$3" sdk="$4" leaked
    xcrun -sdk "$sdk" clang -arch arm64 -nostdlib -r -Wl,-force_load,"$lib" \
        -Wl,-alias,_ggml_backend_cpu_reg,_ggml_backend_cpu_reg__"$tier" \
        -Wl,-exported_symbol,_ggml_backend_cpu_reg__"$tier" -o "$obj"
    [[ "$(nm -g --defined-only "$obj" | awk '{print $3}')" == "_ggml_backend_cpu_reg__$tier" ]] ||
        die "tier $tier: the sealed object exports more than _ggml_backend_cpu_reg__$tier"
    leaked="$(comm -12 <(nm -u "$obj" | sort -u) <(nm -g --defined-only "$lib" 2>/dev/null | awk 'NF == 3 {print $3}' | sort -u))"
    [[ -z "$leaked" ]] || die "tier $tier: the sealed object needs ggml CPU symbols from outside itself: $leaked"
    # No code of a tier may run unless the tier is picked: a static constructor would run on any chip.
    if otool -l "$obj" | grep -qE 'sectname (__mod_init_func|__init_offsets)'; then die "tier $tier: has static constructors"; fi
}

assemble_framework() {   # assemble_framework <framework dir> <slice> <min> <binary> <data dir>
    local fw="$1" slice="$2" min="$3" bin="$4" data="$5" root res plist supported dtplatform family=""
    rm -rf "$fw"
    case "$slice" in
        macos)
            mkdir -p "$fw/Versions/A/Headers" "$fw/Versions/A/Modules" "$fw/Versions/A/Resources"
            ln -sf A "$fw/Versions/Current"
            for d in Headers Modules Resources; do ln -sf "Versions/Current/$d" "$fw/$d"; done
            ln -sf "Versions/Current/$NAME" "$fw/$NAME"
            root="$fw/Versions/A"; res="$root/Resources"; plist="$res/Info.plist"
            supported=MacOSX; dtplatform=macosx ;;
        ios | ios-sim)
            mkdir -p "$fw/Headers" "$fw/Modules"
            root="$fw"; res="$fw"; plist="$fw/Info.plist"
            if [[ "$slice" == ios ]]; then supported=iPhoneOS; dtplatform=iphoneos
            else supported=iPhoneSimulator; dtplatform=iphonesimulator; fi
            family='    <key>UIDeviceFamily</key>
    <array>
        <integer>1</integer>
        <integer>2</integer>
    </array>
' ;;
    esac
    cp "$bin" "$root/$NAME"
    cp "$ROOT/include/neutts.h" "$root/Headers/"
    cat > "$root/Modules/module.modulemap" <<EOF
framework module $NAME {
    umbrella header "neutts.h"
    export *
}
EOF
    cp -R "$data" "$res/neutts-data"
    cp "$ROOT/apple/PrivacyInfo.xcprivacy" "$res/"   # what the usage report collects, for the app's privacy report
    cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$res/"   # the notices ship in every app that embeds it
    cp -R "$ROOT/licenses" "$res/"
    cat > "$plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>$NAME</string>
    <key>CFBundleIdentifier</key>
    <string>com.neuphonic.$NAME</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>$NAME</string>
    <key>CFBundlePackageType</key>
    <string>FMWK</string>
    <key>CFBundleShortVersionString</key>
    <string>$VERSION</string>
    <key>CFBundleVersion</key>
    <string>$VERSION</string>
    <key>MinimumOSVersion</key>
    <string>$min</string>
    <key>CFBundleSupportedPlatforms</key>
    <array>
        <string>$supported</string>
    </array>
${family}    <key>DTPlatformName</key>
    <string>$dtplatform</string>
</dict>
</plist>
EOF
    codesign --force --sign - --timestamp=none "$fw" >/dev/null   # ad hoc; the app signs it again when it embeds it
}

XCARGS=()
for slice in $SLICES; do
    case "$slice" in
        macos)   sdk=macosx;          sys=();                      min="$MACOS_MIN"; icu=macos
                 install="@rpath/$NAME.framework/Versions/A/$NAME" ;;
        ios)     sdk=iphoneos;        sys=(-DCMAKE_SYSTEM_NAME=iOS); min="$IOS_MIN";   icu=ios
                 install="@rpath/$NAME.framework/$NAME" ;;
        ios-sim) sdk=iphonesimulator; sys=(-DCMAKE_SYSTEM_NAME=iOS); min="$IOS_MIN";   icu=ios-sim
                 install="@rpath/$NAME.framework/$NAME" ;;
        *) die "unknown slice: $slice (macos, ios, ios-sim)" ;;
    esac
    xcrun --sdk "$sdk" --show-sdk-path >/dev/null 2>&1 || die "no $sdk SDK: install Xcode's platform for $slice"
    if [[ ! -f "$ICU_WORK_DIR/$icu-trimmed/lib/libicuuc.a" ]]; then
        log "$slice: ICU"
        # The variable: the macOS one, which the iOS ones build too for its tools, would be for this Mac's own version.
        MACOSX_DEPLOYMENT_TARGET="$MACOS_MIN" "$ROOT/src/runtime/text/icu/build_icu.sh" --target "$icu"
    fi
    icu_min="$(otool -l "$ICU_WORK_DIR/$icu-trimmed/lib/libicuuc.a" | awk '$1 == "minos" && !m { m = $2 } END { print m }')"
    [[ "$(printf '%s\n' "$min" "$icu_min" | sort -V | tail -1)" == "$min" ]] ||
        die "$slice: $ICU_WORK_DIR/$icu-trimmed was built for version $icu_min, newer than $min: remove it, or set ICU_WORK_DIR to another folder"
    dir="$BUILD/$slice"
    configure() {   # configure <build dir> <C flags> [CMake options]: -g for the dSYM, which changes no code
        local d="$1" cflags="$2"; shift 2
        mkdir -p "$BUILD"
        run "$d.configure.log" cmake -S "$ROOT" -B "$d" ${GEN[@]+"${GEN[@]}"} -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_C_FLAGS="$cflags" -DCMAKE_CXX_FLAGS=-g ${sys[@]+"${sys[@]}"} -DCMAKE_OSX_SYSROOT="$sdk" \
            -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET="$min" \
            -DNORMALISER_ICU_PREFIX="$ICU_WORK_DIR/$icu-trimmed" "$@"
    }
    tiers=()
    if [[ "$slice" != macos ]]; then
        mkdir -p "$dir-tiers"
        for v in "${TIERS[@]}"; do
            tier="${v%%:*}" march="${v#*:}"
            log "$slice: ggml's CPU code for tier $tier (${march:-armv8-a})"
            # -fno-common, or ggml's tables stay common symbols that the sealing can't make local
            configure "$dir-cpu-$tier" "-g -fno-common" -DGGML_CPU_ARM_ARCH="$march" -DNEUTTS_CLI=OFF
            run "$dir-cpu-$tier.build.log" cmake --build "$dir-cpu-$tier" --target ggml-cpu -j "$JOBS"
            lib="$(find "$dir-cpu-$tier" -name libggml-cpu.a | head -1)"
            [[ -n "$lib" ]] || die "tier $tier: no libggml-cpu.a"
            seal_tier "$lib" "$tier" "$dir-tiers/cpu_$tier.o" "$sdk"
            tiers+=("$dir-tiers/cpu_$tier.o")
        done
    fi
    log "$slice: $NAME.framework"
    list="$(IFS=';'; echo "${tiers[*]+"${tiers[*]}"}")"
    configure "$dir" -g -DNEUTTS_SHARED=ON -DNEUTTS_CLI=OFF -DNEUTTS_CPU_TIERS="$list" \
        -DNEUTTS_OFFICIAL_BUILD="$OFFICIAL" \
        ${TELEMETRY_SET[@]+"${TELEMETRY_SET[@]}"}
    run "$dir.build.log" cmake --build "$dir" --target neutts -j "$JOBS"
    bin="$dir/$NAME"
    cp "$dir/libneutts.dylib" "$bin"
    install_name_tool -id "$install" "$bin"
    rm -rf "$bin.dSYM"
    dsymutil "$bin" -o "$bin.dSYM"
    rm -rf "$dir"-cpu-*   # the tiers' builds: dsymutil has read their debug information
    strip -x "$bin"
    exported="$(diff <(nm -gU "$bin" | awk '{print substr($3, 2)}' | sort) <(sed -n 's/^NEUTTS_API .*[ *]\(neutts_[a-z_]*\)(.*/\1/p' "$ROOT/include/neutts.h" | sort) || true)"
    [[ -z "$exported" ]] || die "$slice: the exports aren't include/neutts.h's API: $(echo "$exported" | tr '\n' ' ')"
    assemble_framework "$dir/$NAME.framework" "$slice" "$min" "$bin" "$dir/neutts-data"
    XCARGS+=(-framework "$dir/$NAME.framework" -debug-symbols "$bin.dSYM")
    log "$slice: $(du -h "$bin" | cut -f1) binary${tiers[*]+ with CPU tiers}"
done

log "$NAME.xcframework"
mkdir -p "$OUT"
rm -rf "$OUT/$NAME.xcframework"
run "$BUILD/xcframework.log" xcodebuild -create-xcframework "${XCARGS[@]}" -output "$OUT/$NAME.xcframework"
cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$OUT/"
mkdir -p "$OUT/licenses"
cp -R "$ROOT/licenses/." "$OUT/licenses/"
log "wrote $OUT/$NAME.xcframework ($(du -sh "$OUT/$NAME.xcframework" | cut -f1); slices: $SLICES)"
