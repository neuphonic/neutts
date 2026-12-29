#!/usr/bin/env bash
# build_android.sh - NeuTTS for Android: libneutts.so per ABI, exporting only the neutts_* API, and neutts.aar, which
# carries it for Gradle as a prefab package (the C API in include/neutts.h) with the text front-end's data in assets/.
#
#   export ANDROID_NDK=/path/to/ndk     # r28 or newer, whose 16 KB page alignment Google Play requires
#   scripts/build_android.sh [--abi arm64-v8a[,armeabi-v7a,x86_64]] [--out dist/android]
#
# arm64-v8a holds ggml's CPU code three times, once per CPU tier, and src/runtime/src/cpu_variants.c runs the newest
# tier the phone supports, read from the kernel (HWCAP):
#   baseline  armv8-a                   any arm64 phone
#   a11       armv8.2-a+fp16            half-precision arithmetic
#   a13       armv8.2-a+fp16+dotprod    the int8 dot product too, with Arm's KleidiAI kernels for the int8 products (the
#                                       newest the CPU supports of dotprod, i8mm, SVE and SME, picked at run time)
# KleidiAI's source is downloaded, and checked against its checksum, on each build. It takes about 47 MB more memory on
# phones, and about 91 MB on phones with SME; NEUTTS_KLEIDIAI=OFF in this script's environment leaves it out.
# NEUTTS_CPU_TIER=<tier> in the environment forces a tier the CPU supports, for testing. Other ABIs get one copy, for
# the NDK's default CPU.
#
# Output in <out>: include/neutts.h, libs/<abi>/libneutts.so, neutts-data/ (the folder neutts_options.data_dir names),
# the licence and notices (LICENSE, THIRD_PARTY_NOTICES.md, licenses/) and neutts.aar, which has them in
# assets/neutts-licenses/, so that they ship in the app. Each ABI's ICU is built on first use
# (src/runtime/text/icu/build_icu.sh, into build-icu/).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(tr -d '[:space:]' < "$ROOT/VERSION")"
API="${ANDROID_API:-24}"
ABIS="arm64-v8a"
OUT="$ROOT/dist/android"
BUILD="$ROOT/build-android"
export ICU_WORK_DIR="${ICU_WORK_DIR:-$ROOT/build-icu}"
TIERS=("baseline:" "a11:armv8.2-a+fp16" "a13:armv8.2-a+fp16+dotprod")   # src/runtime/src/cpu_variants.c's

die() { printf 'build_android.sh: %s\n' "$*" >&2; exit 1; }
log() { printf '== %s\n' "$*" >&2; }

while (($#)); do
    case "$1" in
        --abi) ABIS="${2//,/ }"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        *) die "unknown argument: $1" ;;
    esac
done
NDK="${ANDROID_NDK:-${ANDROID_NDK_HOME:-}}"
[[ -n "$NDK" && -f "$NDK/build/cmake/android.toolchain.cmake" ]] || die "set ANDROID_NDK to an Android NDK (r28 or newer)"
NDK_MAJOR="$(sed -n 's/^Pkg.Revision *= *\([0-9]*\).*/\1/p' "$NDK/source.properties")"
[[ "$NDK_MAJOR" -ge 28 ]] || die "NDK r$NDK_MAJOR: r28 or newer is needed (16 KB pages)"
export ANDROID_NDK="$NDK" ANDROID_API="$API"
BIN="$(echo "$NDK"/toolchains/llvm/prebuilt/*/bin)"
[[ -x "$BIN/llvm-objcopy" ]] || die "no llvm-objcopy in $BIN"
GEN=(); command -v ninja >/dev/null 2>&1 && GEN=(-G Ninja)
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
# The AAR's Java (android/: the usage report's Android layer) compiles against the SDK's android.jar.
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$(cd "$NDK/../.." && pwd)}}"
ANDROID_JAR="$(ls -d "$SDK"/platforms/android-*/android.jar 2>/dev/null | sort -V | tail -1 || true)"
[[ -f "$ANDROID_JAR" ]] || die "no platforms/android-*/android.jar in $SDK: set ANDROID_HOME to an Android SDK with a platform installed"
command -v javac >/dev/null 2>&1 || die "javac (a JDK) is needed for the AAR's Java"
command -v zip >/dev/null 2>&1 || die "zip is needed to pack the AAR"
command -v python3 >/dev/null 2>&1 || die "python3 is needed to pack the AAR"
command -v cmake >/dev/null 2>&1 || die "CMake 3.20 or newer is needed"
KLEIDIAI="${NEUTTS_KLEIDIAI:-ON}"
[[ "$KLEIDIAI" == ON || "$KLEIDIAI" == OFF ]] || die "NEUTTS_KLEIDIAI must be ON or OFF, not '$KLEIDIAI'"
# The usage report (README.md, "Telemetry"): NEUTTS_OFFICIAL_BUILD=ON only for Neuphonic's releases;
# NEUTTS_TELEMETRY_URL, where the AAR sends the reports (empty: the AAR has no provider and does nothing).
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

icu_target() {
    case "$1" in
        arm64-v8a) echo android-arm64 ;;
        armeabi-v7a) echo android-armv7 ;;
        x86_64) echo android-x86_64 ;;
        *) die "unsupported ABI: $1 (arm64-v8a, armeabi-v7a, x86_64)" ;;
    esac
}

notices() {   # notices <dir>: the licence, the third-party notices and the licence texts they link to
    cp "$ROOT/LICENSE" "$ROOT/THIRD_PARTY_NOTICES.md" "$1/"
    cp -R "$ROOT/licenses" "$1/"
}

run() {   # run <log> <command...>: quiet unless it fails
    local logf="$1"; shift
    "$@" > "$logf" 2>&1 || { tail -30 "$logf" >&2; die "failed: $* (log: $logf)"; }
}

configure() {   # configure <build dir> <abi> [CMake options]
    local dir="$1" abi="$2"; shift 2
    mkdir -p "$(dirname "$dir")"
    run "$dir.configure.log" cmake -S "$ROOT" -B "$dir" ${GEN[@]+"${GEN[@]}"} -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI="$abi" -DANDROID_PLATFORM="$API" \
        -DNORMALISER_ICU_PREFIX="$ICU_WORK_DIR/$(icu_target "$abi")-trimmed" "$@"
}

add_library() {   # add_library <lib.a> <other.a>: the other library's objects go into the first
    printf 'create %s\naddlib %s\naddlib %s\nsave\nend\n' "$1.both" "$1" "$2" | "$BIN/llvm-ar" -M
    mv "$1.both" "$1"
}

seal_tier() {   # seal_tier <libggml-cpu.a> <tier> <sealed .a>: every symbol the library defines gets the suffix __<tier>
    local lib="$1" tier="$2" sealed="$3" syms="${3%.a}.syms"
    # The symbols it defines, and its COMDAT groups' signatures (an inline function's group can be named by a symbol
    # nothing defines): renamed too, or the linker would keep one copy of such a group for all the tiers.
    { "$BIN/llvm-nm" -g --defined-only "$lib" 2>/dev/null | awk 'NF == 3 {print $3}'
      "$BIN/llvm-readelf" -g -W "$lib" 2>/dev/null | sed -n "s/^COMDAT group section \[ *[0-9]*\] \`[^']*' \[\(.*\)\].*/\1/p"
    } | sort -u | awk -v t="$tier" '{print $1, $1 "__" t}' > "$syms"
    "$BIN/llvm-objcopy" --redefine-syms="$syms" "$lib" "$sealed"
    if "$BIN/llvm-nm" -g --defined-only "$sealed" 2>/dev/null |
        awk -v t="__$tier" 'NF == 3 && substr($3, length($3) - length(t) + 1) != t' | grep -q .; then
        die "tier $tier: symbols left unsealed"
    fi
    # No code of a tier may run unless the tier is picked: a static constructor would run on any CPU.
    if "$BIN/llvm-objdump" -h "$sealed" | grep -qE '\.(init_array|ctors)'; then die "tier $tier: has static constructors"; fi
}

# ICU's first build downloads it and also builds it for this computer, with CC and CXX (default cc and c++).
for abi in $ABIS; do
    if [[ ! -f "$ICU_WORK_DIR/$(icu_target "$abi")-trimmed/lib/libicuuc.a" ]]; then
        for t in make curl unzip; do
            command -v "$t" >/dev/null 2>&1 || die "$t is needed to build ICU"
        done
        if [[ "$(uname -s)" != Darwin ]]; then
            for c in "${CC:-cc}" "${CXX:-c++}"; do
                command -v "${c%% *}" >/dev/null 2>&1 ||
                    die "ICU's build needs a C and C++ compiler for this computer: install GCC or clang, or set CC and CXX (CC=clang CXX=clang++)"
            done
        fi
    fi
done

rm -rf "$OUT"
mkdir -p "$OUT/include" "$OUT/libs"
cp "$ROOT/include/neutts.h" "$OUT/include/"
for abi in $ABIS; do
    icu="$ICU_WORK_DIR/$(icu_target "$abi")-trimmed"
    if [[ ! -f "$icu/lib/libicuuc.a" ]]; then
        log "$abi: ICU"
        # On a Mac this also builds ICU for the Mac, which build_apple.sh then uses: for its macOS 13
        MACOSX_DEPLOYMENT_TARGET=13.0 "$ROOT/src/runtime/text/icu/build_icu.sh" --target "$(icu_target "$abi")"
    fi
    dir="$BUILD/$abi"
    tiers=()
    if [[ "$abi" == arm64-v8a ]]; then
        mkdir -p "$dir-tiers"
        for v in "${TIERS[@]}"; do
            tier="${v%%:*}" march="${v#*:}"
            kai=OFF
            [[ "$tier" == a13 ]] && kai="$KLEIDIAI"   # its kernels need the int8 dot product
            log "$abi: ggml's CPU code for tier $tier (${march:-armv8-a})$([[ $kai == OFF ]] || echo ' with KleidiAI')"
            configure "$dir-cpu-$tier" "$abi" -DGGML_CPU_ARM_ARCH="$march" -DGGML_CPU_KLEIDIAI="$kai" -DNEUTTS_CLI=OFF
            run "$dir-cpu-$tier.build.log" cmake --build "$dir-cpu-$tier" --target ggml-cpu -j "$JOBS"
            lib="$(find "$dir-cpu-$tier" -name libggml-cpu.a | head -1)"
            [[ -n "$lib" ]] || die "tier $tier: no libggml-cpu.a"
            if [[ $kai == ON ]]; then
                kai_lib="$(find "$dir-cpu-$tier" -name libkleidiai.a | head -1)"
                [[ -n "$kai_lib" ]] || die "tier $tier: no libkleidiai.a"
                add_library "$lib" "$kai_lib"
            fi
            seal_tier "$lib" "$tier" "$dir-tiers/libggml-cpu-$tier.a"
            rm -rf "$dir-cpu-$tier"   # only the sealed library is needed
            tiers+=("$dir-tiers/libggml-cpu-$tier.a")
        done
    fi
    log "$abi: libneutts.so"
    list="$(IFS=';'; echo "${tiers[*]+"${tiers[*]}"}")"
    configure "$dir" "$abi" -DNEUTTS_SHARED=ON -DNEUTTS_CLI=ON -DNEUTTS_CPU_TIERS="$list" \
        -DNEUTTS_OFFICIAL_BUILD="$OFFICIAL" ${TELEMETRY_SET[@]+"${TELEMETRY_SET[@]}"}
    run "$dir.build.log" cmake --build "$dir" --target neutts neutts_telemetry neutts-cli -j "$JOBS"
    TELEMETRY_DEFAULT="$(sed -n 's/^NEUTTS_TELEMETRY_DEFAULT:STRING=//p' "$dir/CMakeCache.txt")"
    TELEMETRY_FIELDS="$(sed -n 's/^NEUTTS_TELEMETRY_FIELDS:STRING=//p' "$dir/CMakeCache.txt")"
    TELEMETRY_URL="$(sed -n 's/^NEUTTS_TELEMETRY_URL:STRING=//p' "$dir/CMakeCache.txt")"
    so="$dir/libneutts.so"
    [[ -f "$so" ]] || die "$abi: no $so"

    # include/neutts.h's API only; the AAR's Java calls libneutts_telemetry.so, whose one export is its JNI function.
    exported="$(diff <("$BIN/llvm-nm" -D --defined-only "$so" | awk '{print $3}' | sort) <(sed -n 's/^NEUTTS_API .*[ *]\(neutts_[a-z_]*\)(.*/\1/p' "$ROOT/include/neutts.h" | sort) || true)"
    [[ -z "$exported" ]] || die "$abi: libneutts.so's exports aren't include/neutts.h's API: $(echo "$exported" | tr '\n' ' ')"
    probe="$dir/libneutts_telemetry.so"
    [[ "$("$BIN/llvm-nm" -D --defined-only "$probe" | awk '{print $3}')" == Java_com_neuphonic_neutts_Telemetry_nativeReport ]] ||
        die "$abi: libneutts_telemetry.so must export only the AAR's JNI function"
    needed="$("$BIN/llvm-readelf" -d "$so" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | tr '\n' ' ')"
    for n in $needed $("$BIN/llvm-readelf" -d "$probe" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p'); do
        case "$n" in libc.so | libm.so | libdl.so | liblog.so) ;; *) die "$abi: libneutts.so or libneutts_telemetry.so needs $n" ;; esac
    done
    if [[ "$abi" == arm64-v8a || "$abi" == x86_64 ]]; then
        for f in "$so" "$probe"; do
            "$BIN/llvm-readelf" -l "$f" | awk '$1 == "LOAD" && $NF != "0x4000" {bad = 1} END {exit bad}' ||
                die "$abi: $(basename "$f") isn't aligned for 16 KB pages"
        done
    fi
    mkdir -p "$OUT/libs/$abi"
    "$BIN/llvm-strip" --strip-unneeded -o "$OUT/libs/$abi/libneutts.so" "$so"
    "$BIN/llvm-strip" --strip-unneeded -o "$OUT/libs/$abi/libneutts_telemetry.so" "$probe"
    [[ -d "$OUT/neutts-data" ]] || cp -R "$dir/neutts-data" "$OUT/neutts-data"
    log "$abi: $(du -h "$OUT/libs/$abi/libneutts.so" | cut -f1) libneutts.so${tiers[*]+ with CPU tiers}; needs $needed"
done

log "neutts.aar (prefab)"
stage="$BUILD/aar"
rm -rf "$stage"
mod="$stage/prefab/modules/neutts"
mkdir -p "$mod/include" "$stage/assets" "$stage/META-INF/com/android/build/gradle"
cp "$ROOT/include/neutts.h" "$mod/include/"
# The provider starts the usage report's layer as the app starts, only in AARs that report and have a URL. No
# INTERNET permission: an app without it sends nothing.
application=""
if [[ -n "$TELEMETRY_URL" && "$TELEMETRY_DEFAULT" != -1 ]]; then
    application="
    <application>
        <provider
            android:name=\"com.neuphonic.neutts.TelemetryProvider\"
            android:authorities=\"\${applicationId}.neutts-telemetry\"
            android:exported=\"false\">
            <meta-data android:name=\"com.neuphonic.neutts.telemetry_url\" android:value=\"$TELEMETRY_URL\" />
            <meta-data android:name=\"com.neuphonic.neutts.telemetry_fields\" android:value=\"$TELEMETRY_FIELDS\" />
        </provider>
    </application>"
fi
cat > "$stage/AndroidManifest.xml" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="com.neuphonic.neutts">
    <uses-sdk android:minSdkVersion="$API" />$application
</manifest>
EOF
log "usage report: default $TELEMETRY_DEFAULT, fields $TELEMETRY_FIELDS, URL ${TELEMETRY_URL:-none}${application:+, with its provider}"
echo '-keepclasseswithmembernames class com.neuphonic.neutts.Telemetry { native <methods>; }' > "$stage/proguard.txt"
printf 'aarFormatVersion=1.0\naarMetadataVersion=1.0\n' > "$stage/META-INF/com/android/build/gradle/aar-metadata.properties"
printf '{"schema_version": 2, "name": "neutts", "version": "%s", "dependencies": []}\n' "$VERSION" > "$stage/prefab/prefab.json"
printf '{"export_libraries": [], "android": {}}\n' > "$mod/module.json"
for abi in $ABIS; do
    d="$mod/libs/android.$abi"
    mkdir -p "$d"
    cp "$OUT/libs/$abi/libneutts.so" "$d/"
    # Not a prefab library: the app packages it as is, for the Java layer to load.
    mkdir -p "$stage/jni/$abi"
    cp "$OUT/libs/$abi/libneutts_telemetry.so" "$stage/jni/$abi/"
    printf '{"abi": "%s", "api": %s, "ndk": %s, "stl": "none", "static": false}\n' "$abi" "$API" "$NDK_MAJOR" > "$d/abi.json"
done
cp -R "$OUT/neutts-data" "$stage/assets/neutts-data"
mkdir -p "$stage/assets/neutts-licenses"
notices "$stage/assets/neutts-licenses"
notices "$OUT"
touch "$stage/R.txt"
classes="$BUILD/java-classes"
rm -rf "$classes"
mkdir -p "$classes"
run "$BUILD/javac.log" javac -source 8 -target 8 -Xlint:-options -bootclasspath "$ANDROID_JAR" -d "$classes" \
    "$ROOT"/android/java/com/neuphonic/neutts/*.java
python3 - "$stage/classes.jar" "$classes" <<'EOF'
import os, sys, zipfile
jar, root = sys.argv[1:3]
with zipfile.ZipFile(jar, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("META-INF/MANIFEST.MF", "Manifest-Version: 1.0\r\n\r\n")
    for d, _, files in sorted(os.walk(root)):
        for f in sorted(files):
            path = os.path.join(d, f)
            z.write(path, os.path.relpath(path, root))
EOF
(cd "$stage" && rm -f "$OUT/neutts.aar" && zip -qrX "$OUT/neutts.aar" .)
log "wrote $OUT: include/, libs/ ($ABIS), neutts-data/, neutts.aar ($(du -h "$OUT/neutts.aar" | cut -f1))"
