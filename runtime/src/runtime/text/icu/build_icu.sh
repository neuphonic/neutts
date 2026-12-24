#!/usr/bin/env bash
# Builds ICU for the normaliser as static libraries with the data compiled in,
# by default trimmed to what the normaliser uses (icu/filter.json). See
# icu/README.md for what is kept and how it is checked.
#
#   icu/build_icu.sh [--target T] [--variant V] [--jobs N]
#
#   --target   macos (default on a Mac), linux (default on Linux), ios, ios-sim,
#              android-arm64, android-armv7, android-x86_64
#   --variant  trimmed (default)  data cut down by icu/filter.json
#              full               all of ICU's data, for comparison
#              trace              all data, and ICU's data tracing on, for
#                                 icu/check_trimmed_icu.py trace
#
# Output: build-icu/<target>-<variant>/ with include/ and lib/ (libicuuc.a,
# libicui18n.a, libicudata.a). Configure the normaliser against it with
#   cmake -DICU_ROOT=$PWD/build-icu/<target>-<variant> ...
#
# ios and android builds need the host's build of the same variant for ICU's
# data tools; the script builds it first when it is missing. Android needs
# ANDROID_NDK (or ANDROID_NDK_HOME) set; ANDROID_API (default 24) sets the
# minimum API level, IOS_MIN (default 13.0) the minimum iOS.
set -euo pipefail

ICU_VERSION=78.3
ICU_SRC_SHA256=3a2e7a47604ba702f345878308e6fefeca612ee895cf4a5f222e7955fabfe0c0
ICU_DATA_SHA256=9d8b3899096aeb83e4e21ef8a40fec9e03b28db18c48452efac882ce25a91e27
ICU_URL=https://github.com/unicode-org/icu/releases/download/release-${ICU_VERSION}

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
WORK=${ICU_WORK_DIR:-$ROOT/build-icu}

case "$(uname -s)" in
  Darwin) HOST_TARGET=macos; JOBS=$(sysctl -n hw.ncpu) ;;
  Linux)  HOST_TARGET=linux; JOBS=$(nproc) ;;
  *) echo "build_icu.sh: unsupported host $(uname -s)" >&2; exit 2 ;;
esac
TARGET=$HOST_TARGET
VARIANT=trimmed
while [ $# -gt 0 ]; do
  case "$1" in
    --target) TARGET=$2; shift 2 ;;
    --variant) VARIANT=$2; shift 2 ;;
    --jobs) JOBS=$2; shift 2 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "build_icu.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done
case "$VARIANT" in trimmed|full|trace) ;; *) echo "build_icu.sh: unknown variant $VARIANT" >&2; exit 2 ;; esac

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

fetch() {  # name sha256
  local f=$WORK/downloads/$1
  mkdir -p "$WORK/downloads"
  if [ ! -f "$f" ] || [ "$(sha256 "$f")" != "$2" ]; then
    echo "== downloading $1"
    curl -fsSL -o "$f.part" "$ICU_URL/$1"
    mv "$f.part" "$f"
  fi
  if [ "$(sha256 "$f")" != "$2" ]; then
    echo "build_icu.sh: $1 does not match its pinned SHA-256" >&2
    exit 1
  fi
}

# One unpacked source tree per ICU version, with the data sources from the data
# zip in place of the prebuilt data file the source archive carries: the data
# filter only works on data built from source. Builds are out of tree.
SRC=$WORK/src-$ICU_VERSION
if [ ! -f "$SRC/.ready" ]; then
  fetch "icu4c-$ICU_VERSION-sources.tgz" "$ICU_SRC_SHA256"
  fetch "icu4c-$ICU_VERSION-data.zip" "$ICU_DATA_SHA256"
  rm -rf "$SRC" "$SRC.tmp"
  mkdir -p "$SRC.tmp"
  tar xzf "$WORK/downloads/icu4c-$ICU_VERSION-sources.tgz" -C "$SRC.tmp"
  rm -rf "$SRC.tmp/icu/source/data"
  unzip -q "$WORK/downloads/icu4c-$ICU_VERSION-data.zip" -d "$SRC.tmp/icu/source"
  mv "$SRC.tmp" "$SRC"
  touch "$SRC/.ready"
fi
CONFIGURE=$SRC/icu/source/configure

# Common configure options: static libraries with the data inside libicudata.a,
# nothing the normaliser does not link. Sections per function so the final
# link can drop the ICU code the normaliser never calls (-dead_strip on Apple,
# --gc-sections elsewhere).
COMMON=(--enable-static --disable-shared --with-data-packaging=static
        --disable-samples --disable-tests --disable-extras --disable-icuio --disable-layoutex)
OPT="-O2 -ffunction-sections -fdata-sections"
FILTER_ENV=()
case "$VARIANT" in
  trimmed) FILTER_ENV=(ICU_DATA_FILTER_FILE="$HERE/filter.json") ;;
  trace)   COMMON+=(--enable-tracing) ;;
esac

build() {  # name prefix configure-args...
  local name=$1 prefix=$2; shift 2
  local dir=$WORK/build/$name
  rm -rf "$dir" "$prefix"
  mkdir -p "$dir"
  echo "== configuring $name"
  (cd "$dir" && env ${FILTER_ENV[@]+"${FILTER_ENV[@]}"} "$CONFIGURE" --prefix="$prefix" "${COMMON[@]}" "$@" > configure.log 2>&1) \
    || { tail -30 "$dir/configure.log"; exit 1; }
  echo "== building $name (log: $dir/make.log)"
  (cd "$dir" && env ${FILTER_ENV[@]+"${FILTER_ENV[@]}"} make -j"$JOBS" > make.log 2>&1 && make install > install.log 2>&1) \
    || { tail -30 "$dir/make.log"; exit 1; }
  {
    echo "ICU $ICU_VERSION, variant $VARIANT, target ${name%-$VARIANT}"
    echo "configure: ${COMMON[*]} $*"
    [ "$VARIANT" = trimmed ] && echo "filter.json sha256: $(sha256 "$HERE/filter.json")"
    echo "built: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$prefix/BUILD.txt"
  ls -l "$prefix/lib"/*.a
}

host_build() {  # the host build: a usable ICU of its own, and the tools cross builds borrow
  local name=$HOST_TARGET-$VARIANT
  CC=${CC:-clang} CXX=${CXX:-clang++} CFLAGS="$OPT" CXXFLAGS="$OPT" \
    build "$name" "$WORK/$name"
}

case "$TARGET" in
  macos|linux)
    if [ "$TARGET" != "$HOST_TARGET" ]; then echo "build_icu.sh: build $TARGET on a $HOST_TARGET host" >&2; exit 2; fi
    host_build
    ;;
  ios|ios-sim)
    [ "$HOST_TARGET" = macos ] || { echo "build_icu.sh: iOS needs a Mac" >&2; exit 2; }
    [ -f "$WORK/build/macos-$VARIANT/config/icucross.mk" ] || host_build
    IOS_MIN=${IOS_MIN:-13.0}
    if [ "$TARGET" = ios ]; then sdk=iphoneos; triple=arm64-apple-ios$IOS_MIN; else sdk=iphonesimulator; triple=arm64-apple-ios$IOS_MIN-simulator; fi
    sysroot=$(xcrun --sdk $sdk --show-sdk-path)
    flags="-target $triple -isysroot $sysroot $OPT"
    CC="$(xcrun --sdk $sdk -f clang)" CXX="$(xcrun --sdk $sdk -f clang++)" \
      CFLAGS="$flags" CXXFLAGS="$flags" LDFLAGS="-target $triple -isysroot $sysroot" \
      build "$TARGET-$VARIANT" "$WORK/$TARGET-$VARIANT" \
      --host=aarch64-apple-darwin --with-cross-build="$WORK/build/macos-$VARIANT" --disable-tools
    ;;
  android-*)
    NDK=${ANDROID_NDK:-${ANDROID_NDK_HOME:-}}
    [ -n "$NDK" ] || { echo "build_icu.sh: set ANDROID_NDK to the NDK directory" >&2; exit 2; }
    [ -f "$WORK/build/$HOST_TARGET-$VARIANT/config/icucross.mk" ] || host_build
    API=${ANDROID_API:-24}
    case "$TARGET" in
      android-arm64)  triple=aarch64-linux-android ;;
      android-armv7)  triple=armv7a-linux-androideabi ;;
      android-x86_64) triple=x86_64-linux-android ;;
      *) echo "build_icu.sh: unknown target $TARGET" >&2; exit 2 ;;
    esac
    tc=$(echo "$NDK"/toolchains/llvm/prebuilt/*)
    CC="$tc/bin/$triple$API-clang" CXX="$tc/bin/$triple$API-clang++" AR="$tc/bin/llvm-ar" RANLIB="$tc/bin/llvm-ranlib" \
      CFLAGS="$OPT -fPIC" CXXFLAGS="$OPT -fPIC" \
      build "$TARGET-$VARIANT" "$WORK/$TARGET-$VARIANT" \
      --host="${triple/armv7a/arm}" --with-cross-build="$WORK/build/$HOST_TARGET-$VARIANT" --disable-tools
    ;;
  *) echo "build_icu.sh: unknown target $TARGET" >&2; exit 2 ;;
esac
echo "== done: $WORK/$TARGET-$VARIANT"
