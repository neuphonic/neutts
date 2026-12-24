#!/usr/bin/env bash
#
# run-android.sh - the benchmark on an Android phone on a cable: installs build.sh's app and test, runs the cases (one
# process each: 10 minutes on a mid-range phone, longer on a slow one, most of it Kokoro), then writes the phone's
# results.jsonl and the run's report.md.
#
#   run-android.sh [-s SERIAL] [--case LABEL] RUN_DIR
#
# RUN_DIR collects phones: run it once per phone with the same folder, and report.md compares them all. --case runs one
# case only (a label from cases.json, such as neutts-t1-r1). Before it starts: the phone unlocked, with no PIN or
# pattern (the test wakes it and dismisses the lock screen; it can't enter a PIN), charging or above 50%, cool, and with
# nothing else running. It stays plugged in and is left alone until the end.
#
# Environment: BENCH_HOME (default build/device-bench in this repository), ANDROID_HOME (for adb, if not on PATH).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
BENCH_HOME="${BENCH_HOME:-$ROOT/build/device-bench}"
PKG="$BENCH_HOME/pkg/android"
APP_ID="ai.neuphonic.tts.bench"

die() { printf 'run-android.sh: %s\n' "$*" >&2; exit 1; }
log() { printf '== %s %s\n' "$(date -u +%T)" "$*"; }
slug() { printf '%s' "$1" | LC_ALL=C sed 's/[^A-Za-z0-9.-]/_/g'; }

serial="" one="" run=""
while (($#)); do
    case "$1" in
        -s) serial="$2"; shift 2 ;;
        --case) one="$2"; shift 2 ;;
        -h | --help) sed -n '3,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) die "unknown option: $1" ;;
        *) [[ -z "$run" ]] || die "one RUN_DIR only"; run="$1"; shift ;;
    esac
done
[[ -n "$run" ]] || die "say which folder to put the results in: run-android.sh RUN_DIR"
command -v adb >/dev/null || PATH="${ANDROID_HOME:-$HOME/Library/Android/sdk}/platform-tools:$PATH"
command -v adb >/dev/null || die "no adb: install Android's platform tools, or set ANDROID_HOME"
for f in TTSBench.apk TTSBench-test.apk cases.json MANIFEST.txt; do
    [[ -f "$PKG/$f" ]] || die "no $PKG/$f: build.sh android first"
done
if [[ -n "$one" ]]; then
    python3 -I -c 'import json, sys; sys.exit(sys.argv[2] not in [c["label"] for c in json.load(open(sys.argv[1]))["cases"]])' \
        "$PKG/cases.json" "$one" || die "no case $one in $PKG/cases.json"
fi
adb=(adb); [[ -n "$serial" ]] && adb+=(-s "$serial")
"${adb[@]}" get-state >/dev/null 2>&1 || die "no phone (adb devices), or more than one: pick it with -s SERIAL"

name="$("${adb[@]}" shell getprop ro.product.manufacturer | tr -d '\r') $("${adb[@]}" shell getprop ro.product.model | tr -d '\r')"
dir="$run/phones/$(slug "$name")"
mkdir -p "$dir"
cp "$PKG/MANIFEST.txt" "$dir/MANIFEST.txt"
log "$name: install the app and its test"
"${adb[@]}" install -r -g "$PKG/TTSBench.apk" >"$dir/install.log" 2>&1 || die "the app didn't install: $dir/install.log"
"${adb[@]}" install -r -t "$PKG/TTSBench-test.apk" >>"$dir/install.log" 2>&1 || die "the test didn't install: $dir/install.log"
args=(-w -r)
[[ -n "$one" ]] && args+=(-e class "ai.neuphonic.tts.bench.BenchTest#run[$one]")
log "$name: the cases ($([[ -n $one ]] && echo "$one only" || echo "all of them: 10 to 30 minutes"))"
"${adb[@]}" logcat -c || true
"${adb[@]}" shell am instrument "${args[@]}" "$APP_ID.test/androidx.test.runner.AndroidJUnitRunner" \
    >"$dir/instrument.log" 2>&1 || true
"${adb[@]}" logcat -d -s TTSBENCH >"$dir/logcat.log" 2>&1 || true
log "$name: the rows"
cases="$PKG/cases.json"
if [[ -n "$one" ]]; then   # the one case's list, so the others don't come out as missing
    python3 -I -c 'import json, sys; d = json.load(open(sys.argv[1])); d["cases"] = [c for c in d["cases"] if c["label"] == sys.argv[2]]; json.dump(d, sys.stdout)' \
        "$PKG/cases.json" "$one" >"$dir/cases.json"
    cases="$dir/cases.json"
fi
rc=0
python3 -I "$HERE/collect.py" --cases "$cases" --device "$name" "$dir/instrument.log" "$dir/logcat.log" \
    >"$dir/results.jsonl" || rc=$?
((rc < 2)) || die "collect.py failed"
touch "$run/phones.txt"
grep -qxF "android	$name" "$run/phones.txt" || printf 'android\t%s\n' "$name" >>"$run/phones.txt"
python3 -I "$HERE/report.py" "$run" >"$run/report.md"
log "$name: $(grep -c '"status": "ok"' "$dir/results.jsonl" || true) of $(wc -l <"$dir/results.jsonl" | tr -d ' ') cases ok; $run/report.md"
exit "$rc"
