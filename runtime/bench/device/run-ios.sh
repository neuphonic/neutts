#!/usr/bin/env bash
#
# run-ios.sh - the benchmark on an iPhone on a cable, from a Mac with Xcode: runs build.sh's app and XCUITest runner
# (one launch per case: 5 to 15 minutes), then writes the phone's results.jsonl and the run's report.md.
#
#   run-ios.sh [--device UDID] [--case LABEL] RUN_DIR
#
# Build with DEVELOPMENT_TEAM set first (DEVELOPMENT_TEAM=<team id> build.sh ios): an iPhone runs only signed apps.
# RUN_DIR collects phones: run it once per phone with the same folder, and report.md compares them all. --case runs one
# case only (a label from cases.json, such as neutts-ane-r1). Before it starts: the iPhone unlocked, in Developer Mode,
# trusting this Mac, charging or above 50%, cool, Low Power Mode off and nothing else running; it stays plugged in and
# is left alone until the end. --device: the UDID `xcrun xctrace list devices` shows (default: the only iPhone).
#
# Environment: BENCH_HOME (default build/device-bench in this repository).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
BENCH_HOME="${BENCH_HOME:-$ROOT/build/device-bench}"
PKG="$BENCH_HOME/pkg/ios"

die() { printf 'run-ios.sh: %s\n' "$*" >&2; exit 1; }
log() { printf '== %s %s\n' "$(date -u +%T)" "$*"; }
slug() { printf '%s' "$1" | LC_ALL=C sed 's/[^A-Za-z0-9.-]/_/g'; }

udid="" one="" run=""
while (($#)); do
    case "$1" in
        --device) udid="$2"; shift 2 ;;
        --case) one="$2"; shift 2 ;;
        -h | --help) sed -n '3,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        -*) die "unknown option: $1" ;;
        *) [[ -z "$run" ]] || die "one RUN_DIR only"; run="$1"; shift ;;
    esac
done
[[ -n "$run" ]] || die "say which folder to put the results in: run-ios.sh RUN_DIR"
xctestrun="$(ls "$PKG"/Products/*.xctestrun 2>/dev/null | head -1)"
[[ -n "$xctestrun" && -f "$PKG/cases.json" ]] || die "no build in $PKG: DEVELOPMENT_TEAM=<team id> build.sh ios first"
codesign -dv "$PKG/Products/Release-iphoneos/TTSBench.app" 2>&1 | grep -q '^TeamIdentifier=[A-Z0-9]' \
    || die "the build isn't signed: build it with DEVELOPMENT_TEAM=<team id> build.sh ios"

# The iPhone: the given one, or the only one on a cable (xctrace lists connected devices first, simulators after)
list="$(xcrun xctrace list devices 2>/dev/null | sed -n '/^== Devices ==/,/^== Simulators ==/p' | grep -E '\(([0-9A-F]{8}-[0-9A-F]{16}|[0-9a-f]{40})\)$' | grep -v ' Mac' || true)"
if [[ -z "$udid" ]]; then
    [[ "$(printf '%s\n' "$list" | grep -c .)" == 1 ]] || die "no iPhone, or more than one: pick it with --device UDID (xcrun xctrace list devices)"
    udid="$(printf '%s\n' "$list" | sed -E 's/.*\(([^()]*)\)$/\1/')"
fi
line="$(printf '%s\n' "$list" | grep -F "($udid)" || true)"
[[ -n "$line" ]] || die "no iPhone $udid on a cable (xcrun xctrace list devices)"
# The model's name ("iPhone 17"), not the name its owner gave it, which goes into the report
name="$(xcrun devicectl list devices --json-output /dev/stdout 2>/dev/null | python3 -I -c '
import json, sys
text = sys.stdin.read()
d = json.loads(text[text.index("{"):]) if "{" in text else {}
for dev in d.get("result", {}).get("devices", []):
    hw = dev.get("hardwareProperties", {})
    if sys.argv[1] in (hw.get("udid"), dev.get("identifier")):
        print(hw.get("marketingName") or hw.get("productType") or "")
' "$udid" || true)"
[[ -n "$name" ]] || name="iPhone $udid"

dir="$run/phones/$(slug "$name")"
mkdir -p "$dir"
cp "$PKG/MANIFEST.txt" "$dir/MANIFEST.txt"
only=()
if [[ -n "$one" ]]; then
    i="$(python3 -I -c 'import json, sys; l = [c["label"] for c in json.load(open(sys.argv[1]))["cases"]]; print("%02d" % l.index(sys.argv[2]) if sys.argv[2] in l else "")' \
        "$PKG/cases.json" "$one")"
    [[ -n "$i" ]] || die "no case $one in $PKG/cases.json"
    only=(-only-testing:"TTSBenchUITests/TTSBenchUITests/testCase$i")
fi
log "$name: the cases ($([[ -n $one ]] && echo "$one only" || echo "all of them: 5 to 15 minutes"))"
rm -rf "$dir/test.xcresult"
xcodebuild test-without-building -xctestrun "$xctestrun" -destination "id=$udid" -resultBundlePath "$dir/test.xcresult" \
    ${only[@]+"${only[@]}"} >"$dir/xcodebuild.log" 2>&1 || true
# Each case's row is also an attachment in the result bundle: the logs can miss a line, the attachments don't
rm -rf "$dir/attachments" && mkdir -p "$dir/attachments"
xcrun xcresulttool export attachments --path "$dir/test.xcresult" --output-path "$dir/attachments" >/dev/null 2>&1 || true
python3 -I - "$dir/attachments" >"$dir/attachments.log" <<'EOF'
import json, pathlib, sys
for f in sorted(pathlib.Path(sys.argv[1]).rglob("*")):
    if f.is_file() and f.suffix in ("", ".txt", ".json"):
        t = f.read_text(errors="replace").strip()
        if t.startswith("{") and '"case"' in t:
            print("TTSBENCH_ROW_JSON " + " ".join(t.split("\n")))
EOF
log "$name: the rows"
cases="$PKG/cases.json"
if [[ -n "$one" ]]; then
    python3 -I -c 'import json, sys; d = json.load(open(sys.argv[1])); d["cases"] = [c for c in d["cases"] if c["label"] == sys.argv[2]]; json.dump(d, sys.stdout)' \
        "$PKG/cases.json" "$one" >"$dir/cases.json"
    cases="$dir/cases.json"
fi
rc=0
python3 -I "$HERE/collect.py" --cases "$cases" --device "$name" "$dir/xcodebuild.log" "$dir/attachments.log" \
    >"$dir/results.jsonl" || rc=$?
((rc < 2)) || die "collect.py failed"
touch "$run/phones.txt"
grep -qxF "ios	$name" "$run/phones.txt" || printf 'ios\t%s\n' "$name" >>"$run/phones.txt"
python3 -I "$HERE/report.py" "$run" >"$run/report.md"
log "$name: $(grep -c '"status": "ok"' "$dir/results.jsonl" || true) of $(wc -l <"$dir/results.jsonl" | tr -d ' ') cases ok; $run/report.md"
exit "$rc"
