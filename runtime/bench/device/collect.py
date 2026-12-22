#!/usr/bin/env python3
"""collect.py - a phone's results.jsonl, rebuilt from the logs of a run.

The runners (android/TTSBench's BenchTest, ios/TTSBenchUITests) write each case's result row in numbered pieces, one
log line each:

    TTSBENCH_ROW <run> <case> <i>/<n> <piece>|

anywhere in a line (after a logcat prefix, or after "INSTRUMENTATION_STATUS: stream="), because logs cut long lines.
A whole row on one line ("TTSBENCH_ROW_JSON {...}", as ttsbench prints it when run by hand) counts too. This reads any
number of logs (am instrument's output, logcat, xcodebuild's output, a device cloud's logs), puts the complete rows back
together (the same row seen in several logs counts once; a later complete copy wins), and prints them in the case list's
order. A case with no complete row gets a "no result" row, so a missing case shows in the report instead of vanishing.

    collect.py --cases cases.json --device "Galaxy A25" LOG... > results.jsonl

Exit code 0 when every case has a real row, 1 when some don't, 2 for bad input.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

PIECE = re.compile(r"TTSBENCH_ROW (\S+) (\S+) (\d+)/(\d+) (.*)\|")
WHOLE = re.compile(r"TTSBENCH_ROW_JSON (\{.*\})")


def rows_from(paths: list[str], token: str | None) -> dict[str, dict]:
    pieces: dict[tuple[str, str, int], dict[int, str]] = {}
    rows: dict[str, dict] = {}
    for path in paths:
        try:
            f = open(path, encoding="utf-8", errors="replace")
        except OSError as e:
            print(f"collect.py: {e}; skipped", file=sys.stderr)
            continue
        with f:
            for line in f:
                line = line.rstrip("\r\n")
                m = WHOLE.search(line)
                if m:
                    try:
                        row = json.loads(m.group(1))
                    except json.JSONDecodeError:
                        continue   # cut short by the log: the pieces have it
                    if row.get("case") and (not token or row.get("run_id") in (token, "-")):
                        rows[row["case"]] = row
                    continue
                m = PIECE.search(line)
                if not m:
                    continue
                run, case, i, n, text = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(5)
                if token and run not in (token, "-"):   # "-": the app run by hand, without a token
                    continue
                key = (run, case, n)
                got = pieces.setdefault(key, {})
                got[i] = text
                if len(got) == n and all(k in got for k in range(1, n + 1)):
                    try:
                        rows[case] = json.loads("".join(got[k] for k in range(1, n + 1)))
                    except json.JSONDecodeError as e:
                        print(f"collect.py: {case}: a complete row that isn't JSON ({e}); skipped", file=sys.stderr)
                    del pieces[key]
    for (run, case, n), got in pieces.items():
        if case not in rows:
            print(f"collect.py: {case}: only {len(got)} of {n} pieces in the logs", file=sys.stderr)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", required=True, help="the cases.json the runner had")
    ap.add_argument("--device", default="", help="the phone's name, for 'no result' rows")
    ap.add_argument("logs", nargs="+")
    a = ap.parse_args()
    try:
        cfg = json.load(open(a.cases, encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        print(f"collect.py: {a.cases}: {e}", file=sys.stderr)
        return 2
    token = cfg.get("run_id")
    rows = rows_from(a.logs, token)
    missing = 0
    for c in cfg.get("cases", []):
        row = rows.get(c["label"])
        if row is None:
            missing += 1
            row = {"schema": "ttsbench/2", "run_id": token, "case": c["label"],
                   "device": {"platform": cfg.get("platform", ""), "machine": a.device},
                   "engine": c.get("engine", ""), "status": "no result: no complete row in the logs"}
        print(json.dumps(row, ensure_ascii=False))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
