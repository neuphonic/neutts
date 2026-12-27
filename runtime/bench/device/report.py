#!/usr/bin/env python3
"""report.py RUN: the device benchmark's report (Markdown on stdout) from RUN/phones/*/results.jsonl; also writes
RUN/phones.csv (one line per phone and setting) and RUN/results.jsonl (every row, for anyone to check).

Per phone, setting and number: the median over the setting's rows (-r1, -r2). Each row is already the mean over the five
sentences of each sentence's median over three passes. Engines are compared within one phone; a
summary is the median over phones of those ratios, with the count of phones where NeuTTS is ahead.

The same comparison in each view (VIEWS). Android: 1, 2 and 4 threads, each engine at its makers' recommended setting, and each at its best.
iPhone: 1 thread, as shipped, CPU only at 1 and at 2 threads, and each at its best. Kokoro runs in fp32 and does not
stream, so its name in every table says so."""
import csv
import json
import statistics as st
import sys
from pathlib import Path

R = Path(sys.argv[1])
ENGINES = [("neutts", "NeuTTS Mini 1"), ("phonon", "Phonon 40M multilingual"), ("kokoro", "Kokoro-82M (fp32, not streaming)")]
NUMBERS = [("first_speech_ms", "first speech heard", "ms", 0), ("speech_ready_ms", "first speech ready", "ms", 0),
           ("ttfa_ms", "first audio", "ms", 0), ("rtf", "real-time factor", "", 3), ("peak_mb", "peak memory", "MB", 0)]
EXTRA = [("stall_ms", "longest wait in playback", "ms", 0), ("cpu_per_wall", "CPU cores busy", "", 1),
         ("text_ms", "of which text processing (NeuTTS)", "ms", 2)]   # shown, not ranked
# The comparisons: title, what it is, and each engine's setting (None: its best over every setting, number by number).
VIEWS = {
    "android": [
        ("1 thread", "every engine held to one thread", {"neutts": "t1", "phonon": "t1", "kokoro": "t1"}),
        ("2 threads", "every engine on two threads", {"neutts": "t2", "phonon": "t2", "kokoro": "t2"}),
        ("4 threads", "every engine on four threads", {"neutts": "t4", "phonon": "t4", "kokoro": "t4"}),
        ("As recommended", "each engine as its makers tell an app to run it (NeuTTS: its default; Phonon: 2 threads, its Android guide)",
         {"neutts": "default", "phonon": "t2", "kokoro": "t2"}),
        ("Each at its best", "each engine's lowest number over its settings", None)],
    "ios": [
        ("1 thread", "NeuTTS on the Neural Engine with one CPU thread; Phonon has no thread setting on iPhone (Neural Engine, its default)",
         {"neutts": "ane-t1", "phonon": "ane", "kokoro": "t1"}),
        ("As shipped", "NeuTTS on the Neural Engine with its default CPU threads (one per performance core: two on an iPhone); Phonon on the Neural Engine, its default",
         {"neutts": "ane", "phonon": "ane", "kokoro": "t2"}),
        ("CPU only, 1 thread", "no Neural Engine; Phonon's CPU engine can't be held to one thread (see its cores busy)",
         {"neutts": "cpu-t1", "phonon": "cpu", "kokoro": "t1"}),
        ("CPU only, 2 threads", "no Neural Engine", {"neutts": "cpu-t2", "phonon": "cpu", "kokoro": "t2"}),
        ("Each at its best", "each engine's lowest number over its settings", None)]}
BENCH_PLATFORMS = [("android", "Android"), ("ios", "iPhone")]


def med(v):
    v = [x for x in v if isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0]
    return st.median(v) if v else None


def slug(s):
    return "".join(c if c.isascii() and (c.isalnum() or c in ".-") else "_" for c in s)


def load(d):
    rows, bad = {}, []
    f = d / "results.jsonl"
    for line in f.read_text().splitlines() if f.is_file() else []:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        name = (r.get("case") or "?").rsplit("-r", 1)[0]
        if r.get("status") != "ok":
            bad.append(f"{r.get('case')}: {r.get('status')}")
        elif "warmup" not in name:
            rows.setdefault(tuple(name.split("-", 1)), []).append(r)
    return rows, bad


def number(rows, key):
    return med([r.get(key) for r in rows or []])


def fmt(v, digits):
    return "-" if v is None else f"{v:.{digits}f}"


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


phones = [l.split("\t") for l in (R / "phones.txt").read_text().splitlines() if l and not l.startswith("#")]
data = {p[1]: load(R / "phones" / slug(p[1])) for p in phones}
best, at_setting = {}, {}   # (phone, engine, number) -> value; (phone, engine, setting, number) -> value
every, lines = [], []
for plat, name, *_ in phones:
    rows, _ = data[name]
    for (engine, setting), rs in sorted(rows.items()):
        every += rs
        c = {k: number(rs, k) for k, *_ in NUMBERS + EXTRA}
        d = rs[0].get("device") or {}
        lines.append({"phone": name, "platform": plat, "chip": d.get("soc") or d.get("machine"), "engine": engine, "setting": setting,
                      "threads_used": (rs[0].get("config") or {}).get("threads_used") or (rs[0].get("config") or {}).get("threads"),
                      "rows": len(rs), **c, "lead_ms": number(rs, "lead_ms"),
                      "build": rs[0].get("build"),
                      "same_audio": all(s.get("same_audio") for r in rs for s in r.get("sentences") or [])})
        for k, v in c.items():
            if v is None:
                continue
            at_setting[(name, engine, setting, k)] = v
            if k not in [x[0] for x in EXTRA]:
                best[(name, engine, k)] = min(v, best.get((name, engine, k), v))

if lines:
    with (R / "phones.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(lines[0]))
        w.writeheader()
        w.writerows({k: round(v, 5) if isinstance(v, float) else v for k, v in l.items()} for l in lines)
    (R / "results.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in every))

got = [p for p in phones if data[p[1]][0]]
print(f"# TTS device benchmark, version 2: run {R.resolve().name}\n")
print(f"{len(got)} of {len(phones)} phones so far. Every number is lower-is-better. runtime/bench/device/README.md says what each one is "
      "and what the limits are.\n")
for plat, title in BENCH_PLATFORMS:
    names = [p[1] for p in got if p[0] == plat]
    total = sum(p[0] == plat for p in phones)
    print(f"# {title}: {len(names)} of {total} phones\n")
    if not names:
        continue
    for what, text, settings in VIEWS[plat]:
        def val(p, e, k):
            return best.get((p, e, k)) if settings is None else at_setting.get((p, e, settings.get(e), k))
        cols = NUMBERS + ([] if settings is None else EXTRA)
        eng = [(e, n) for e, n in ENGINES if any(val(p, e, "rtf") is not None for p in names)]
        print(f"## {what}: {text}\n\nMedian over the phones:\n")
        table(["engine"] + [f"{n}{f', {u}' if u else ''}" for _, n, u, _ in cols],
              [[n] + [fmt(med([val(p, e, k) for p in names]), dg) for k, _, _, dg in cols] for e, n in eng])
        rows = []
        for other in ("phonon", "kokoro"):
            cells = []
            for k, *_ in NUMBERS:
                q = [val(p, other, k) / val(p, "neutts", k) for p in names if val(p, "neutts", k) and val(p, other, k)]
                cells.append(f"{st.median(q):.2f}x ({sum(x > 1 for x in q)} of {len(q)})" if q else "-")
            if set(cells) != {"-"}:
                rows.append([f"NeuTTS Mini 1 vs {dict(ENGINES)[other]}"] + cells)
        print("How many times lower NeuTTS is on the same phone, median (and on how many phones it is lower):\n")
        table(["comparison"] + [n for _, n, _, _ in NUMBERS], rows)
        print("Every phone: " + " / ".join(n for _, n, _, _ in cols) + "\n")
        table(["phone"] + [n for _, n in eng],
              [[p] + [" / ".join(fmt(val(p, e, k), d) for k, _, _, d in cols) for e, _ in eng] for p in names])
bad = [(n, b) for n, (_, b) in data.items() if b]
missing = [p[1] for p in phones if not data[p[1]][0]]
if bad:
    print("# Cases without a result\n")
    for n, b in bad:
        print(f"- {n}: " + "; ".join(b))
    print()
if missing:
    print("No results yet: " + ", ".join(missing))
