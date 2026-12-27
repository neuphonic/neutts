#!/usr/bin/env python3
"""cases.py PLATFORM [RUN_ID]: the device benchmark's cases, version 2 (README.md), as the app's JSON on stdout.

FIXED: changing a case, a sentence, a voice, a model or a competitor's version makes a new BENCH version; results of
two versions are never put in one table. Our own engine is what varies from run to run: the package's MANIFEST.txt
names the commit it was built from.

A label is ENGINE-SETTING-rN. Every case is a fresh process: load, one warm-up pass, three timed passes over the five
sentences, back to back; then 10 s of rest. NeuTTS and Phonon alternate, so neither gets the cooler phone, and the main
settings run twice, the second time in the opposite order. Kokoro runs last: it heats a phone most. Its 1- and 4-thread
cases take one timed pass, not three, so a slow phone finishes in a device cloud's time limit (its passes differ by
about 3%).

Android  neutts-*  NeuTTS Mini 1 as runtime/scripts/build_android.sh builds it (CPU)
                   default = the library's own thread count; t4, t2, t1
         phonon-*  Phonon 40M multilingual   t2 = the count its Android guide tells apps to set; default = one per core
                   (github.com/gradium-ai/xn-ptts, android/README.md: RAYON_NUM_THREADS, "2" in its examples)
         kokoro-*  Kokoro-82M, 2, 1 and 4 threads (it has no default of its own for an app to take)
iPhone   neutts-ane      as the framework ships: the Neural Engine models loaded at open, the default CPU threads
                         beside them; neutts-ane-t1: 1 thread
         neutts-cpu-t2, neutts-cpu-t1    without the Neural Engine
         phonon-ane (its default on Apple), phonon-cpu: its SDK has no thread setting there; the row says how many
                         cores it kept busy
         kokoro-*        CPU, 2, 1 and 4 threads

TTSBENCH_ENGINES (such as "neutts"): only those engines' cases, in the same order and with the same labels. For a rerun
of one engine beside another run's rows on the same phones; such rows were measured in different sessions."""
import json
import os
import sys

BENCH = "tts-device-bench/2"
PHONON = "phonon-40m-multilingual"


def neutts(setting, rep=1, threads=0, neural_engine=None, runs=3):
    a = ["--engine", "neutts", "--backbone", "neutts-backbone-q8_0.gguf", "--decoder", "neutts-decoder-q8_0.gguf",
         "--threads", str(threads), "--voice", "amelia"]
    if neural_engine:
        a += ["--neural-engine", neural_engine]
    return case(f"neutts-{setting}-r{rep}", "neutts", a, runs)


def phonon(setting, rep=1, threads=0, unit=None):
    a = ["--engine", "phonon", "--model", PHONON] + (["--unit", unit] if unit else ["--threads", str(threads)])
    return case(f"phonon-{setting}-r{rep}", "phonon", a)


def kokoro(threads, runs=3, rep=1):
    return case(f"kokoro-t{threads}-r{rep}", "kokoro", ["--engine", "kokoro", "--model", "fp32", "--threads", str(threads)], runs)


def case(label, engine, args, runs=3):
    return {"label": label, "engine": engine,
            "args": args + ["--lang", "en", "--seed", "0", "--label", label, "--runs", str(runs)], "timeout_s": 600}


def cases(platform):
    if platform == "ios":
        ane, cpu = dict(neural_engine="at_open"), dict(neural_engine="off")
        return [neutts("warmup", runs=1, **ane), neutts("ane", **ane), phonon("ane", unit="ane"),
                neutts("cpu-t2", threads=2, **cpu), phonon("cpu", unit="cpu"), neutts("ane-t1", threads=1, **ane),
                neutts("cpu-t1", threads=1, **cpu), phonon("ane", 2, unit="ane"), neutts("ane", 2, **ane),
                kokoro(2), kokoro(1, runs=1), kokoro(4, runs=1)]
    return [neutts("warmup", runs=1), neutts("default"), phonon("t2", threads=2), neutts("t2", threads=2),
            phonon("default"), neutts("t4", threads=4), phonon("t4", threads=4), neutts("t1", threads=1),
            phonon("t1", threads=1), phonon("t2", 2, threads=2), neutts("default", 2),
            kokoro(2), kokoro(1, runs=1), kokoro(4, runs=1)]


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("ios", "android"):
        sys.exit("usage: cases.py ios|android [RUN_ID]")
    platform = sys.argv[1]
    run_id = sys.argv[2] if len(sys.argv) > 2 else f"{BENCH.replace('/', '-v')}-{platform}"
    cs = cases(platform)
    only = os.environ.get("TTSBENCH_ENGINES", "").replace(",", " ").split()
    if only:
        cs = [c for c in cs if c["engine"] in only]
        if not cs:
            sys.exit(f"cases.py: no case for TTSBENCH_ENGINES={' '.join(only)}")
    labels = [c["label"] for c in cs]
    assert len(labels) == len(set(labels)) and len(labels) <= 24   # the iPhone runner has 24 slots
    json.dump({"run_id": run_id, "platform": platform, "set": BENCH, "cooldown_s": 10, "cases": cs}, sys.stdout, indent=1)
