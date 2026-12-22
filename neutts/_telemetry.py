"""NeuTTS Mini 1's daily usage report from Python (runtime/README.md, "Telemetry").

The library counts how it is used, at its build's field level (NEUTTS_TELEMETRY_FIELDS), never the text or the
audio. This module takes those counts every 15 minutes and as Python exits, keeps them in the user's cache folder, one small file
each time, and sends each finished UTC day once, as one report, to the address the library was built with. A library
built without one (NEUTTS_TELEMETRY_URL) reports nothing: no counting, no files. Unsent days go after a week.

The report says the app is "python", and at field level 3 Python's version: never a script's, program's or
project's name.

Several processes can share the folder: each writes its own files, and a process takes a finished day's files for
itself (by renaming them) before it sends them, so a day goes once.
"""

import atexit
import ctypes as C
import json
import os
import re
import shutil
import ssl
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

FLUSH_EVERY = 15 * 60  # seconds
KEEP_DAYS = 7
STALE_CLAIM = 10 * 60  # a day's files taken longer ago than this were left by a process that ended while sending
TIMEOUT = 5  # seconds, for a send
NEWER = ("schema", "ram_gb", "threads")  # numbers a newer report replaces; other numbers add up

_url_override = None  # tests: a local address in place of the library's
_reporter = None
_start_lock = threading.Lock()
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CLAIMED = ".claimed-"


def folder():
    """Where the reports wait: the user's cache folder."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "")
        base = Path(xdg) if os.path.isabs(xdg) else Path.home() / ".cache"
    return base / "neutts" / "telemetry"


def start(lib):
    """Called before a model opens. True: the model is to be counted, and this process reports."""
    global _reporter
    with _start_lock:
        if _reporter is not None and _reporter.pid == os.getpid():
            return True
        if not lib.neutts_telemetry_enabled() or _offline():
            return False
        url = _url_override if _url_override is not None else (lib.neutts_telemetry_url() or b"").decode()
        if not url:
            return False
        if _reporter is not None:  # a child of a process that reported: its counts so far are the parent's
            _take(lib)
        try:
            reporter = _Reporter(lib, url, folder())
        except OSError:  # no cache folder to write to
            return False
        lib.neutts_telemetry_caller_sends()  # this module sends: the Apple layer stays off
        _reporter = reporter
    reporter.notice()
    atexit.register(reporter.at_exit)
    threading.Thread(target=reporter.run, name="neutts-telemetry", daemon=True).start()
    return True


def _offline():
    return os.environ.get("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "YES", "TRUE")


def _after_fork():
    # A lock another thread held at the fork stays held in the child.
    global _start_lock
    _start_lock = threading.Lock()
    if _reporter is not None:
        _reporter.lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _take(lib):
    """The library's counts since the last call, as a dict, or None."""
    p = C.c_void_p()
    if lib.neutts_telemetry_report(C.byref(p)) != 0 or not p.value:
        return None
    try:
        text = C.string_at(p.value).decode("ascii", "replace")
    finally:
        lib.neutts_string_free(p)
    try:
        report = json.loads(text)
    except ValueError:
        return None
    return report if isinstance(report, dict) else None


def merge(day, add):
    """add's counts added to day's: numbers, bucket lists and per-key maps add up; anything else takes add's value."""
    out = dict(day)
    for k, a in add.items():
        o = out.get(k)
        if k in NEWER or isinstance(a, bool) or isinstance(o, bool):
            out[k] = a
        elif isinstance(a, int) and isinstance(o, int):
            out[k] = o + a
        elif isinstance(a, list) and isinstance(o, list) and len(a) == len(o):
            out[k] = [x + y for x, y in zip(o, a)]
        elif isinstance(a, dict) and isinstance(o, dict):
            out[k] = {**o, **{kk: o.get(kk, 0) + v for kk, v in a.items()}}
        else:
            out[k] = a
    return out


def _utc_day(days_ago=0):
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y-%m-%d")


class _Reporter:
    def __init__(self, lib, url, where):
        where.mkdir(parents=True, exist_ok=True)
        self.lib, self.url, self.folder = lib, url, where
        self.fields = lib.neutts_telemetry_fields()
        self.pid = os.getpid()
        self.lock = threading.Lock()  # keeping and taking files, within this process

    def keep(self):
        """The counts since the last call into a new file in their day's folder."""
        report = _take(self.lib)
        if report is None or not _DAY.match(str(report.get("day", ""))):
            return
        report.update(wrapper="python", app_id="python")
        if self.fields >= 3:
            report["app_version"] = "%d.%d" % sys.version_info[:2]
        day = self.folder / report["day"]
        day.mkdir(parents=True, exist_ok=True)
        name = f"{os.getpid()}-{uuid.uuid4().hex[:12]}.json"
        part = day / ("." + name)  # files starting with a dot aren't finished
        part.write_text(json.dumps(report, sort_keys=True), encoding="ascii")
        os.replace(part, day / name)

    def flush(self, send):
        """Keeps the counts, drops days older than a week and, with send, sends each finished day."""
        with self.lock:
            self.keep()
        today, oldest = _utc_day(), _utc_day(KEEP_DAYS)
        for day in sorted(self.folder.iterdir()):
            if not day.is_dir() or not _DAY.match(day.name):
                continue
            if day.name < oldest:
                shutil.rmtree(day, ignore_errors=True)
            elif send and day.name < today:
                self.send(day)

    def send(self, day):
        """Takes the day's files, sends them as one report and deletes them; puts them back if the send fails."""
        mine, now = f"{os.getpid()}-{uuid.uuid4().hex[:8]}", time.time()
        taken = []
        with self.lock:
            try:
                names = list(day.iterdir())  # listed once: the renames below change the folder
            except OSError:  # another process sent the day and removed its folder
                return
            for f in names:
                base, _, claim = f.name.partition(_CLAIMED)
                if base.startswith(".") or not base.endswith(".json"):
                    continue
                if claim and now - _claim_time(claim) < STALE_CLAIM:
                    continue  # another process is sending it
                to = day / f"{base}{_CLAIMED}{int(now)}-{mine}"
                try:
                    os.rename(f, to)
                except OSError:  # another process took it first
                    continue
                taken.append(to)
        reports = []
        for f in sorted(taken, key=lambda f: f.stat().st_mtime):
            try:
                report = json.loads(f.read_text(encoding="ascii"))
            except (OSError, ValueError):
                report = None
            if isinstance(report, dict):
                reports.append(report)
        if not taken:
            return
        report = {}
        for r in reports:
            report = merge(report, r)
        sent = bool(report) and self.post(report)
        for f in taken:
            try:
                if sent or not reports:
                    f.unlink()
                else:
                    os.rename(f, day / f.name.partition(_CLAIMED)[0])
            except OSError:
                pass
        if sent:
            try:
                day.rmdir()  # only if nothing else arrived
            except OSError:
                pass

    def post(self, report):
        body = json.dumps(report, separators=(",", ":")).encode("ascii")
        request = urllib.request.Request(
            self.url, data=body, method="POST", headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT, context=_tls()) as response:
                return 200 <= response.status < 300
        except Exception:  # offline, refused, timed out: the day waits for the next try
            return False

    def run(self):
        while True:
            try:
                self.flush(send=True)
            except Exception:
                pass
            time.sleep(FLUSH_EVERY)

    def at_exit(self):
        # Keeping only: there's no time to send as Python exits. A forked child has its parent's handler: not its own.
        if os.getpid() != self.pid:
            return
        try:
            with self.lock:
                self.keep()
        except Exception:
            pass

    def notice(self):
        """Once per user: what is sent and how to stop it."""
        marker = self.folder / "notice-shown"
        if marker.exists():
            return
        try:
            marker.touch()
        except OSError:
            return
        print(
            "neutts collects anonymous usage counts (calls, languages, speed, errors) to guide development; "
            "no text or audio. Disable with NEUTTS_TELEMETRY=0.",
            file=sys.stderr,
        )


def _tls():
    # certifi's certificates when it is installed: Python from python.org on a Mac has none of its own until its
    # "Install Certificates" is run. Otherwise the system's.
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _claim_time(claim):
    try:
        return int(claim.split("-", 1)[0])
    except ValueError:
        return 0
