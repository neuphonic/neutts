"""NeuTTS Mini 1's usage report from Python (runtime/README.md, "Telemetry").

The library counts how it is used, at its build's field level (NEUTTS_TELEMETRY_FIELDS), never the text or the audio.
This module takes those counts as a model closes, as Python exits and, for a process that is killed, after a call when
SAVE_EVERY seconds have passed. It keeps them in the user's cache folder, and sends them to the address the library was
built with as Python exits. A library built without one (NEUTTS_TELEMETRY_URL) reports nothing: no counting, no files.
Unsent days go after 30 days.

The report says the app is "python", and at field level 3 Python's version: never a script's, program's or
project's name.

A send has at most BOUND seconds, online or not, and there is one per EVERY seconds on a machine at most. Opening a
model sends too, from a thread beside it that has the same bound, but only when reports are overdue.

A day can go in parts: the server adds them up. The folder, which several processes can share:
  kept/<day>_*.json         counts not sent yet; a merged file names the files it was made from
  kept/.<day>_*.json.tmp    the same, when another program (a virus scanner) stopped the rename: the next turn does it
  outbox/<day>_<id>.json    a report that may have reached the server: always sent again under the same id, which the
                            server stores once, until the server answers
  spent.json                files already reported that could not be deleted
  state.json                when a send was last tried, when one last worked, and when a name look-up last hung
A file named in a merged file, in an outbox file or in spent.json is never counted again. Only the process that holds
`lock` merges and sends.
"""

import atexit
import base64
import contextlib
import ctypes as C
import hashlib
import json
import os
import re
import socket
import ssl
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    import msvcrt
except ImportError:
    import fcntl

    msvcrt = None

BOUND = 0.35  # seconds, for everything a send does
EVERY = 10 * 60  # seconds between two sends of a machine
SAVE_EVERY = 15 * 60  # seconds of calls that a process which is killed can lose
KEEP_DAYS = 30
OVERDUE_DAYS = 2  # a day that ended longer ago than this is sent as a model opens,
OVERDUE_SEND = 24 * 3600  # and so is anything when no send has worked for this many seconds
SPENT_DAYS = 8
MAX_BODY = 4000  # bytes; the server refuses more than 4096
MAX_FILES = 8  # a day's files, before they are merged into one
MAX_MERGE = 200  # files read in one go
MAX_OUTBOX = 30  # reports waiting for an answer
MAX_POSTS = 8  # reports in one send
REFUSED = (400, 413, 415)  # the server will never take this report
NEWER = ("schema", "ram_gb", "threads")  # numbers a newer report replaces; other numbers add up

_url_override = None  # tests: a local address in place of the library's
_reporter = None
_start_lock = threading.Lock()
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FILE = re.compile(r"^(\d{4}-\d{2}-\d{2})_[^.]+(\.claimed)?\.json$")

# neutts 2.0.0 keeps <day>/<name>.json, and renames a file to <name>.json.claimed-<time>-<sender> while it sends it.
_CLAIMED = ".claimed-"
STALE_CLAIM = 10 * 60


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
        if _reporter is None or _reporter.pid != os.getpid():
            if not lib.neutts_telemetry_enabled() or _offline():
                return False
            url = _url_override if _url_override is not None else (lib.neutts_telemetry_url() or b"").decode()
            if not url:
                return False
            if _reporter is not None:  # a child of a process that reported: its counts so far are the parent's
                _take(lib)
            try:
                reporter = _Reporter(lib, url, folder())
            except (OSError, RuntimeError):  # no cache folder to write to, or no home folder
                return False
            lib.neutts_telemetry_caller_sends()  # this module sends: the Apple layer stays off
            _reporter = reporter
            reporter.notice()
            reporter.register()
        _reporter.opening()
    return True


def opened():
    """Called once the model is open: the send beside it ends here."""
    if _reporter is not None:
        _reporter.opened()


def keep():
    """Called as a model closes."""
    if _reporter is not None:
        with contextlib.suppress(Exception):
            _reporter.keep()


def called():
    """Called after each call, once its audio is made: nearly always only this comparison."""
    if _reporter is not None and time.monotonic() >= _reporter.save_at:
        with contextlib.suppress(Exception):
            _reporter.save()


def _offline():
    value = os.environ.get("HF_HUB_OFFLINE") or os.environ.get("TRANSFORMERS_OFFLINE") or ""
    return value.upper() in ("1", "ON", "YES", "TRUE")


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
        self.lib, self.url, self.folder = lib, url, where
        self.kept, self.outbox = where / "kept", where / "outbox"
        for d in (self.kept, self.outbox):
            d.mkdir(parents=True, exist_ok=True)
        self.fields = lib.neutts_telemetry_fields()
        self.pid = os.getpid()
        self.lock = threading.Lock()  # keep, within this process
        self.unsaved = {}  # day -> counts a full disk did not take
        self.sender = None  # the thread of a send beside a model that opens
        self.over = False  # Python is exiting
        self.save_at = time.monotonic() + SAVE_EVERY

    def register(self):
        atexit.register(self.at_exit)
        mp = sys.modules.get("multiprocessing")
        if mp is not None and mp.parent_process() is not None:  # a forked worker ends without atexit
            from multiprocessing import util

            util.Finalize(None, self.at_exit, exitpriority=-100)

    # When

    def opening(self):
        """Sends beside the model that opens, if reports are overdue."""
        try:
            if (self.sender is None or not self.sender.is_alive()) and self._overdue():
                self.send_ends = time.monotonic() + BOUND
                self.sender = threading.Thread(
                    target=self._quietly, args=(self.turn, self.send_ends), name="neutts-telemetry", daemon=True
                )
                self.sender.start()
        except Exception:
            self.sender = None

    def opened(self):
        if self.sender is not None:
            # nothing it waits for lasts beyond send_ends; the rest is for its last file changes
            self.sender.join(max(0, self.send_ends - time.monotonic()) + 0.15)

    def at_exit(self):
        if os.getpid() != self.pid or self.over:  # a forked child has its parent's handler: not its own
            return
        ends = time.monotonic() + BOUND
        self._quietly(self.keep)
        self.over = True
        self._quietly(self.turn, ends)

    @staticmethod
    def _quietly(f, *args):
        try:
            f(*args)
        except (Exception, KeyboardInterrupt):
            pass

    def _overdue(self):
        waiting = _names(self.kept) + _names(self.outbox)
        spent = _read(self.folder / "spent.json") if waiting else {}
        days = [n[:10] for n in waiting if n not in spent]
        if not days:
            return False
        state, now = _read(self.folder / "state.json"), time.time()
        if 0 <= now - state.get("tried", 0) < EVERY:
            return False
        if 0 <= now - state.get("hung", 0) < OVERDUE_SEND:  # a look-up that hangs would outlive the open
            return False
        return min(days) < _utc_day(OVERDUE_DAYS) or not 0 <= now - state.get("worked", 0) < OVERDUE_SEND

    # What is kept

    def keep(self):
        """The counts since the last call into a new file."""
        self.save_at = time.monotonic() + SAVE_EVERY  # first, so that calls in other threads don't come here too
        if os.getpid() != self.pid or self.over:
            return
        with self.lock:
            while (report := _take(self.lib)) is not None:
                if not _DAY.match(str(report.get("day", ""))):
                    continue
                report.update(wrapper="python", app_id="python")
                if self.fields >= 3:
                    report["app_version"] = "%d.%d" % sys.version_info[:2]
                self.unsaved[report["day"]] = merge(self.unsaved.get(report["day"], {}), report)
            for day in sorted(self.unsaved):
                name = f"{day}_{os.getpid()}-{uuid.uuid4().hex[:12]}.json"
                _write(self.kept / name, {"names": [], "report": self.unsaved[day]}, keep=True)
                del self.unsaved[day]

    def save(self):
        """keep, for a process that goes on; its files are merged when there are many. A call waits for this."""
        self.keep()
        if len(_names(self.kept)) > MAX_FILES:
            with _locked(self.folder / "lock") as mine:
                if mine:
                    self._merge_days(time.monotonic() + 0.05)

    def turn(self, ends):
        """Tidies the folder and, when it is time, sends."""
        with _locked(self.folder / "lock") as mine:
            if not mine:  # another process is at it
                return
            self._tidy(ends)
            try:
                self._send(ends)
            finally:
                self._merge_days(ends)

    def _merge_days(self, ends):
        """Each day with more than MAX_FILES files into one."""
        for (_, claimed), names in self._groups().items():
            if time.monotonic() >= ends:
                break
            if len(names) > MAX_FILES and not claimed:
                self._merge(names, self.kept)

    def _tidy(self, ends):
        """Stops at `ends`: what is left waits for the next turn."""
        today, oldest, newest = _utc_day(), _utc_day(KEEP_DAYS), _utc_day(-KEEP_DAYS)
        for d in (self.folder, self.kept, self.outbox):
            for part in d.glob(".*.tmp"):
                if time.monotonic() >= ends:
                    return
                with contextlib.suppress(OSError):
                    if _FILE.match(part.name[1:-4]) and _whole(part):
                        os.rename(part, d / part.name[1:-4])
                    elif time.time() - part.stat().st_mtime > 3600:  # a process ended while writing it
                        part.unlink()
        spent = _read(self.folder / "spent.json")
        for d in (self.kept, self.outbox):
            for name in _names(d):
                if time.monotonic() >= ends:
                    return
                if name in spent or not oldest <= name[:10] <= newest:
                    _delete(d / name)
        for day in self.folder.iterdir():
            if time.monotonic() >= ends:
                return
            if _DAY.match(day.name) and day.is_dir() and not day.is_symlink():
                with contextlib.suppress(OSError):
                    self._adopt(day, today)

    def _adopt(self, day, today):
        """Moves neutts 2.0.0's files of a day into kept/. A rename takes a file from any 2.0.0 process at once."""
        for f in list(day.iterdir()):
            base, _, claim = f.name.partition(_CLAIMED)
            if base.startswith(".") or not base.endswith(".json"):
                if day.name < today:
                    _delete(f)
                continue
            if claim and 0 <= time.time() - _claim_time(claim) < STALE_CLAIM:
                continue  # it is being sent
            with contextlib.suppress(OSError):
                os.rename(f, self.kept / f"{day.name}_{base[:-5]}{'.claimed' if claim else ''}.json")
        if day.name < today:
            with contextlib.suppress(OSError):
                day.rmdir()

    def _groups(self):
        """kept/'s files by day. Those a 2.0.0 process may have sent already are a group of their own."""
        groups, spent, tomorrow = {}, self._spent(), _utc_day(-1)
        if spent is None:
            return groups
        for name in _names(self.kept):
            day, claimed = _FILE.match(name).groups()
            if name not in spent and day <= tomorrow:
                groups.setdefault((day, bool(claimed)), []).append(name)
        return groups

    def _spent(self):
        """spent.json; None when another program has locked it."""
        spent = _read(self.folder / "spent.json")
        return None if not spent and (self.folder / "spent.json").exists() else spent

    def _merge(self, names, into):
        """The files as one new file in `into`, which names them; then they are deleted. None: nothing to merge."""
        day = names[0][:10]
        names = sorted(names, key=lambda n: (not _is_merged(n), n))[:MAX_MERGE]
        paths = [self.kept / n for n in names] + [self.outbox / n for n in _names(self.outbox) if n.startswith(day)]
        read, held, spent = {}, set(), self._spent()  # this send may have cleared a report since _groups()
        if spent is None:
            return None
        for path in paths:
            if r := _read(path):
                read[path.name] = r
                held.update(r.get("names", ()))
            elif _is_merged(path.name) and path.exists():
                return None  # locked by another program: the files it names would be counted twice
        live = [n for n in names if n in read and n not in held and n not in spent]
        if not live or into == self.kept and len(live) < 2:
            return None
        report = {}
        for n in sorted(live, key=lambda n: (_mtime(self.kept / n), n)):
            report = merge(report, read[n].get("report", read[n]))  # a 2.0.0 file is the report itself
        used = sorted(live + [n for n in held if (self.kept / n).exists()])
        new = into / f"{day}_{hashlib.sha256((day + ' '.join(used)).encode()).hexdigest()}.json"
        _write(new, {"names": used, "report": report, "claimed": ".claimed." in names[0]})
        for n in used:
            _delete(self.kept / n)
        return new

    # Sending

    def _send(self, ends):
        groups, waiting = self._groups(), [self.outbox / n for n in _names(self.outbox)]
        if not groups and not waiting:
            return
        state, now = _read(self.folder / "state.json"), time.time()
        if 0 <= now - state.get("tried", 0) < EVERY:
            return
        state["tried"] = now
        _write(self.folder / "state.json", state)  # a folder that can't be written to sends nothing

        today = _utc_day()
        try:
            link = _Link(self.url, ends)
        except _Hung:
            state["hung"] = now
            _write(self.folder / "state.json", state)
            raise
        with contextlib.closing(link):
            posts = 0
            # while no answer comes, a send gets one report across: first one that never went out, then finished days
            stalled = bool(waiting) and not 0 <= now - state.get("worked", 0) < OVERDUE_SEND
            for old in [p for p in waiting if "posted" not in _read(p)][:MAX_POSTS] if stalled else []:
                posts += 1
                waiting.remove(old)
                if not self._post(link, old, state):
                    return
            # an outbox file is made only now that the server is there: offline, the counts stay in kept/
            for key in sorted(groups, key=lambda k: ((k[0] < today) != stalled, k)):
                if posts == MAX_POSTS or time.monotonic() >= ends:
                    break
                if len(waiting) + posts >= MAX_OUTBOX and not self._drop(waiting):
                    break
                if (new := self._merge(groups[key], self.outbox)) is not None:
                    posts += 1
                    if not self._post(link, new, state):
                        return
            for old in waiting[: MAX_POSTS - posts]:
                if not self._post(link, old, state):
                    return

    def _drop(self, waiting):
        """Makes room in the outbox: the report posted most often goes. The server most likely has it."""
        out = {p: _read(p) for p in waiting}
        old = max(waiting, key=lambda p: out[p].get("posted", 0))
        if not out[old].get("posted"):
            return False
        if not self._clear(old, out[old]["names"]):
            return False
        waiting.remove(old)
        return True

    def _post(self, link, path, state):
        """Sends an outbox file and, once the server has answered for it, clears it. Whether to go on."""
        out = _read(path)
        if not out:
            return True
        report = dict(out["report"])
        if not out.get("claimed"):  # without an id the server compares the report with those 2.0.0 sent
            report["report_id"] = path.stem[11:]
        try:
            status = link.post(_body(report))
        except _Late:
            _write(path, {**out, "posted": out.get("posted", 0) + 1})
            raise
        if not 200 <= status < 300 and status not in REFUSED:
            _write(path, {"posted": 0, **out})
            return False
        if status not in REFUSED:
            state["worked"] = time.time()
            state.pop("hung", None)
            _write(self.folder / "state.json", state)
        self._clear(path, out["names"])
        return status == 204

    def _clear(self, path, names):
        """Deletes a report and the files it was made from. Whether it could."""
        left = [n for n in names if not _delete(self.kept / n)]
        if left:
            today, oldest, spent = _utc_day(), _utc_day(SPENT_DAYS), self._spent()
            if spent is None:  # the report stays, so that the files it names are not counted again
                return False
            spent = {n: d for n, d in spent.items() if d >= oldest or (self.kept / n).exists()}
            _write(self.folder / "spent.json", {**spent, **{n: today for n in left}})
        _delete(path)
        return True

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


class _Hung(OSError):
    """Looking up the server's name took too long."""


class _Late(OSError):
    """All of a report was sent, and no answer came in time."""


class _Link:
    """A connection to the server. Every step ends by `ends` (time.monotonic), or raises OSError."""

    def __init__(self, url, ends):
        self.url, self.ends, self.sock = urllib.parse.urlsplit(url), ends, None
        port = self.url.port or (443 if self.url.scheme == "https" else 80)
        proxy, addresses = self._route(port)
        try:
            self._connect(addresses)
            if proxy is not None:
                self._tunnel(proxy, port)
            if self.url.scheme == "https":
                context = _tls()
                self.sock.settimeout(self._left())
                self.sock = context.wrap_socket(self.sock, server_hostname=self.url.hostname.encode())
        except BaseException:
            self.close()
            raise

    def _left(self):
        left = self.ends - time.monotonic()
        if left <= 0:
            raise TimeoutError("out of time")
        return left

    def _route(self, port):
        """The proxy, if there is one, and the addresses to connect to. Looking up a name can't be given a time limit,
        so a thread does it, and is left behind when it takes too long."""
        found = []

        def look_up():
            with contextlib.suppress(Exception):
                proxy, host = urllib.request.getproxies().get(self.url.scheme), self.url.hostname
                if proxy and not urllib.request.proxy_bypass(host):
                    proxy = urllib.parse.urlsplit(proxy if "://" in proxy else "http://" + proxy)
                    to = proxy.hostname, proxy.port or 80
                else:
                    proxy, to = None, (host, port)
                # as bytes, the name needs no import of the idna codec
                found.append((proxy, socket.getaddrinfo(to[0].encode(), to[1], type=socket.SOCK_STREAM)))

        thread = threading.Thread(target=look_up, name="neutts-telemetry-dns", daemon=True)
        thread.start()
        thread.join(self._left())
        if not found:
            raise _Hung() if thread.is_alive() else OSError("no address")
        return found[0]

    def _connect(self, addresses):
        first = {}  # one address of each family: IPv4, then IPv6
        for family, _, _, _, address in sorted(addresses, key=lambda a: a[0] != socket.AF_INET):
            first.setdefault(family, address)
        for i, (family, address) in enumerate(first.items()):
            try:
                self.sock = socket.socket(family, socket.SOCK_STREAM)
                self.sock.settimeout(self._left() / (len(first) - i))
                self.sock.connect(address)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return
            except OSError:
                self.close()
                if i == len(first) - 1:
                    raise

    def _tunnel(self, proxy, port):
        to = f"{self.url.hostname}:{port}"
        head = f"CONNECT {to} HTTP/1.1\r\nHost: {to}\r\n"
        if proxy.username is not None:
            user = f"{urllib.parse.unquote(proxy.username)}:{urllib.parse.unquote(proxy.password or '')}"
            head += f"Proxy-Authorization: Basic {base64.b64encode(user.encode()).decode()}\r\n"
        if self._ask(head.encode() + b"\r\n") != 200:
            raise OSError("the proxy refused")

    def post(self, body):
        """The status of the server's answer; 0: none, though all of the report was sent."""
        head = (
            f"POST {self.url.path or '/'} HTTP/1.1\r\nHost: {self.url.netloc}\r\nUser-Agent: neutts\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        )
        self.sock.settimeout(self._left())
        self.sock.sendall(head.encode() + body)
        try:
            return self._ask(b"")
        except TimeoutError:
            raise _Late() from None
        except (OSError, ValueError, IndexError):  # it hung up, or this was no HTTP answer
            return 0

    def _ask(self, data):
        self.sock.settimeout(self._left())
        self.sock.sendall(data)
        answer = b""
        while b"\r\n\r\n" not in answer:
            self.sock.settimeout(self._left())
            more = self.sock.recv(4096)
            if not more or len(answer) > 65536:
                raise OSError("no answer")
            answer += more
        return int(answer.split(None, 2)[1])

    def close(self):
        if self.sock is not None:
            self.sock.close()


def _body(report):
    """The report as sent. Past MAX_BODY its per-key maps become one key each, "other": the counts stay."""
    for k in (None, "voices", "unsupported_languages", "errors", "languages"):
        if report.get(k):
            report[k] = {"other": sum(report[k].values())}
        body = json.dumps(report, separators=(",", ":")).encode("ascii")
        if len(body) <= MAX_BODY:
            break
    return body


def _tls():
    # certifi's certificates when it is installed: Python from python.org on a Mac has none of its own until its
    # "Install Certificates" is run. Otherwise the system's.
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


@contextlib.contextmanager
def _locked(path):
    """Whether this process got the lock. The system gives it back when a process ends, however it ends."""
    with open(path, "ab") as f:

        def lock(on):
            if msvcrt is None:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB if on else fcntl.LOCK_UN)
            else:
                os.lseek(f.fileno(), 0, os.SEEK_SET)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK if on else msvcrt.LK_UNLCK, 1)

        try:
            lock(True)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            lock(False)


def _is_merged(name):
    return len(name) == len("2026-01-01_.json") + 64


def _names(d):
    try:
        return sorted(n for n in os.listdir(d) if _FILE.match(n))
    except OSError:
        return []


def _read(path):
    """The dict in a file; {} when there is none. A file that isn't one is deleted."""
    try:
        data = path.read_bytes()
    except OSError:
        return {}
    try:
        value = json.loads(data)
    except ValueError:
        value = None
    if not isinstance(value, dict):
        _delete(path)
        return {}
    return value


def _whole(path):
    """Whether all of the file was written."""
    try:
        return isinstance(json.loads(path.read_bytes()), dict)
    except ValueError:
        return False


def _write(path, value, keep=False):
    """All of the file or, when that fails, none of it. keep: a file that was written but can't be renamed stays, for
    _tidy, and counts as written. _tidy may also have renamed it first."""
    part = path.with_name(f".{path.name if keep else uuid.uuid4().hex}.tmp")
    try:
        part.write_text(json.dumps(value, separators=(",", ":"), sort_keys=True), encoding="ascii")
    except OSError:
        _delete(part)
        raise
    try:
        os.replace(part, path)
    except OSError:
        if not keep:
            _delete(part)
            raise


def _delete(path):
    """Whether the file is gone."""
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        return False
    return True


def _mtime(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return 0


def _claim_time(claim):
    try:
        return int(claim.split("-", 1)[0])
    except ValueError:
        return 0
