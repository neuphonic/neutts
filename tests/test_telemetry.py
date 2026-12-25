"""The usage report from Python (neutts/_telemetry.py). Most tests use a stand-in for the library; the last ones need
the built library, and the model (NEUTTS_MINI_MODEL)."""

import ctypes as C
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from neutts import _runtime, _telemetry

MODEL = os.environ.get("NEUTTS_MINI_MODEL")
CI_VARIABLES = ("CI", "CONTINUOUS_INTEGRATION", "GITHUB_ACTIONS", "GITLAB_CI", "BUILDKITE", "JENKINS_URL", "TF_BUILD",
                "CIRCLECI", "TRAVIS", "TEAMCITY_VERSION", "BITRISE_IO", "XCTestConfigurationFilePath")


def day(days_ago=0):
    return (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y-%m-%d")


def report(**counts):
    r = {"schema": 1, "day": day(), "sdk_version": "1.0.0", "build": "source", "wrapper": "c",
         "app_id": "python3.12", "platform": "linux", "threads": 4, "synth_oneshot": 1,
         "text_length": [1, 0, 0, 0, 0], "languages": {"en": 1}}
    r.update(counts)
    return r


class FakeLib:
    """neutts_telemetry_* as the library has them, with the reports to hand out queued up."""

    def __init__(self, url=b"http://127.0.0.1:9/report", enabled=1, fields=3):
        self.url, self.enabled, self.fields, self.reports, self.caller_sends = url, enabled, fields, [], 0
        self._keep = []

    def neutts_telemetry_enabled(self):
        return self.enabled

    def neutts_telemetry_fields(self):
        return self.fields

    def neutts_telemetry_url(self):
        return self.url

    def neutts_telemetry_caller_sends(self):
        self.caller_sends += 1

    def neutts_telemetry_report(self, out):
        if not self.reports:
            out._obj.value = None
            return 0
        text = C.create_string_buffer(json.dumps(self.reports.pop(0)).encode())
        self._keep.append(text)
        out._obj.value = C.addressof(text)
        return 0

    def neutts_string_free(self, p):
        pass


class Server:
    """A local stand-in for the server: stores each report_id once, as the real one does, and answers with status.
    hold: seconds before it answers."""

    def __init__(self, status=204, hold=0):
        self.status, self.hold, self.posts, self.connections = status, hold, [], 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                outer.connections += 1
                super().setup()

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                assert len(body) <= 4096 and self.headers["Content-Type"] == "application/json"
                outer.posts.append(json.loads(body))
                time.sleep(outer.hold)
                self.send_response(outer.status)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/report"
        threading.Thread(target=self.httpd.serve_forever, args=(0.02,), daemon=True).start()

    def total(self, which=None):
        """One-shot calls stored, of a day or of all."""
        stored = {p.get("report_id", i): p for i, p in enumerate(self.posts)}
        return sum(p["synth_oneshot"] for p in stored.values() if which in (None, p["day"]))

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    s = Server()
    yield s
    s.close()


def files(folder, which="kept"):
    d = folder / which
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


def reporter(server, folder, *reports):
    """A process's reporter, which has kept each of the reports in a file of its own."""
    r = _telemetry._Reporter(FakeLib(), getattr(server, "url", server), folder)
    for counted in reports:
        r.lib.reports.append(counted)
        r.keep()
    return r


def exit_of(r):
    """What a process does as it exits; the seconds it took."""
    start = time.monotonic()
    r.over = False
    r.at_exit()
    return time.monotonic() - start


def later(folder, seconds=_telemetry.EVERY + 1):
    """As if the folder's last send were longer ago."""
    state = json.loads((folder / "state.json").read_text())
    (folder / "state.json").write_text(json.dumps({k: v - seconds for k, v in state.items()}))


def test_merge():
    a = report(synth_oneshot=2, threads=4, languages={"en": 2}, text_length=[1, 1, 0, 0, 0])
    b = report(synth_oneshot=3, threads=8, languages={"en": 1, "fr": 4}, text_length=[0, 2, 0, 0, 1],
               sdk_version="1.0.1")
    m = _telemetry.merge(a, b)
    assert m["synth_oneshot"] == 5
    assert m["threads"] == 8 and m["schema"] == 1  # replaced, not added up
    assert m["languages"] == {"en": 3, "fr": 4}
    assert m["text_length"] == [1, 3, 0, 0, 1]
    assert m["sdk_version"] == "1.0.1"
    assert _telemetry.merge({}, a) == a


def test_keep_says_python_never_the_program(tmp_path):
    r = reporter("http://x", tmp_path, report(app_id="my-secret-project", wrapper="c"))
    r.keep()  # nothing more counted: no second file
    (name,) = files(tmp_path)
    kept = json.loads((tmp_path / "kept" / name).read_text())["report"]
    assert name.startswith(day()) and kept["app_id"] == "python" and kept["wrapper"] == "python"
    assert kept["app_version"] == "%d.%d" % sys.version_info[:2]
    assert "my-secret-project" not in (tmp_path / "kept" / name).read_text()


def test_keep_below_level_3_adds_no_version(tmp_path):
    r = _telemetry._Reporter(FakeLib(fields=2), "http://x", tmp_path)
    r.lib.reports.append(report())
    r.keep()
    (name,) = files(tmp_path)
    kept = json.loads((tmp_path / "kept" / name).read_text())["report"]
    assert kept["app_id"] == "python" and "app_version" not in kept


def test_exit_sends_each_day_as_one_report(tmp_path, server):
    r = reporter(server, tmp_path, report(day=day(1), synth_oneshot=1), report(day=day(1), synth_oneshot=2),
                 report(synth_oneshot=4))
    names = [n for n in files(tmp_path) if n.startswith(day(1))]
    exit_of(r)
    assert [(p["day"], p["synth_oneshot"]) for p in server.posts] == [(day(), 4), (day(1), 3)]  # today's first
    assert server.posts[1]["languages"] == {"en": 2} and server.posts[1]["app_id"] == "python"
    assert server.posts[1]["report_id"] == hashlib.sha256((day(1) + " ".join(sorted(names))).encode()).hexdigest()
    assert server.connections == 1
    assert files(tmp_path) == files(tmp_path, "outbox") == []


def test_one_send_in_ten_minutes(tmp_path, server):
    exit_of(reporter(server, tmp_path, report()))
    for _ in range(3):
        exit_of(reporter(server, tmp_path, report()))
    assert len(server.posts) == 1 and len(files(tmp_path)) == 3
    later(tmp_path)
    exit_of(reporter(server, tmp_path, report()))
    assert len(server.posts) == 2 and server.total() == 5  # the rest of today, as a report of its own


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_report_not_taken_goes_again_under_its_id(tmp_path, server, status):
    server.status = status
    exit_of(reporter(server, tmp_path, report()))
    assert files(tmp_path) == [] and len(files(tmp_path, "outbox")) == 1
    server.status = 204
    later(tmp_path)
    exit_of(reporter(server, tmp_path, report()))
    assert len(server.posts) == 3 and server.posts[0] == server.posts[2]  # the new counts, then the old report
    assert server.total() == 2 and files(tmp_path, "outbox") == []


@pytest.mark.parametrize("status", _telemetry.REFUSED)
def test_a_report_the_server_refuses_is_dropped(tmp_path, server, status):
    server.status = status
    exit_of(reporter(server, tmp_path, report()))
    assert len(server.posts) == 1 and files(tmp_path) == files(tmp_path, "outbox") == []


def test_unreachable_server_keeps_the_counts(tmp_path, server):
    assert exit_of(reporter("http://127.0.0.1:9/report", tmp_path, report())) < 0.5  # nothing listens on port 9
    assert len(files(tmp_path)) == 1 and files(tmp_path, "outbox") == []
    later(tmp_path)
    exit_of(reporter(server, tmp_path))
    assert server.total() == 1


def test_exit_is_never_late(tmp_path, monkeypatch, server):
    server.hold = 3
    assert exit_of(reporter(server, tmp_path / "a", report())) < 0.5
    assert len(files(tmp_path / "a", "outbox")) == 1  # stored there, but not known here: it goes again
    server.hold = 0
    later(tmp_path / "a")
    exit_of(reporter(server, tmp_path / "a"))
    assert len(server.posts) == 2 and server.total() == 1

    monkeypatch.setattr(_telemetry.socket, "getaddrinfo", lambda *a, **k: time.sleep(3))
    assert exit_of(reporter(server, tmp_path / "b", report())) < 0.5
    assert len(files(tmp_path / "b")) == 1

    later(tmp_path / "b")  # for a day no model that opens looks the name up
    r = reporter(server, tmp_path / "b", report(day=day(_telemetry.OVERDUE_DAYS + 1)))
    r.opening()
    assert r.sender is None
    later(tmp_path / "b", _telemetry.OVERDUE_SEND)
    r.opening()
    assert r.sender is not None
    r.sender.join()  # its file changes end before the next test


def test_a_server_that_always_answers_late_gets_every_count(tmp_path, monkeypatch, server):
    monkeypatch.setattr(_telemetry, "BOUND", 0.1)
    server.hold = 0.3  # it stores each report, and answers after the sender has gone
    runs = _telemetry.MAX_OUTBOX + 10
    for _ in range(runs):
        exit_of(reporter(server, tmp_path, report()))
        later(tmp_path)
    assert server.total() == runs and len(files(tmp_path, "outbox")) <= _telemetry.MAX_OUTBOX


def test_a_late_server_gets_a_report_whose_first_send_broke_off(tmp_path, monkeypatch, server):
    monkeypatch.setattr(_telemetry, "BOUND", 0.1)

    def out_of_time(self, body):
        raise TimeoutError

    with monkeypatch.context() as m:
        m.setattr(_telemetry._Link, "post", out_of_time)
        exit_of(reporter(server, tmp_path, report(day=day(1))))
    assert len(files(tmp_path, "outbox")) == 1
    server.hold = 0.3
    for _ in range(3):  # each run has new counts to send
        later(tmp_path)
        exit_of(reporter(server, tmp_path, report()))
    assert server.total(day(1)) == 1


def test_a_full_outbox_and_files_that_cannot_be_deleted_count_once(tmp_path, monkeypatch, server):
    unlink = os.unlink

    def held(path, *args, **kwargs):
        if "kept" in str(path) and str(path).endswith(".json"):
            raise PermissionError
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", held)
    monkeypatch.setattr(_telemetry, "BOUND", 0.1)
    monkeypatch.setattr(_telemetry, "MAX_OUTBOX", 3)
    server.hold = 0.3
    for _ in range(8):
        exit_of(reporter(server, tmp_path, report()))
        later(tmp_path)
    # a busy machine can end a 0.1 s send before its reports are across: later sends that get answers deliver them
    monkeypatch.setattr(_telemetry, "BOUND", 2)
    server.hold = 0
    for _ in range(6):
        exit_of(reporter(server, tmp_path))
        later(tmp_path)
    assert server.total() == 8


def test_opening_a_model_stops_slow_file_work_in_time(tmp_path, monkeypatch, server):
    adopt = _telemetry._Reporter._adopt

    def slow(self, *args):
        time.sleep(0.05)
        adopt(self, *args)

    monkeypatch.setattr(_telemetry._Reporter, "_adopt", slow)
    for i in range(40):
        (tmp_path / day(i + 3)).mkdir(parents=True)
    r = reporter(server, tmp_path, report(day=day(_telemetry.OVERDUE_DAYS + 1)))
    start = time.monotonic()
    r.opening()
    r.opened()
    assert time.monotonic() - start < 0.5 and not r.sender.is_alive()


def test_a_file_that_cannot_be_deleted_is_counted_once(tmp_path, monkeypatch, server):
    unlink = os.unlink

    def locked(path, *args, **kwargs):
        if "kept" in str(path):
            raise PermissionError(path)
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", locked)
    exit_of(reporter(server, tmp_path, report(synth_oneshot=5)))
    assert len(files(tmp_path)) == 1 and files(tmp_path, "outbox") == []
    for _ in range(3):
        later(tmp_path)
        exit_of(reporter(server, tmp_path, report()))
    assert server.total() == 8 and len(server.posts) == 4
    later(tmp_path, _telemetry.OVERDUE_SEND)
    r = reporter(server, tmp_path)
    r.opening()
    assert r.sender is None  # nothing waits
    monkeypatch.setattr(os, "unlink", unlink)
    later(tmp_path)
    exit_of(reporter(server, tmp_path, report()))
    assert server.total() == 9 and files(tmp_path) == []


def test_files_already_reported_are_counted_once_when_their_list_is_locked(tmp_path, monkeypatch, server):
    unlink, read = os.unlink, _telemetry._read

    def locked(path, *args, **kwargs):
        if "kept" in str(path):
            raise PermissionError(path)
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", locked)
    exit_of(reporter(server, tmp_path, report(synth_oneshot=5)))
    server.status = 503
    later(tmp_path)
    exit_of(reporter(server, tmp_path, report()))
    server.status = 204
    monkeypatch.setattr(_telemetry, "_read", lambda path: {} if path.name == "spent.json" else read(path))
    later(tmp_path)
    exit_of(reporter(server, tmp_path))
    monkeypatch.setattr(_telemetry, "_read", read)
    for _ in range(2):
        later(tmp_path)
        exit_of(reporter(server, tmp_path, report()))
    assert server.total() == 8 and files(tmp_path, "outbox") == []


def test_a_file_that_cannot_be_renamed_is_counted_once(tmp_path, monkeypatch, server):
    replace = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError(b)))
    r = reporter(server, tmp_path, report(synth_oneshot=5))
    r.keep()
    assert len(files(tmp_path)) == 1 and not r.unsaved
    (tmp_path / "kept" / f".{day()}_1-a.json.tmp").write_text('{"names":[],"rep')  # still being written
    monkeypatch.setattr(os, "replace", replace)
    exit_of(reporter(server, tmp_path, report()))
    assert server.total() == 6 and files(tmp_path) == [f".{day()}_1-a.json.tmp"]


@pytest.mark.parametrize("step", range(26))
def test_a_process_that_dies_while_sending(tmp_path, monkeypatch, server, step):
    """It dies at its step-th change to the folder, before or after the change; the next processes finish the work."""
    steps = [step]

    def dies(change):
        def f(*args, **kwargs):
            steps[0] -= 1
            if steps[0] == -1:
                raise SystemExit
            change(*args, **kwargs)
            steps[0] -= 1
            if steps[0] == -1:
                raise SystemExit
        return f

    r = reporter(server, tmp_path, *[report(day=day(1), synth_oneshot=n) for n in (1, 2, 4)], report(synth_oneshot=8))
    with monkeypatch.context() as m:
        m.setattr(os, "unlink", dies(os.unlink))
        m.setattr(os, "replace", dies(os.replace))
        with pytest.raises(SystemExit):
            exit_of(r)
    if (tmp_path / "state.json").exists():
        later(tmp_path)
    exit_of(reporter(server, tmp_path))
    assert server.total(day(1)) == 7 and server.total(day()) == 8
    left = files(tmp_path) + files(tmp_path, "outbox")
    assert all(n.startswith(".") for n in left)  # half-written files: they go after an hour


def test_a_folder_that_cannot_be_written_to_sends_nothing(tmp_path, monkeypatch, server):
    r = reporter(server, tmp_path)
    r.lib.reports.append(report())

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(_telemetry.Path, "write_text", full)
        exit_of(r)
    assert server.posts == [] and files(tmp_path) == []
    exit_of(r)  # there is space again: the counts were not lost
    assert server.total() == 1


def test_counts_go_after_30_days(tmp_path, server):
    exit_of(reporter(server, tmp_path, report(day=day(31)), report(day=day(30), synth_oneshot=2)))
    assert [p["day"] for p in server.posts] == [day(30)] and files(tmp_path) == []


def test_a_month_offline_stays_small(tmp_path, server):
    for days_ago in range(30, 0, -1):
        for _ in range(20):
            exit_of(reporter("http://127.0.0.1:9/report", tmp_path, report(day=day(days_ago))))
            later(tmp_path)
    assert sum(f.stat().st_size for f in tmp_path.rglob("*") if f.is_file()) < 300_000
    while files(tmp_path):
        later(tmp_path)
        exit_of(reporter(server, tmp_path))
    assert server.total() == 600 and all(server.total(day(n)) == 20 for n in range(1, 31))


def test_processes_exiting_at_once_send_each_count_once(tmp_path, server):
    rs = [reporter(server, tmp_path, report()) for _ in range(40)]
    threads = [threading.Thread(target=exit_of, args=(r,)) for r in rs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert server.connections == 1
    later(tmp_path)
    exit_of(reporter(server, tmp_path))
    assert server.total() == 40 and files(tmp_path) == []


def test_files_of_neutts_2_0_0(tmp_path, server):
    d, now = tmp_path / day(1), int(time.time())
    d.mkdir(parents=True)
    (d / "1-a.json").write_text(json.dumps(report(day=day(1), synth_oneshot=1)))
    (d / f"2-b.json.claimed-{now}-9-c").write_text(json.dumps(report(day=day(1), synth_oneshot=2)))  # being sent
    (d / f"3-d.json.claimed-{now - _telemetry.STALE_CLAIM - 1}-9-e").write_text(  # sent already, or not
        json.dumps(report(day=day(1), synth_oneshot=4)))
    exit_of(reporter(server, tmp_path))
    assert [p["synth_oneshot"] for p in server.posts] == [1, 4]
    assert "report_id" in server.posts[0] and "report_id" not in server.posts[1]
    assert files(tmp_path, day(1)) == [f"2-b.json.claimed-{now}-9-c"]


def test_opening_a_model_sends_only_what_is_overdue(tmp_path, server):
    def opened(r):
        r.opening()
        r.opened()

    r = reporter(server, tmp_path)
    opened(r)  # nothing waits
    exit_of(reporter(server, tmp_path, report()))
    later(tmp_path)
    opened(reporter(server, tmp_path, report()))  # a send worked today
    assert len(server.posts) == 1
    later(tmp_path, _telemetry.OVERDUE_SEND)
    r = reporter(server, tmp_path)
    opened(r)
    assert len(server.posts) == 2 and not r.sender.is_alive()
    later(tmp_path)
    opened(reporter(server, tmp_path, report(day=day(_telemetry.OVERDUE_DAYS))))
    assert len(server.posts) == 2
    opened(reporter(server, tmp_path, report(day=day(_telemetry.OVERDUE_DAYS + 1))))
    assert server.total() == 4


def test_calls_keep_the_counts_every_15_minutes(tmp_path, monkeypatch, server):
    clock = [time.monotonic()]
    writes, write = [], _telemetry._write
    with monkeypatch.context() as m:
        m.setattr(_telemetry.time, "monotonic", lambda: clock[0])
        m.setattr(_telemetry, "_write", lambda path, *a, **k: (writes.append(path), write(path, *a, **k)))
        r = reporter(server, tmp_path)
        m.setattr(_telemetry, "_reporter", r)

        def call(after):
            clock[0] += after
            r.lib.reports.append(report())
            _telemetry.called()

        for _ in range(89):
            call(10)
        assert files(tmp_path) == []  # 14 minutes 50
        call(10)
        assert len(files(tmp_path)) == len(writes) == 1 and r.lib.reports == []
        call(890)
        r.keep()  # a model closes: the 15 minutes start again
        call(890)
        assert len(writes) == 2
        call(10)
        assert len(writes) == 3
        for _ in range(96):  # a day of calls in a process that never ends
            call(_telemetry.SAVE_EVERY)
            assert len(files(tmp_path)) <= _telemetry.MAX_FILES
        assert len(writes) < 3 + 96 * 1.2
    assert server.posts == []  # nothing is sent beside calls
    exit_of(r)
    assert server.total() == 90 + 3 + 96 and files(tmp_path) == []


def test_a_save_that_fails_does_not_stop_the_call(tmp_path, monkeypatch, server):
    r = reporter(server, tmp_path)
    monkeypatch.setattr(_telemetry, "_reporter", r)
    tried = []

    def full(*args, **kwargs):
        tried.append(1)
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(_telemetry.Path, "write_text", full)
        r.save_at = 0
        for _ in range(5):
            r.lib.reports.append(report())
            _telemetry.called()
    assert len(tried) == 1 and files(tmp_path) == []  # the next try is 15 minutes later
    exit_of(r)
    assert server.total() == 5


def test_saves_count_once_beside_sends_and_reports_without_an_answer(tmp_path, monkeypatch, server):
    """Three processes that go on, while others exit, answers come late and some files can't be deleted."""
    unlink = os.unlink

    def held(path, *args, **kwargs):
        if "kept" in str(path) and str(path).endswith(("1.json", "7.json", "c.json")):
            raise PermissionError
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", held)
    monkeypatch.setattr(_telemetry, "BOUND", 0.1)
    monkeypatch.setattr(_telemetry, "MAX_OUTBOX", 3)
    running = [reporter(server, tmp_path) for _ in range(3)]
    made = 0
    for turn in range(12):
        for r in running * 4:
            r.lib.reports.append(report())
            r.save()
            made += 1
        server.hold = 0.3 if turn % 3 else 0
        exit_of(reporter(server, tmp_path, report()))
        made += 1
        later(tmp_path)
    server.hold = 0
    for _ in range(4):
        exit_of(reporter(server, tmp_path))
        later(tmp_path)
    assert server.total() == made


@pytest.mark.skipif(sys.platform == "win32", reason="no SIGTERM")
def test_a_process_stopped_by_sigterm_keeps_all_but_the_last_15_minutes(tmp_path, server):
    code = f"""
import os, signal, sys
sys.path[:0] = {sys.path!r}
from pathlib import Path
from tests.test_telemetry import FakeLib, report
from neutts import _telemetry
_telemetry._url_override = {server.url!r}
_telemetry.folder = lambda: Path({str(tmp_path / "t")!r})
lib = FakeLib()
assert _telemetry.start(lib)
for n in range(1, 6):
    if n == 4:
        _telemetry._reporter.save_at -= _telemetry.SAVE_EVERY  # 15 minutes have passed
    lib.reports.append(report())
    _telemetry.called()
os.kill(os.getpid(), signal.SIGTERM)
"""
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    assert subprocess.run([sys.executable, "-c", code], env=env).returncode == -signal.SIGTERM
    assert len(files(tmp_path / "t")) == 1 and server.posts == []
    exit_of(reporter(server, tmp_path / "t"))
    assert server.total() == 4


def test_a_large_report_is_folded_to_what_the_server_takes(tmp_path, server):
    errors = {f"neutts_function_{i}:INTERNAL": 1 for i in range(200)}
    exit_of(reporter(server, tmp_path, report(errors=errors)))
    assert server.posts[0]["errors"] == {"other": 200} and server.posts[0]["languages"] == {"en": 1}


def test_through_a_proxy(tmp_path, monkeypatch):
    seen = []

    class Proxy(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_CONNECT(self):
            seen.append((self.path, self.headers["Proxy-Authorization"]))
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["synth_oneshot"])
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True).start()
    monkeypatch.setenv("http_proxy", f"http://me:pass@127.0.0.1:{httpd.server_port}")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    exit_of(reporter("http://server.invalid/report", tmp_path, report()))
    httpd.shutdown()
    httpd.server_close()
    assert seen == [("server.invalid:80", "Basic bWU6cGFzcw=="), 1]


def test_no_address_no_report(monkeypatch, tmp_path):
    monkeypatch.setattr(_telemetry, "_reporter", None)
    monkeypatch.setattr(_telemetry, "_url_override", None)  # the library's, which is empty here
    monkeypatch.setattr(_telemetry, "folder", lambda: tmp_path / "t")
    lib = FakeLib(url=b"")
    assert not _telemetry.start(lib)
    assert lib.caller_sends == 0 and not (tmp_path / "t").exists()


@pytest.mark.parametrize("enabled, variable", [(0, None), (1, "HF_HUB_OFFLINE"), (1, "TRANSFORMERS_OFFLINE")])
def test_turned_off(monkeypatch, tmp_path, capsys, enabled, variable):
    monkeypatch.setattr(_telemetry, "_reporter", None)
    monkeypatch.setattr(_telemetry, "_url_override", None)
    monkeypatch.setattr(_telemetry, "folder", lambda: tmp_path / "t")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    if variable:
        monkeypatch.setenv(variable, "1")
    lib = FakeLib(enabled=enabled)
    assert not _telemetry.start(lib)
    assert lib.caller_sends == 0 and not (tmp_path / "t").exists()
    assert "NEUTTS_TELEMETRY" not in capsys.readouterr().err  # no notice when nothing reports


def test_start(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(_telemetry, "_reporter", None)
    monkeypatch.setattr(_telemetry, "_url_override", None)
    monkeypatch.setattr(_telemetry, "folder", lambda: tmp_path / "t")
    monkeypatch.setattr(_telemetry._Reporter, "register", lambda self: None)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    lib = FakeLib()
    assert _telemetry.start(lib) and _telemetry.start(lib)
    assert lib.caller_sends == 1  # the Apple layer stays off: this module sends
    assert _telemetry._reporter.sender is None  # nothing waits: no thread
    assert _telemetry._reporter.url == "http://127.0.0.1:9/report"
    assert capsys.readouterr().err.count("NEUTTS_TELEMETRY=0") == 1  # the notice, once
    monkeypatch.setattr(_telemetry, "_reporter", None)
    assert _telemetry.start(lib)
    assert "NEUTTS_TELEMETRY" not in capsys.readouterr().err  # once per user, not per process


def test_a_forked_child_drops_its_parents_counts(monkeypatch, tmp_path):
    monkeypatch.setattr(_telemetry, "_url_override", None)
    monkeypatch.setattr(_telemetry, "folder", lambda: tmp_path / "t")
    monkeypatch.setattr(_telemetry._Reporter, "register", lambda self: None)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    lib = FakeLib()
    parent = _telemetry._Reporter(lib, "http://x", tmp_path / "t")
    parent.pid = -1  # as a child sees its parent's reporter
    monkeypatch.setattr(_telemetry, "_reporter", parent)
    lib.reports.append(report(synth_oneshot=7))
    assert _telemetry.start(lib)
    assert lib.reports == [] and _telemetry._reporter is not parent
    parent.at_exit()  # the parent's exit handler, inherited: does nothing in the child
    parent.keep()
    assert files(tmp_path / "t") == []


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
def test_a_forked_worker_reports_as_it_ends(tmp_path, server):
    """A worker of multiprocessing ends without atexit."""
    code = f"""
import multiprocessing, sys
sys.path[:0] = {sys.path!r}
from pathlib import Path
from tests.test_telemetry import FakeLib, report
from neutts import _telemetry
_telemetry._url_override = {server.url!r}
_telemetry.folder = lambda: Path({str(tmp_path / "t")!r})
def work():
    lib = FakeLib()
    assert _telemetry.start(lib)
    lib.reports.append(report())
w = multiprocessing.get_context("fork").Process(target=work)
w.start()
w.join()
assert w.exitcode == 0
"""
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    assert server.total() == 1


def real_library():
    try:
        return _runtime.load()[0]
    except ImportError as e:
        pytest.skip(str(e))


@pytest.mark.parametrize("variable, value, enabled", [
    (None, None, 1), ("NEUTTS_TELEMETRY", "0", 0), ("NEUTTS_TELEMETRY", "off", 0), ("NEUTTS_TELEMETRY", "0 ", 0),
    ("DO_NOT_TRACK", "1", 0), ("CI", "true", 0), ("GITHUB_ACTIONS", "true", 0),
])
def test_switches(variable, value, enabled):
    lib = real_library()
    switches = CI_VARIABLES + ("NEUTTS_TELEMETRY", "DO_NOT_TRACK")
    env = {k: v for k, v in os.environ.items() if k not in switches}
    if variable:
        env[variable] = value
    elif not lib.neutts_telemetry_enabled():
        if any(k in os.environ for k in switches):
            pytest.skip("reporting is off in this environment, so the build's own setting can't be told")
        enabled = 0  # a build without reporting (NEUTTS_TELEMETRY_DEFAULT -1)
    code = "from neutts import _runtime; print(_runtime.load()[0].neutts_telemetry_enabled())"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    assert out.strip() == str(enabled)


@pytest.mark.skipif(not MODEL, reason="NEUTTS_MINI_MODEL is not set")
def test_end_to_end(monkeypatch, tmp_path, capsys, server):
    """The real library and model: a model left at the build's default reports only in a build that reports by default;
    one opened with telemetry=True is counted at the build's field level, kept as Python's and sent at exit; the
    Apple layer stays off."""
    lib = real_library()
    if not lib.neutts_telemetry_enabled():
        pytest.skip("reporting is off in this environment (CI, NEUTTS_TELEMETRY=0 or DO_NOT_TRACK)")
    from neutts import NeuTTSMini

    caches = os.path.expanduser("~/Library/Caches")
    apple_before = {d for d in os.listdir(caches) if os.path.isdir(os.path.join(caches, d, "neutts-telemetry"))} \
        if sys.platform == "darwin" else set()
    monkeypatch.setattr(_telemetry, "_reporter", None)
    monkeypatch.setattr(_telemetry, "_url_override", server.url)
    monkeypatch.setattr(_telemetry, "folder", lambda: tmp_path / "t")
    monkeypatch.setattr(_telemetry._Reporter, "register", lambda self: None)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    _telemetry._take(lib)  # what other tests counted before
    fields = lib.neutts_telemetry_fields()

    if not lib.neutts_options_default().telemetry:
        plain = NeuTTSMini(MODEL, neural_engine="off", seed=0)
        plain.infer("Not counted.", speaker="arthur")
        assert _telemetry._reporter is None and _telemetry._take(lib) is None
        assert "NEUTTS_TELEMETRY" not in capsys.readouterr().err
        assert not (tmp_path / "t").exists()

    tts = NeuTTSMini(MODEL, neural_engine="off", seed=0, telemetry=True)
    tts.infer("Hello there.", speaker="arthur")
    assert capsys.readouterr().err.count("NEUTTS_TELEMETRY=0") == 1  # the notice, as reporting starts
    r = _telemetry._reporter
    r.keep()
    (name,) = files(tmp_path / "t")
    kept = json.loads((tmp_path / "t" / "kept" / name).read_text())["report"]
    assert kept["app_id"] == "python" and kept["wrapper"] == "python"
    assert kept["model_opens"] == 1 and kept["synth_oneshot"] == 1
    assert ("languages" in kept) == (fields >= 2) and ("app_version" in kept) == (fields >= 3)
    assert ("voices" in kept) == (fields >= 3) and ("os_version" in kept) == (fields >= 3)
    if fields >= 2:
        assert kept["languages"] == {"en": 1}
    if fields >= 3:
        assert kept["voices"] == {"stock:arthur": 1}
    assert "Hello" not in json.dumps(kept) and MODEL not in json.dumps(kept)

    off = NeuTTSMini(MODEL, neural_engine="off", seed=0, telemetry=False)
    off.infer("Not counted.", speaker="arthur")
    off.close()
    assert len(files(tmp_path / "t")) == 1  # nothing counted for the model opened with telemetry=False

    r.save_at = 0  # 15 minutes have passed
    tts.infer("Hello again.", speaker="arthur")
    assert len(files(tmp_path / "t")) == 2 and r.save_at > time.monotonic()
    r.save_at = 0
    list(tts.infer_stream("Hello again.", speaker="arthur"))
    assert len(files(tmp_path / "t")) == 3
    tts.infer("Hello again.", speaker="arthur")
    assert len(files(tmp_path / "t")) == 3
    tts.close()  # keeps what was counted
    assert len(files(tmp_path / "t")) == 4
    exit_of(r)
    assert len(server.posts) == 1 and server.posts[0]["synth_oneshot"] == 3 and server.posts[0]["synth_stream"] == 1
    if sys.platform == "darwin":
        apple_after = {d for d in os.listdir(caches) if os.path.isdir(os.path.join(caches, d, "neutts-telemetry"))}
        assert apple_after == apple_before  # the Apple layer didn't start
