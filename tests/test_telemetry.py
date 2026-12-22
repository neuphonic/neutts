"""The usage report from Python (neutts/_telemetry.py). Most tests use a stand-in for the library; the last ones need
the built library, and the model (NEUTTS_MINI_MODEL)."""

import ctypes as C
import json
import os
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
    """A local stand-in for the server: records what is posted and answers with status."""

    def __init__(self, status=204):
        self.status, self.posts = status, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.posts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(outer.status)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/report"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    s = Server()
    yield s
    s.close()


def files(folder, which):
    d = folder / which
    return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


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
    lib = FakeLib()
    lib.reports.append(report(app_id="my-secret-project", wrapper="c"))
    r = _telemetry._Reporter(lib, "http://x", tmp_path)
    r.keep()
    r.keep()  # nothing more counted: no second file
    (name,) = files(tmp_path, day())
    kept = json.loads((tmp_path / day() / name).read_text())
    assert kept["app_id"] == "python" and kept["wrapper"] == "python"
    assert kept["app_version"] == "%d.%d" % sys.version_info[:2]
    assert "my-secret-project" not in (tmp_path / day() / name).read_text()


def test_keep_below_level_3_adds_no_version(tmp_path):
    lib = FakeLib(fields=2)
    lib.reports.append(report())
    _telemetry._Reporter(lib, "http://x", tmp_path).keep()
    (name,) = files(tmp_path, day())
    kept = json.loads((tmp_path / day() / name).read_text())
    assert kept["app_id"] == "python" and "app_version" not in kept


def test_finished_day_goes_once_as_one_report(tmp_path, server):
    lib = FakeLib()
    a = _telemetry._Reporter(lib, server.url, tmp_path)
    for n in (1, 2):  # two processes' files for yesterday
        lib.reports.append(report(day=day(1), synth_oneshot=n, languages={"en": n}))
        a.keep()
    lib.reports.append(report())  # and today's
    a.flush(send=True)
    assert len(server.posts) == 1
    sent = server.posts[0]
    assert sent["day"] == day(1) and sent["synth_oneshot"] == 3 and sent["languages"] == {"en": 3}
    assert sent["app_id"] == "python"
    assert not (tmp_path / day(1)).exists()
    assert len(files(tmp_path, day())) == 1  # today isn't over: kept, not sent
    a.flush(send=True)
    assert len(server.posts) == 1


def test_failed_send_keeps_the_day(tmp_path):
    s = Server(status=500)
    try:
        lib = FakeLib()
        r = _telemetry._Reporter(lib, s.url, tmp_path)
        lib.reports.append(report(day=day(1)))
        r.keep()
        before = files(tmp_path, day(1))
        r.flush(send=True)
        assert len(s.posts) == 1 and files(tmp_path, day(1)) == before  # back under its own name
        s.status = 204
        r.flush(send=True)
        assert len(s.posts) == 2 and not (tmp_path / day(1)).exists()
    finally:
        s.close()


def test_unreachable_server_keeps_the_day(tmp_path):
    lib = FakeLib()
    r = _telemetry._Reporter(lib, "http://127.0.0.1:9/report", tmp_path)  # nothing listens on port 9
    lib.reports.append(report(day=day(1)))
    r.keep()
    r.flush(send=True)
    assert len(files(tmp_path, day(1))) == 1


def test_old_days_go_unsent(tmp_path, server):
    lib = FakeLib()
    r = _telemetry._Reporter(lib, server.url, tmp_path)
    lib.reports.append(report(day=day(_telemetry.KEEP_DAYS + 1)))
    r.keep()
    r.flush(send=True)
    assert server.posts == [] and not (tmp_path / day(_telemetry.KEEP_DAYS + 1)).exists()


def test_without_send_nothing_goes(tmp_path, server):
    lib = FakeLib()
    r = _telemetry._Reporter(lib, server.url, tmp_path)
    lib.reports.append(report(day=day(1)))
    r.keep()
    r.flush(send=False)
    r.at_exit()
    assert server.posts == [] and len(files(tmp_path, day(1))) == 1


def test_a_day_another_process_is_sending_is_left_alone(tmp_path, server):
    r = _telemetry._Reporter(FakeLib(), server.url, tmp_path)
    d = tmp_path / day(1)
    d.mkdir()
    now = int(time.time())
    (d / f"1-a.json.claimed-{now}-2-b").write_text(json.dumps(report(day=day(1))))
    (d / f"3-c.json.claimed-{now - _telemetry.STALE_CLAIM - 1}-4-d").write_text(  # its process ended
        json.dumps(report(day=day(1), synth_oneshot=5)))
    r.flush(send=True)
    assert len(server.posts) == 1 and server.posts[0]["synth_oneshot"] == 5
    assert files(tmp_path, day(1)) == [f"1-a.json.claimed-{now}-2-b"]


def test_processes_sending_at_once_send_each_count_once(tmp_path, server):
    lib = FakeLib()
    writer = _telemetry._Reporter(lib, server.url, tmp_path)
    for _ in range(40):
        lib.reports.append(report(day=day(1), synth_oneshot=1))
        writer.keep()
    senders = [_telemetry._Reporter(FakeLib(), server.url, tmp_path) for _ in range(4)]  # each its own process
    threads = [threading.Thread(target=s.flush, kwargs={"send": True}) for s in senders]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(p["synth_oneshot"] for p in server.posts) == 40
    assert not (tmp_path / day(1)).exists()


def test_no_address_no_report(monkeypatch, tmp_path):
    monkeypatch.setattr(_telemetry, "_reporter", None)
    monkeypatch.setattr(_telemetry, "_url_override", None)  # the library's, which is empty here
    monkeypatch.setattr(_telemetry, "folder", lambda: tmp_path / "t")
    lib = FakeLib(url=b"")
    assert not _telemetry.start(lib)
    assert lib.caller_sends == 0 and not (tmp_path / "t").exists()


@pytest.mark.parametrize("enabled, offline", [(0, ""), (1, "1")])
def test_turned_off(monkeypatch, tmp_path, capsys, enabled, offline):
    monkeypatch.setattr(_telemetry, "_reporter", None)
    monkeypatch.setattr(_telemetry, "_url_override", None)
    monkeypatch.setattr(_telemetry, "folder", lambda: tmp_path / "t")
    monkeypatch.setenv("HF_HUB_OFFLINE", offline)
    lib = FakeLib(enabled=enabled)
    assert not _telemetry.start(lib)
    assert lib.caller_sends == 0 and not (tmp_path / "t").exists()
    assert "NEUTTS_TELEMETRY" not in capsys.readouterr().err  # no notice when nothing reports


def test_start(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(_telemetry, "_reporter", None)
    monkeypatch.setattr(_telemetry, "_url_override", None)
    monkeypatch.setattr(_telemetry, "folder", lambda: tmp_path / "t")
    monkeypatch.setattr(_telemetry._Reporter, "run", lambda self: None)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    lib = FakeLib()
    assert _telemetry.start(lib) and _telemetry.start(lib)
    assert lib.caller_sends == 1  # the Apple layer stays off: this module sends
    assert _telemetry._reporter.url == "http://127.0.0.1:9/report"
    assert capsys.readouterr().err.count("NEUTTS_TELEMETRY=0") == 1  # the notice, once
    monkeypatch.setattr(_telemetry, "_reporter", None)
    assert _telemetry.start(lib)
    assert "NEUTTS_TELEMETRY" not in capsys.readouterr().err  # once per user, not per process


def test_a_forked_child_drops_its_parents_counts(monkeypatch, tmp_path):
    monkeypatch.setattr(_telemetry, "_url_override", None)
    monkeypatch.setattr(_telemetry, "folder", lambda: tmp_path / "t")
    monkeypatch.setattr(_telemetry._Reporter, "run", lambda self: None)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    lib = FakeLib()
    parent = _telemetry._Reporter(lib, "http://x", tmp_path / "t")
    parent.pid = -1  # as a child sees its parent's reporter
    monkeypatch.setattr(_telemetry, "_reporter", parent)
    lib.reports.append(report(synth_oneshot=7))
    assert _telemetry.start(lib)
    assert lib.reports == [] and _telemetry._reporter is not parent
    parent.at_exit()  # the parent's exit handler, inherited: does nothing in the child
    assert not (tmp_path / "t" / day()).exists()


def real_library():
    try:
        return _runtime.load()[0]
    except ImportError as e:
        pytest.skip(str(e))


@pytest.mark.parametrize("variable, value, enabled", [
    (None, None, 1), ("NEUTTS_TELEMETRY", "0", 0), ("NEUTTS_TELEMETRY", "off", 0), ("DO_NOT_TRACK", "1", 0),
    ("CI", "true", 0), ("GITHUB_ACTIONS", "true", 0),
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
    one opened with telemetry=True is counted at the build's field level, kept as Python's and sent once the day is
    over; the Apple layer stays off."""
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
    monkeypatch.setattr(_telemetry._Reporter, "run", lambda self: None)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    _telemetry._take(lib)  # what other tests counted before
    fields = lib.neutts_telemetry_fields()

    if not lib.neutts_options_default().telemetry:
        plain = NeuTTSMini(MODEL, neural_engine="off", seed=0)
        plain.infer("Not counted.", speaker="amelia")
        assert _telemetry._reporter is None and _telemetry._take(lib) is None
        assert "NEUTTS_TELEMETRY" not in capsys.readouterr().err
        assert not (tmp_path / "t").exists()

    tts = NeuTTSMini(MODEL, neural_engine="off", seed=0, telemetry=True)
    tts.infer("Hello there.", speaker="amelia")
    assert capsys.readouterr().err.count("NEUTTS_TELEMETRY=0") == 1  # the notice, as reporting starts
    reporter = _telemetry._reporter
    reporter.keep()
    (name,) = files(tmp_path / "t", day())
    kept = json.loads((tmp_path / "t" / day() / name).read_text())
    assert kept["app_id"] == "python" and kept["wrapper"] == "python"
    assert kept["model_opens"] == 1 and kept["synth_oneshot"] == 1
    assert ("languages" in kept) == (fields >= 2) and ("app_version" in kept) == (fields >= 3)
    assert ("voices" in kept) == (fields >= 3) and ("os_version" in kept) == (fields >= 3)
    if fields >= 2:
        assert kept["languages"] == {"en": 1}
    if fields >= 3:
        assert kept["voices"] == {"stock:amelia": 1}
    assert "Hello" not in json.dumps(kept) and MODEL not in json.dumps(kept)

    off = NeuTTSMini(MODEL, neural_engine="off", seed=0, telemetry=False)
    off.infer("Not counted.", speaker="amelia")
    reporter.keep()
    assert len(files(tmp_path / "t", day())) == 1  # nothing counted for the model opened with telemetry=False

    (tmp_path / "t" / day()).rename(tmp_path / "t" / day(1))  # as if the day were over
    reporter.flush(send=True)
    assert len(server.posts) == 1 and server.posts[0]["synth_oneshot"] == 1
    if sys.platform == "darwin":
        apple_after = {d for d in os.listdir(caches) if os.path.isdir(os.path.join(caches, d, "neutts-telemetry"))}
        assert apple_after == apple_before  # the Apple layer didn't start
