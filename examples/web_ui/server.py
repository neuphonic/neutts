"""The web UI's server: Python's own http.server on this computer only, and NeuTTS Mini 1."""

import base64
import contextlib
import io
import json
import os
import re
import secrets
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import warnings
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

from . import script

STATIC = Path(__file__).resolve().parent / "static"
REPO = "neuphonic/neutts-mini-1"
PAGES = {
    "terms": f"https://huggingface.co/{REPO}",
    "tokens": "https://huggingface.co/settings/tokens/new?tokenType=read",
}
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".woff2": "font/woff2",
    ".svg": "image/svg+xml",
}
MAX_BODY = 40 * 2**20
CLOSED_AFTER = 10  # seconds without a window before the server stops
AUDIO, EVENT = 0, 1  # kinds of frame in the answer to /api/speak


class Studio:
    """The model, the cloned voices and the recordings."""

    def __init__(self, models: Path, data: Path, open_model=None):
        self.models, self.data = models, data
        self.voices_dir, self.takes_dir = data / "voices", data / "recordings"
        for folder in (models, self.voices_dir, self.takes_dir):
            folder.mkdir(parents=True, exist_ok=True)
        self._open_model = open_model or _open_model
        self._setup_lock = threading.Lock()
        self.tts = None
        self.stage, self.message, self.progress = "loading", "", 0.0
        self.cloned = {}

    # The model

    def files(self, japanese=False):
        from neutts import NeuTTSMini

        names = [NeuTTSMini.BACKBONE_FILE, NeuTTSMini.DECODER_FILE, NeuTTSMini.ENCODER_FILE]
        return names + (["japanese/sys.dic"] if japanese else [])

    def has(self, *names):
        return all((self.models / name).is_file() for name in names)

    def start(self):
        if self.has(*self.files()[:2]):
            self._load()
        else:
            self.stage = "setup"

    def _load(self):
        self.stage = "loading"
        try:
            self.tts = self._open_model(self.models)
            for path in sorted(self.voices_dir.glob("*.json")):
                self._add_saved(path)
            self.tts.warmup()
        except Exception as error:
            self.stage, self.message = "failed", str(error)
            return
        self.stage = "ready"

    def set_up(self, token, japanese):
        if not self._setup_lock.acquire(blocking=False):
            return
        self.stage, self.message, self.progress = "downloading", "", 0.0
        threading.Thread(target=self._download, args=(token, japanese), daemon=True).start()

    def _download(self, token, japanese):
        try:
            from huggingface_hub import HfApi, hf_hub_download
            from neutts._hub import pinned

            revision = pinned(REPO)
            info = HfApi().model_info(REPO, revision=revision, files_metadata=True, token=token)
            sizes = {f.rfilename: f.size or 0 for f in info.siblings}
            names = self.files()
            if japanese:
                names += [name for name in sizes if name.startswith("japanese/")]
            total, done = sum(sizes.get(name, 0) for name in names) or 1, threading.Event()
            watch = threading.Thread(target=self._watch, args=(names, total, done), daemon=True)
            watch.start()
            try:
                for name in names:
                    if not self.has(name):
                        hf_hub_download(
                            REPO, name, revision=revision, token=token, local_dir=self.models
                        )
            finally:
                done.set()
                watch.join()
        except Exception as error:
            self.stage, self.message = "setup", _explain(error)
            return
        finally:
            self._setup_lock.release()
        shutil.rmtree(self.models / ".cache", ignore_errors=True)
        if self.tts is None:
            self._load()
        else:
            self.stage = "ready"

    def _watch(self, names, total, done):
        while not done.wait(0.3):
            size = 0
            files = [self.models / name for name in names]
            files += (self.models / ".cache").rglob("*.incomplete")
            for path in files:
                with contextlib.suppress(OSError):
                    size += path.stat().st_size
            self.progress = min(size / total, 0.99)

    def state(self):
        from neutts.neutts_mini import _VOICES

        voices = [
            {"id": name, "name": name.capitalize(), "language": voice["language"]}
            for name, voice in _VOICES.items()
        ]
        mine = [
            {"id": key, "name": v["name"], "language": v["language"], "mine": True}
            for key, v in self.cloned.items()
        ]
        return {
            "stage": self.stage,
            "message": self.message,
            "progress": self.progress,
            "voices": mine + voices,
            "japanese": self.has("japanese/sys.dic"),
            "cloning": self.has(self.files()[2]),
        }

    # Speech

    def speak(self, text, speaker, language, pause, keep):
        """Yields ("audio", int16 samples) and ("words" or "done", details), as they are made."""
        rate = self.tts.sample_rate
        audio, words, made = [], [], 0
        for i, piece in enumerate(script.split(text, language)):
            if i:
                seconds = pause * (2 if piece.new_paragraph else 1)
                silence = np.zeros(int(rate * seconds), dtype=np.int16)
                audio.append(silence)
                made += len(silence)
                yield "audio", silence
            offset = made / rate
            matcher = script.Matcher(text, piece, language)
            stream = self.tts.infer_stream_with_words(
                text[piece.start : piece.end], speaker=speaker, language=language
            )
            with contextlib.closing(stream):
                for chunk, spoken in stream:
                    if spoken:
                        timed = []
                        for word in spoken:
                            a, b = matcher.find(word.text)
                            start, end = offset + word.start, offset + word.end
                            timed.append({"start": start, "end": end, "from": a, "to": b})
                        words += timed
                        yield "words", timed
                    if len(chunk):
                        samples = (np.clip(chunk, -1, 1) * 32767).astype(np.int16)
                        audio.append(samples)
                        made += len(samples)
                        yield "audio", samples
        take = None
        if keep and made:
            take = self._save(np.concatenate(audio), rate, text, words, speaker, language)
        yield "done", {"take": take}

    # Recordings

    def _save(self, samples, rate, text, words, speaker, language):
        name = self.cloned[speaker]["name"] if speaker in self.cloned else speaker.capitalize()
        stem = f"{time.strftime('%Y-%m-%d %H-%M-%S')} {_file_name(name)}"
        base, n = stem, 2
        while (self.takes_dir / f"{stem}.wav").exists():
            stem, n = f"{base} {n}", n + 1
        sf.write(self.takes_dir / f"{stem}.wav", samples, rate, subtype="PCM_16")
        take = {
            "text": text,
            "voice": name,
            "language": language,
            "seconds": len(samples) / rate,
            "words": words,
        }
        _write_json(self.takes_dir / f"{stem}.json", take)
        return {"id": stem, **{k: take[k] for k in ("text", "voice", "seconds")}}

    def takes(self):
        takes = []
        for path in sorted(self.takes_dir.glob("*.json"), reverse=True)[:100]:
            with contextlib.suppress(OSError, ValueError, KeyError):
                take = json.loads(path.read_text(encoding="utf-8"))
                if path.with_suffix(".wav").is_file():
                    brief = {k: take[k] for k in ("text", "voice", "seconds")}
                    takes.append({"id": path.stem, **brief})
        return takes

    def take(self, take_id):
        """The path of a recording's details, for an id that takes() listed."""
        path = next((p for p in self.takes_dir.glob("*.json") if p.stem == take_id), None)
        if path is None:
            raise FileNotFoundError("That recording isn't in the folder any more")
        return path

    def captions(self, take_id):
        path = self.take(take_id)
        take = json.loads(path.read_text(encoding="utf-8"))
        out = path.with_suffix(".srt")
        out.write_text(script.srt(take["text"], take["words"]), encoding="utf-8")
        return out

    def delete_take(self, take_id):
        path = self.take(take_id)
        for suffix in (".wav", ".srt", ".json"):
            path.with_suffix(suffix).unlink(missing_ok=True)

    # Cloned voices

    def _add_saved(self, path):
        try:
            voice = json.loads(path.read_text(encoding="utf-8"))
            key = f"mine:{path.stem}"
            self.tts.add_voice(
                key, path.with_suffix(".mtv"), voice["transcript"], language=voice["language"]
            )
            self.cloned[key] = voice
        except Exception as error:  # one broken voice file must not stop the others
            print(f"Skipped the voice {path.name}: {error}")

    def clone(self, name, transcript, language, wav):
        name = " ".join(name.split())
        if not name:
            raise ValueError("Give the voice a name")
        if not transcript.strip():
            raise ValueError("Write the words that are said in the recording")
        samples, rate = sf.read(io.BytesIO(wav), dtype="float32", always_2d=True)
        stem = base = _file_name(name)
        n = 2
        while (self.voices_dir / f"{stem}.json").exists():
            stem, n = f"{base} {n}", n + 1
        key, file = f"mine:{stem}", self.voices_dir / f"{stem}.mtv"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.tts.add_voice(
                key, (samples, rate), transcript.strip(), language=language, save_as=file
            )
        voice = {"name": name, "transcript": transcript.strip(), "language": language}
        _write_json(file.with_suffix(".json"), voice)
        self.cloned[key] = voice
        advice = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        return {"id": key, "advice": advice}

    def forget(self, key):
        if key not in self.cloned:
            raise ValueError("That voice isn't one you made")
        self.tts.remove_voice(key)
        del self.cloned[key]
        stem = key.removeprefix("mine:")
        for suffix in (".mtv", ".json"):
            (self.voices_dir / f"{stem}{suffix}").unlink(missing_ok=True)


def _open_model(folder):
    from neutts import NeuTTSMini

    return NeuTTSMini(str(folder), neural_engine="off")


def _explain(error):
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status == 401:
        return "Hugging Face doesn't know that token. Check that you copied all of it."
    if status == 403:
        return (
            "This account can't open the model yet. Accept the terms on the model's page with the "
            "same account that made the token, then try again."
        )
    if status is None and type(error).__name__ in ("ConnectError", "ConnectTimeout", "ReadTimeout"):
        return "No answer from Hugging Face. Check the internet connection, then try again."
    return f"The download stopped: {error}"


def _file_name(name):
    name = re.sub(r"[^\w \-]", "", name).strip()[:40]
    return name if name and not re.fullmatch(r"(?i)con|prn|aux|nul|(com|lpt)\d", name) else "voice"


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, studio, port=0):
        super().__init__(("127.0.0.1", port), Handler)
        self.studio = studio
        self.key = secrets.token_urlsafe(18)
        self.windows, self.last_window = 0, None
        self.lock = threading.Lock()

    @property
    def address(self):
        return f"http://127.0.0.1:{self.server_port}/#{self.key}"

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "NeuTTS", ""

    def log_message(self, *_):
        pass

    def do_GET(self):
        self._answer("GET")

    def do_POST(self):
        self._answer("POST")

    def _answer(self, method):
        path = self.path.partition("?")[0]
        # Only this computer's own window: another site that finds the port has a different Host,
        # and doesn't know the key.
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self._send(403, b"", "text/plain")
        if not path.startswith("/api/"):
            return self._static(path)
        if not secrets.compare_digest(self.headers.get("X-Key", ""), self.server.key):
            return self._send(403, b"", "text/plain")
        body = {}
        try:
            if method == "POST":
                length = int(self.headers.get("Content-Length", 0))
                if length > MAX_BODY:
                    self.close_connection = True
                    raise ValueError("That recording is too large")
                body = json.loads(self.rfile.read(length) or b"{}")
            action = getattr(self, f"{method.lower()}_{path[5:]}", None)
            if action is None:
                return self._send(404, b"", "text/plain")
            action(body)
        except ConnectionError:
            self.close_connection = True
        except Exception as error:
            self._json({"error": str(error) or type(error).__name__}, 400)

    def _static(self, path):
        file = (STATIC / (path.lstrip("/") or "index.html")).resolve()
        if not file.is_relative_to(STATIC) or not file.is_file() or file.suffix not in TYPES:
            return self._send(404, b"", "text/plain")
        self._send(200, file.read_bytes(), TYPES[file.suffix])

    def _send(self, status, body, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, status=200):
        self._send(status, json.dumps(value).encode(), "application/json")

    def _open_stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _chunk(self, data):
        self.wfile.write(b"%X\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _frame(self, kind, payload):
        self._chunk(struct.pack("<BI", kind, len(payload)) + payload)

    # What the window can ask for

    def get_state(self, _):
        self._json(self.server.studio.state())

    def get_alive(self, _):
        """Stays open as long as the window does."""
        server = self.server
        with server.lock:
            server.windows += 1
        try:
            self._open_stream()
            while True:
                self._chunk(b".")
                time.sleep(1)
        finally:
            with server.lock:
                server.windows -= 1
                server.last_window = time.monotonic()

    def post_setup(self, body):
        token = str(body.get("token", "")).strip()
        if not token:
            raise ValueError("Paste the token first")
        self.server.studio.set_up(token, bool(body.get("japanese")))
        self._json({})

    def post_speak(self, body):
        studio = self.server.studio
        if studio.stage != "ready":
            raise ValueError("The model isn't ready yet")
        pause = min(max(float(body.get("pause", 0.2)), 0), 3)
        parts = studio.speak(
            body["text"], body["speaker"], body["language"], pause, bool(body.get("keep", True))
        )
        self._open_stream()
        with contextlib.closing(parts):
            try:
                for kind, value in parts:
                    if kind == "audio":
                        self._frame(AUDIO, value.tobytes())
                    else:
                        self._frame(EVENT, json.dumps({"kind": kind, "value": value}).encode())
            except ConnectionError:
                raise
            except Exception as error:
                self._frame(EVENT, json.dumps({"kind": "error", "value": str(error)}).encode())
        self._chunk(b"")

    def post_import(self, body):
        text = body["text"]
        if body["name"].lower().endswith((".md", ".markdown")):
            text = script.from_markdown(text)
        if not text.strip():
            raise ValueError(f"{body['name']} has no text to read aloud")
        self._json({"text": text})

    def get_takes(self, _):
        self._json(self.server.studio.takes())

    def post_take(self, body):
        path = self.server.studio.take(body["id"])
        self._json(json.loads(path.read_text(encoding="utf-8")))

    def post_audio(self, body):
        path = self.server.studio.take(body["id"]).with_suffix(".wav")
        self._send(200, path.read_bytes(), "audio/wav")

    def post_captions(self, body):
        path = self.server.studio.captions(body["id"])
        _show(path)
        self._json({"file": path.name})

    def post_delete(self, body):
        self.server.studio.delete_take(body["id"])
        self._json({})

    def post_show(self, body):
        _show(self.server.studio.take(body["id"]).with_suffix(".wav"))
        self._json({})

    def post_open(self, body):
        webbrowser.open(PAGES[body["page"]])
        self._json({})

    def post_clone(self, body):
        wav = base64.b64decode(body["wav"])
        made = self.server.studio.clone(body["name"], body["transcript"], body["language"], wav)
        self._json(made)

    def post_forget(self, body):
        self.server.studio.forget(body["id"])
        self._json({})


def _show(path):
    """Opens the file's folder with the file selected."""
    if sys.platform == "win32":
        subprocess.Popen(f'explorer /select,"{path}"')
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path.parent)])


def _find_browser():
    """Edge or Chrome, which can show a page as a window of its own."""
    if sys.platform == "win32":
        roots = [os.environ.get(v) for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
        for app in (
            r"Microsoft\Edge\Application\msedge.exe",
            r"Google\Chrome\Application\chrome.exe",
        ):
            for root in filter(None, roots):
                if (path := Path(root) / app).is_file():
                    return str(path)
        return None
    if sys.platform == "darwin":
        for app in ("Google Chrome", "Microsoft Edge"):
            if (path := Path(f"/Applications/{app}.app/Contents/MacOS/{app}")).is_file():
                return str(path)
        return None
    names = ("google-chrome", "chromium", "chromium-browser", "microsoft-edge")
    return next(filter(None, map(shutil.which, names)), None)


def _open_window(address, profile):
    browser = _find_browser()
    if browser is None:
        webbrowser.open(address)
        return
    subprocess.Popen(
        [
            browser,
            f"--app={address}",
            f"--user-data-dir={profile}",
            "--window-size=1240,800",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-sync",
            "--disable-background-mode",
        ]
    )


def _already_running(file):
    """The address of a server that runs on this data folder already."""
    try:
        address = json.loads(file.read_text(encoding="utf-8"))["address"]
        base, _, key = address.partition("#")
        request = urllib.request.Request(f"{base}api/state", headers={"X-Key": key})
        with urllib.request.urlopen(request, timeout=2):
            return address
    except (OSError, ValueError, KeyError):
        return None


def run(models, data, port=0, window=True):
    models, data = models.resolve(), data.resolve()
    data.mkdir(parents=True, exist_ok=True)
    running, profile = data / "running.json", data / "window"
    if window and (address := _already_running(running)):
        _open_window(address, profile)
        return
    if sys.stdout is None or sys.stderr is None:  # started without a console
        sys.stdout = sys.stderr = open(data / "log.txt", "w", encoding="utf-8", buffering=1)
    studio = Studio(models, data)
    server = Server(studio, port)
    _write_json(running, {"address": server.address})
    threading.Thread(target=studio.start, daemon=True).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        if window:
            _open_window(server.address, profile)
            server.last_window = time.monotonic() + 50  # the first window can take a while
            while server.windows or time.monotonic() - server.last_window < CLOSED_AFTER:
                time.sleep(0.5)
        else:
            print(f"Open {server.address}", flush=True)
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        running.unlink(missing_ok=True)
        server.shutdown()
        if studio.tts is not None:
            studio.tts.close()
