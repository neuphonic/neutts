import io
import json
import struct
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import soundfile as sf

from examples.web_ui import script
from examples.web_ui.server import Server, Studio
from neutts.neutts_mini import Word


class FakeTTS:
    """Speaks a tone of 0.3 s for each word, and reads "$5" as two words as the model does."""

    sample_rate = 24_000

    def __init__(self):
        self.added = {}

    def warmup(self):
        pass

    def close(self):
        pass

    def add_voice(self, name, audio, transcript, language=None, save_as=None):
        self.added[name] = transcript
        if save_as is not None:
            save_as.write_bytes(b"voice")

    def remove_voice(self, name):
        del self.added[name]

    def infer_stream_with_words(self, text, speaker=None, language=None):
        if "boom" in text:
            raise ValueError("the text is too long")
        at = 0.0
        for word in text.replace("$5", "five dollars").split():
            t = np.arange(7200) / 24_000
            tone = 0.4 * np.sin(2 * np.pi * (140 + 15 * len(word)) * t) * np.hanning(7200)
            yield tone.astype(np.float32), [Word(word.strip(".,!?"), at, at + 0.3)]
            at += 0.3


def pieces(text, language="en"):
    return [text[p.start : p.end] for p in script.split(text, language)]


def test_split_at_sentences_and_lines():
    text = "Dr. Rao paid $3.50. Was it  right?\n\nYes!  \n A title\n..."
    assert pieces(text) == ["Dr. Rao paid $3.50.", "Was it  right?", "Yes!", "A title"]
    assert [p.new_paragraph for p in script.split(text, "en")] == [False, False, True, True]
    assert pieces("一つ目です。二つ目です！", "ja") == ["一つ目です。", "二つ目です！"]
    assert pieces(" \n ... ") == []


@pytest.mark.parametrize("text", ["word " * 200, "one two, " * 100, "x" * 900])
def test_split_keeps_long_sentences_under_the_limit(text):
    parts = pieces(text)
    assert all(len(p) <= script.MAX_CHARS for p in parts)
    assert "".join("".join(parts).split()) == "".join(text.split())


def test_match_finds_numbers_and_repeats():
    text = "It costs $5 on the well-known day, the 3 May."
    matcher = script.Matcher(text, script.Piece(0, len(text), False), "en")
    spoken = "it costs five dollars on the well known day the third of may".split()
    found = [text[slice(*matcher.find(w))] for w in spoken]
    assert found == "It costs $5 $5 on the well known day, the 3 3 May.".split()


MARKDOWN = """\ufeff---
title: Hidden
---
# The *quiet* room #

This line is **wrapped**
over two, with [a link](https://x.example/a_b) and `snake_case_1`.
![chart](c.png)

> Quoted &amp; kept[^1]

- [x] first __item__
  goes on
2. second \\*star\\*

```python
print("never read")
```
| City | Price |
|------|------:|
| Rath | $5 |

---
<!-- a note --><b>Bold</b> 2 * 3 * 4, file_name_here <https://x.example>
[ref]: https://x.example
[^1]: A footnote
"""


def test_markdown_becomes_words():
    assert script.from_markdown(MARKDOWN).split("\n\n") == [
        "The quiet room",
        "This line is wrapped over two, with a link and snake_case_1.",
        "Quoted & kept",
        "first item goes on",
        "second *star*",
        "City, Price",
        "Rath, $5",
        "Bold 2 * 3 * 4, file_name_here",
    ]


def test_import(server):
    def text(name, text):
        return json.loads(ask(server, "import", {"name": name, "text": text}))["text"]

    assert text("A.MD", "# Hi") == "Hi"
    assert text("a.txt", "# Hi") == "# Hi"
    with pytest.raises(urllib.error.HTTPError):
        ask(server, "import", {"name": "a.md", "text": "```\ncode\n```"})


def test_captions():
    text = "It costs $5 today. Next line"
    words = [
        {"start": 0, "end": 0.3, "from": 0, "to": 2},
        {"start": 0.3, "end": 0.6, "from": 3, "to": 8},
        {"start": 0.6, "end": 1.2, "from": 9, "to": 11},
        {"start": 1.2, "end": 1.5, "from": 12, "to": 18},
        {"start": 61.7, "end": 62, "from": 19, "to": 23},
    ]
    assert script.srt(text, words) == (
        "1\n00:00:00,000 --> 00:00:01,500\nIt costs $5 today.\n\n"
        "2\n00:01:01,700 --> 00:01:02,000\nNext\n"
    )


@pytest.fixture
def studio(tmp_path):
    models = tmp_path / "models"
    studio = Studio(models, tmp_path / "data", open_model=lambda _: FakeTTS())
    for name in studio.files():
        (models / name).write_bytes(b"model")
    studio.start()
    assert studio.stage == "ready", studio.message
    return studio


@pytest.fixture
def server(studio):
    server = Server(studio)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def ask(server, name, body=None, **headers):
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.server_port}/api/{name}",
        data=None if body is None else json.dumps(body).encode(),
        headers={"X-Key": server.key, **headers},
    )
    return urllib.request.urlopen(request, timeout=10).read()


def frames(data):
    while data:
        kind, size = struct.unpack("<BI", data[:5])
        yield kind, data[5 : 5 + size]
        data = data[5 + size :]


def speak(server, text, **options):
    body = {"text": text, "speaker": "amelia", "language": "en", "pause": 0.5, **options}
    audio, events = 0, []
    for kind, payload in frames(ask(server, "speak", body)):
        if kind == 0:
            audio += len(payload) // 2
        else:
            events.append(json.loads(payload))
    return audio, events


def test_speak_streams_and_saves(server, studio):
    audio, events = speak(server, "It costs $5. Fine.")
    assert audio == 24_000 * (4 * 0.3 + 0.5 + 0.3)
    words = [w for e in events if e["kind"] == "words" for w in e["value"]]
    assert words[-1]["start"] == pytest.approx(1.7)
    take = events[-1]["value"]["take"]
    assert [t["id"] for t in json.loads(ask(server, "takes"))] == [take["id"]]
    samples, rate = sf.read(io.BytesIO(ask(server, "audio", {"id": take["id"]})))
    assert (len(samples), rate) == (audio, 24_000)
    ask(server, "delete", {"id": take["id"]})
    assert not list(studio.takes_dir.iterdir())


def test_speak_reports_an_error_in_the_stream(server):
    _, events = speak(server, "Fine. boom")
    assert events[-1] == {"kind": "error", "value": "the text is too long"}


def test_only_the_window_gets_an_answer(server):
    for headers in ({"X-Key": "wrong"}, {"Host": "evil.example"}):
        with pytest.raises(urllib.error.HTTPError) as error:
            ask(server, "state", **headers)
        assert error.value.code == 403
    for path in ("../server.py", "%2e%2e/server.py", "fonts"):
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/{path}")
        assert error.value.code == 404


def test_recordings_outside_the_folder_are_refused(server, tmp_path):
    (tmp_path / "secret.json").write_text("{}")
    with pytest.raises(urllib.error.HTTPError) as error:
        ask(server, "take", {"id": "../../secret"})
    assert error.value.code == 400


def test_cloned_voices_come_back(studio, tmp_path):
    wav = io.BytesIO()
    sf.write(wav, np.zeros(48_000), 24_000, format="WAV")
    made = studio.clone("My: voice/1", "Hello there", "en", wav.getvalue())
    again = Studio(studio.models, studio.data, open_model=lambda _: FakeTTS())
    again.start()
    assert again.cloned[made["id"]]["name"] == "My: voice/1"
    again.forget(made["id"])
    assert not list(studio.voices_dir.iterdir())


def test_without_the_model_it_asks_for_it(tmp_path):
    studio = Studio(tmp_path / "models", tmp_path / "data")
    studio.start()
    assert studio.stage == "setup"
