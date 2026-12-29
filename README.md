# NeuTTS

**Text to speech that runs on your own device.** NeuTTS is a family of small speech models from [Neuphonic](https://neuphonic.com), with the code to run them in Python, Swift, Android and C. NeuTTS Mini 1 is the newest: it is made for phones, laptops and servers, speaks nine languages from an 80 MB download and needs no GPU. Speech starts without a round trip to a server, and your text and audio stay on the device. Use it for voice assistants, apps that read aloud and highlight each word, games, toys, and anything private or offline.

**NeuTTS Mini 1:** **[Hear it in your browser](https://huggingface.co/spaces/neuphonic/neutts-mini-1)** · [Model](https://huggingface.co/neuphonic/neutts-mini-1) · [PyPI](https://pypi.org/project/neutts/) · [Website](https://neuphonic.com/models/neutts-mini-1)

https://github.com/user-attachments/assets/4b2a3c81-0ff2-48af-8876-05110f379c64

- **NeuTTS Mini 1 is #1 on the [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard?model=neuphonic/neutts-mini-1) across its nine languages** (23 December 2026), with built-in voices and with voice cloning. It is also the smallest model ranked in all nine.
- **Heard after 47 ms** (median of 43 Android phones), and about 10 times faster than real time.

[Models](#models) · [NeuTTS Mini 1](#neutts-mini-1): [Try it](#try-it), [Features](#features), [Accuracy](#accuracy), [Speed](#speed-on-android-phones), [Choose a runtime](#choose-a-runtime), [Python](#python), [Voices](#voices), [Clone a voice](#clone-a-voice), [Apps, C and the terminal](#apps-c-and-the-terminal) · [NeuTTS-2E](#neutts-2e) · [FAQ](#faq)

## Models

| Model | Choose it for | Languages | Parameters | Licence |
|---|---|---|---|---|
| **NeuTTS Mini 1**<br>[Model](https://huggingface.co/neuphonic/neutts-mini-1) · [Demo](https://huggingface.co/spaces/neuphonic/neutts-mini-1) | Phones, laptops and servers; cloning voices | 9 | 48M: speech model 37M, audio decoder 10.7M | NeuTTS Open License 1.1 |
| **NeuTTS-2E**<br>[Model](https://huggingface.co/neuphonic/neutts-2e) · [Q8](https://huggingface.co/neuphonic/neutts-2e-q8-gguf) and [Q4](https://huggingface.co/neuphonic/neutts-2e-q4-gguf) GGUF · [Demo](https://huggingface.co/spaces/neuphonic/neutts-2e) | Six emotions, four speakers | English | 236M, plus a separate decoder | Apache 2.0 |

The earlier NeuTTS-Air and NeuTTS-Nano still work: code written for 1.4.1 runs unchanged after `pip install "neutts[torch]"`. See the [examples](https://github.com/neuphonic/neutts/blob/main/examples/README.md).

## NeuTTS Mini 1

### Try it

The model downloads from Hugging Face with your own account. Accept the terms on [its page](https://huggingface.co/neuphonic/neutts-mini-1), then:

```sh
pip install neutts
hf auth login      # once, with a token that has read access
```

```python
from neutts import NeuTTSMini
import soundfile as sf

tts = NeuTTSMini()
sf.write("hello.wav", tts.infer("Hello from my own computer."), tts.sample_rate)
```

This needs Python 3.10 or newer. The install takes about 140 MB on Linux, with no PyTorch. On a server, set `HF_TOKEN` in place of `hf auth login`.

### Features

- **Streams.** Playback starts while the rest of the sentence is still being made.
- **Nine languages in one model.** English, French, German, Spanish, Portuguese, Italian, Korean, Chinese and Japanese.
- **Reads text as people write it.** "It costs $5 on 3 May" needs no clean-up: numbers, dates, times and prices are spoken the way each language says them.
- **Times every word.** Get the start and end of each word, for captions and highlighting, in the words you wrote.
- **Has voices ready.** 20 voices, with a female and a male voice in every language.
- **Clones a voice.** A few seconds of audio are enough, and the recording stays on the device.

### Accuracy

Across its nine languages, NeuTTS Mini 1 makes the fewest errors of all the models that the Open TTS Leaderboard ranks in all nine. It has 48 million parameters; the next smallest has 120 million.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/leaderboard-built-in-dark.svg">
  <img alt="Scatter chart of average error over nine languages against model size, with built-in voices. NeuTTS Mini 1 has the lowest error (2.36%) and the fewest parameters of the 12 models; the next is pokka with 2.85%." src="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/leaderboard-built-in-light.svg" width="410">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/leaderboard-cloning-dark.svg">
  <img alt="Scatter chart of average error over nine languages against model size, with voice cloning. NeuTTS Mini 1 has the lowest error (1.94%) and the fewest parameters of the 11 models; the next is OmniVoice with 1.99%." src="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/leaderboard-cloning-light.svg" width="410">
</picture>

<sub>Average error over the nine languages against model size, 23 December 2026: 12 models with built-in voices, 11 with voice cloning. Error is the share of words that a speech recogniser hears wrongly, or of characters in Chinese, Japanese and Korean. In English alone, NeuTTS Mini 1 is first of 57 models with built-in voices (1.07%).</sub>

### Speed on Android phones

Across 43 Android phones, speech is heard after a median of **47 ms** with NeuTTS Mini 1, against 209 ms with Phonon 40M and 2,752 ms with Kokoro-82M. It was heard first on every phone. Even the slowest, a Vivo Y20g, made speech more than twice as fast as real time.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/phone-benchmark-android-dark.svg">
  <img alt="Bar chart, medians over 43 Android phones: time to first speech heard: NeuTTS Mini 1 47 ms, Phonon 40M 209 ms, Kokoro-82M 2,752 ms; real-time factor: NeuTTS Mini 1 0.095, Phonon 40M 0.193, Kokoro-82M 1.081" src="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/phone-benchmark-android-light.svg" width="600">
</picture>

**Time to first speech heard** runs from the request until the listener hears speech, in an app that plays the audio as it arrives. **Real-time factor** is the time taken to make the speech divided by its length: at 0.095, ten seconds of speech take about one second.

<sub>Five short English sentences per phone, December 2026. NeuTTS Mini 1 ran at its default threads, Phonon 40M at two, as in Gradium's Android guide, and Kokoro-82M at two. NeuTTS and Phonon ran as 8-bit models. Kokoro ran in full precision and makes each sentence or clause whole, so its first speech comes when one is finished. NeuTTS Mini 1 was measured with an earlier, larger audio decoder. [How we measure](https://github.com/neuphonic/neutts/blob/main/runtime/bench/device/README.md)</sub>

### Choose a runtime

| You want to… | Use | Works on |
|---|---|---|
| [Add speech to a script or server](#python) | Python, `pip install neutts` | macOS 13+ on Apple silicon, Linux x86-64 and ARM64 (glibc 2.28+), 64-bit Windows |
| [Add speech to an iPhone or Mac app](#apps-c-and-the-terminal) | Swift package | iOS 16+, macOS 13+ on Apple silicon |
| [Add speech to an Android app](#apps-c-and-the-terminal) | Android library (AAR) | Android 7+, 64-bit ARM |
| [Call it from C, C++ or another language](#apps-c-and-the-terminal) | C library | All of the above |
| [Make a speech file from the terminal](#apps-c-and-the-terminal) | `neutts` command | macOS, Linux, Windows |

Python installs ready-built; the others build from source. Intel and AMD processors need AVX2 (Intel from 2013, AMD from 2015). In Python, ARM Linux needs Armv8.2 with dot product and half precision, as in a Raspberry Pi 5 or AWS Graviton2.

### Python

```python
from neutts import NeuTTSMini
import soundfile as sf

tts = NeuTTSMini()    # open it once and keep it

# A whole sentence
wav = tts.infer("It costs $5 on 3 May.")
sf.write("speech.wav", wav, tts.sample_rate)

# Another language, with one of its voices
wav = tts.infer("Costa 5 euro.", language="it", speaker="giulia")

# In pieces, to play while the rest is being made
for chunk in tts.infer_stream("You can hear this before it is finished."):
    ...    # NumPy float32 samples, mono, 24 kHz

# With the time of each word, in seconds
wav, words = tts.infer_with_words("Follow along with me.")
for word in words:
    print(word.text, word.start, word.end)
```

`infer_stream_with_words` streams audio and word times together. Words come back as you wrote them, such as "$5", with their place in your text. Neighbours can come back as one entry, for example a row of numbers such as "1, 2, 3". For the words as the model reads them, add `as_written=False`: numbers written out, Chinese as pinyin, Japanese as kana.

A long text starts sooner with `sentences=True` in `infer_stream` or `infer_stream_with_words`: it is made sentence by sentence, often with shorter pauses between them. On a Mac with an M2 or newer, call `tts.prepare()` when you know that speech is coming: after a quiet spell, it wakes the Neural Engine.

Languages: `en`, `fr`, `de`, `es`, `pt`, `it`, `ko`, `zh`, `ja`.

| Option, as in `NeuTTSMini(seed=0)` | What it does |
|---|---|
| `language="en-GB"` | Reads numbers, dates and times the British way. The accent comes from the voice. A single call can take `language` too. |
| `seed=0` | Gives the same audio for the same text and voice, on a newly opened model and the same computer. Without it, each call prints the random seed it used. |
| `n_threads=4` | Sets the number of threads. By default it picks a good number for the computer. |
| `neural_engine="off"` | On a Mac with an M2 or newer, uses the processor only and skips the Neural Engine's download. |

### Voices

| Language | Voices, default first |
|---|---|
| English | `arthur` (male, British), `nora` (female, American) |
| French | `camille` (female), `louis` (male), `elise` (female) |
| German | `jonas` (male), `lena` (female) |
| Spanish | `javier` (male), `valeria` (female) |
| Portuguese | `rafael` (male), `sofia` (female) |
| Italian | `giulia` (female), `luca` (male) |
| Korean | `minji` (female), `junho` (male) |
| Chinese | `wei` (male), `lin` (female), `jun` (male) |
| Japanese | `haruka` (female), `ren` (male) |

Pair a voice, built-in or cloned, with text in its own language. It can speak the others too, but less reliably. [VOICES.md](https://github.com/neuphonic/neutts/blob/main/neutts/voices/VOICES.md) says where each recording comes from. The other voices of version 2.0 still work in this version, with a warning that names their replacement.

The first Japanese text also downloads a dictionary (107 MB).

### Clone a voice

Record a few seconds of speech (5 to 8 work best), save it as `me.wav`, and write down every word that is said:

```python
from neutts import NeuTTSMini
import soundfile as sf

tts = NeuTTSMini()
tts.add_voice("me", "me.wav", "Every word I say in the recording.", save_as="me.mtv")
sf.write("cloned.wav", tts.infer("This is my own voice.", speaker="me"), tts.sample_rate)
```

The first recording downloads the voice encoder (50 MB). Next time, add the saved voice, which doesn't need it:

```python
tts.add_voice("me", "me.mtv", "Every word I say in the recording.")
```

For a recording in another language, add `language="de"`. The best recordings are clean, close to the microphone and spoken without long pauses, as a mono `.wav` at 16 to 44 kHz. NeuTTS trims the clip, evens out its level, and warns you about noise, echo or a transcript that doesn't match.

Only clone a voice with the speaker's permission.

### Apps, C and the terminal

All of these build from a clone of this repository. Get the code and the model files first:

```sh
git clone --recurse-submodules https://github.com/neuphonic/neutts.git
cd neutts/runtime
scripts/get_models.sh models    # uses your Hugging Face login, or asks for a token
```

Add `--cpu-only` to leave out the Neural Engine's files, `--cloning` for the voice encoder and `--japanese` for the Japanese dictionary. Python can open the same folder: `NeuTTSMini("models")`.

Ship the model files in your app, or host them yourself if the licence lets you. Never put your Hugging Face token in an app.

<details>
<summary><b>iPhone and Mac apps</b></summary>

`scripts/build_apple.sh` builds the library. In Xcode, choose **File > Add Package Dependencies > Add Local** and pick the `runtime` folder. The processor speaks at once while the Neural Engine, on iPhones from 2021 and Macs from 2022 with iOS 17 or macOS 14, gets ready in the background.

The [Swift guide](https://github.com/neuphonic/neutts/blob/main/runtime/swift/README.md) has a complete `Speaker` class, and shows how the app can download the model itself.

</details>

<details>
<summary><b>Android</b></summary>

`scripts/build_android.sh` builds `neutts.aar`. It needs the Android NDK (r28 or newer), an Android SDK, a JDK and a few common tools.

The [Android guide](https://github.com/neuphonic/neutts/blob/main/runtime/README.md#an-android-app) lists them and has the whole project: Gradle, CMake, and the two files that connect the library to Kotlin.

</details>

<details>
<summary><b>C, C++ and other languages</b></summary>

One header, [`neutts.h`](https://github.com/neuphonic/neutts/blob/main/runtime/include/neutts.h), and three calls. Swift and Android use the same ones:

```c
neutts_model_open(backbone, decoder, &options, &model);          // once
neutts_voice_open(model, voice_file, voice_text, "en", &voice);  // once per voice
neutts_synthesize_stream(model, voice, "Hello.", "en", 0, on_audio, user, NULL);
```

`neutts_voice_create` makes a voice from a recording. The [C guide](https://github.com/neuphonic/neutts/blob/main/runtime/README.md#use-from-c) has a complete program.

</details>

<details>
<summary><b>The terminal</b></summary>

You need `curl`, CMake 3.20 or newer and a C++20 compiler. On Windows, add `-T ClangCL` to the first command; the program is then `build\Release\neutts.exe`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8 --config Release
build/neutts --backbone models/neutts-backbone-q8_0.gguf --decoder models/neutts-decoder-q8_0.gguf \
    --voice ../neutts/voices/arthur.mtv --voice-text "People look, but no one ever finds it." \
    --data build/neutts-data --text "Hello from my own computer." --out hello.wav
```

`--voice-text` is what the voice says in its recording; [`voices.json`](https://github.com/neuphonic/neutts/blob/main/neutts/voices/voices.json) has it for each voice. `build/neutts --help` lists the rest, including languages, streaming and cloning.

</details>

## NeuTTS-2E

### Emotions

NeuTTS-2E speaks English as `emily`, `paul`, `sophie` or `steven`, and can sound `angry`, `disgusted`, `fearful`, `happy`, `sad`, `surprised` or `neutral`. Accept the terms of [the model](https://huggingface.co/neuphonic/neutts-2e) and of [NeuCodec](https://huggingface.co/neuphonic/neucodec), its decoder, then:

```sh
pip install "neutts[torch]"
```

```python
from neutts import NeuTTS2E
import soundfile as sf

tts = NeuTTS2E()
wav = tts.infer("I can't believe it's finally here!", speaker="emily", emotion="happy")
sf.write("speech.wav", wav, 24000)
```

To stream it, see the [examples](https://github.com/neuphonic/neutts/blob/main/examples/README.md#emotional-tts-neutts-2e).

## FAQ

**Does it work offline?** Yes. Once its files are on the device, NeuTTS Mini 1 opens them without contacting Hugging Face. For the other models, set `HF_HUB_OFFLINE=1`.

**Does NeuTTS Mini 1 send anything?** Anonymous usage counts can be disabled with `NEUTTS_TELEMETRY=0`, set before the first model opens. See our [privacy policy](https://neuphonic.com/legal/privacy-policy).

**How long can the text be?** In NeuTTS Mini 1, up to 30 seconds of speech a call. Split longer text at sentences or paragraphs, or stream it with `sentences=True`: the limit is then each sentence's, and a call takes up to 2,000 characters, or 600 of Chinese or Japanese without spaces.

**Can I use a model in several processes?** Open it in each one. With `multiprocessing`, use the `spawn` start method, or open the model inside the worker.

**Can I fine-tune a model?** NeuTTS-Air and NeuTTS-Nano, yes: see [TRAINING.md](https://github.com/neuphonic/neutts/blob/main/TRAINING.md).

Something not working? [Open an issue](https://github.com/neuphonic/neutts/issues) with your version, device and a short example.

<details>
<summary><b>Build the Python package from source, or contribute</b></summary>

`pip install .` in a clone builds the engine. It needs git, an internet connection and a compiler:

| System | Install first |
|---|---|
| macOS | `xcode-select --install` |
| Linux | GCC 11 or newer, or clang 16 or newer: `sudo apt install build-essential git` on Ubuntu or Debian |
| Windows | [Git](https://git-scm.com/downloads/win), and Visual Studio 2022 with **Desktop development with C++** and **C++ Clang tools for Windows**. Visual Studio 2026 does not work yet. |

To work on NeuTTS, install PortAudio (macOS: `brew install portaudio`; Debian or Ubuntu: `sudo apt install g++ python3-dev portaudio19-dev`), then:

```sh
pip install -r requirements-dev.txt
pip install -e ".[all]"
pre-commit install
pytest tests/    # RUN_SLOW=true also loads every official model
```

</details>

> [!CAUTION]
> Our only website is [neuphonic.com](https://neuphonic.com). Sites such as neutts.com are not ours.

## Licence

The code, NeuTTS Mini 1 and NeuTTS-Nano are free for research and non-commercial use, and for commercial use if you or your organisation has annual revenue under $1 million, under the [NeuTTS Open License 1.1](https://github.com/neuphonic/neutts/blob/main/LICENSE). NeuTTS-Air and NeuTTS-2E are under Apache 2.0. For anything else, [contact us](https://neuphonic.com/contact-us).

NeuTTS builds on the work of others, including [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) and openly licensed speech recordings: see the notices for the [package](https://github.com/neuphonic/neutts/blob/main/THIRD_PARTY_NOTICES.md) and the [runtime](https://github.com/neuphonic/neutts/blob/main/runtime/THIRD_PARTY_NOTICES.md), and [VOICES.md](https://github.com/neuphonic/neutts/blob/main/neutts/voices/VOICES.md) for each voice.

Please don't use these models to deceive or harm people.

Copyright 2025-2026 Neuphonic Limited.
