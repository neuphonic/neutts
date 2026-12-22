# On-device TTS benchmark, version 2

A fixed benchmark of on-device text to speech on real phones: NeuTTS Mini 1 against Phonon and Kokoro, in one app,
so all three run on the same phone. It builds NeuTTS from this repository and the other two from
their makers' own releases or source, at pinned versions, so anyone can check the numbers on their own phone.

| Engine | Model | Runtime |
| --- | --- | --- |
| NeuTTS Mini 1 | backbone + decoder, Q8_0, voice `amelia` | this repository's C library (`neutts.h`), as `runtime/scripts/build_android.sh` and `build_apple.sh` build it; on iPhone with its Core ML models |
| Phonon 0.9.0 (Gradium) | 40M multilingual, Q8, its default voice | their C API. iPhone: their PhononCore release, with the model exported by their own tool. Android: built from their source, because their release has no Android CPU library |
| Kokoro-82M v1.0 | fp32, voice `af_heart` | sherpa-onnx 2.0.3 (ONNX Runtime, CPU). Kokoro's authors publish no native runtime; this is the established one |

**Version 2 is fixed**: the sentences, voice, models, the other engines' versions, the settings, the order and the
rules. Changing any of them makes version 3, and two versions never share a table. Only NeuTTS changes between runs:
each package's `MANIFEST.txt` names the commit it was built from. Every input is pinned by SHA-256 in
`inputs.sha256`, and `build.sh` refuses any other file.

## What is measured

Text: five English sentences without numbers (`sentences.txt`). A case is a fresh process: load, one warm-up pass, then
three timed passes, back to back, then 10 s of rest. `cases.py` lists the cases and their order. Each engine is timed
through its public API, text in and audio out, its own text processing included.

| Number | Meaning |
| --- | --- |
| first speech heard (`first_speech_ms`) | from the request until a listener hears speech, in an app that plays every sample from the first chunk on. **The headline** |
| first speech ready (`speech_ready_ms`) | from the request until the chunk holding the first speech arrives: the best an app could do by skipping leading silence |
| first audio (`ttfa_ms`) | from the request to the first chunk, silence or not: what is often called TTFA |
| leading silence (`lead_ms`) | the quiet before speech in the audio |
| longest wait in playback (`stall_ms`) | how long that app's playback, once started, has to wait for late chunks: the worst sentence. 0 is gapless |
| real-time factor (`rtf`) | synthesis time / audio length, over all timed passes |
| peak memory (`peak_mb`) | Android: peak resident set. iPhone: peak physical footprint, which leaves out memory-mapped files. Don't compare the two platforms |
| CPU cores busy (`cpu_per_wall`) | CPU time / wall time |
| text processing (`text_ms`) | NeuTTS only: its text normaliser's time for a sentence, already inside the times above; measured on its own after them (`neutts_normalise`, median of 20) |

Speech starts at the first 5 ms window within 30 dB of the clip's own speech level (the 95th percentile of its windows)
where three of four windows in a row are. The rule, and both first-speech numbers, are one file used for every engine:
[`first_speech.h`](first_speech.h). It has no dependencies, so anyone can check it on their own audio.

Why two first-speech numbers: an engine that opens with silence looks fast on first audio. "Heard" charges it for the
silence; "ready" is its fairest reading, for an app that cuts the silence off. Quote both, or say which.

Threads: on Android every engine runs at 1, 2 and 4 threads, NeuTTS and Phonon at their defaults too. On iPhone NeuTTS
runs with and without the Neural Engine, at 1 thread and at its default (one per performance core: two on an iPhone);
Kokoro at 1, 2 and 4. Phonon's iPhone SDK has no thread setting, so its rows say how many cores it kept busy.

## Limits, to state with the numbers

- Kokoro does not stream: it hands over a sentence, or the part up to a comma, when it is finished, so its first audio
  comes late. Compare its first audio with the other two only as not streaming against streaming.
- Kokoro runs in fp32, its only pinned model, while NeuTTS runs Q8_0 and Phonon on Android its Q8 model: state fp32
  with any Kokoro speed or memory number.
- "Heard" assumes an app that starts playing at once. Where an engine then has to wait (longest wait in playback), a
  real app would hold back its start, so that engine's "heard" is optimistic.
- English only: Kokoro's English needs only its word list here (plus one word, `lexicon-extra.txt`).
- Engines are compared on the same phone, NeuTTS and Phonon alternating; Kokoro runs last, on the
  warmest phone. A phone on a desk or in a device cloud is plugged in and has no case: not quite a phone in a hand.
- Speed and memory only. Quality (word errors, voice likeness, listening) is measured separately.

## Running it

You need a Mac with Xcode (for the iPhone, and for the builds in step 2), python3, and for Android the Android SDK with
the NDK 29.0.14206865 (`ANDROID_HOME`, `ANDROID_NDK`). From the repository's root:

```sh
git submodule update --init runtime/third_party/ggml
hf auth login                                  # or HF_TOKEN; see 1.
runtime/bench/device/fetch.sh                  # 2. the inputs, into build/device-bench/inputs (about 1.4 GB)
runtime/bench/device/build.sh android          # 3. the Android app and its test
runtime/bench/device/run-android.sh results/   # 4. on the phone on the cable (10 to 30 minutes)
DEVELOPMENT_TEAM=<your team id> runtime/bench/device/build.sh ios
runtime/bench/device/run-ios.sh results/       #    on the iPhone on the cable (5 to 15 minutes)
```

1. A Hugging Face account that has accepted the terms of
   [gradium/phonon-40m-multilingual](https://huggingface.co/gradium/phonon-40m-multilingual) (CC BY-NC 4.0) and of
   [neuphonic/neutts-mini-1](https://huggingface.co/neuphonic/neutts-mini-1), on their pages.
2. `fetch.sh` downloads every input from where its makers publish it and builds the three that nobody publishes a build
   of (below), with rustup and cmake. `fetch.sh --download` and `fetch.sh --build` do one half each. Run it again after
   a failure: it keeps what is already right.
3. `build.sh` builds NeuTTS from this checkout, then the app, with every engine's models inside.
4. The phone: unlocked and without a PIN (Android), cool, charging or above 50%, Low Power Mode off, nothing else
   running, and left alone until the end. Each run adds the phone to `results/`: `report.md` compares every phone in
   the folder (Android: at 1, 2 and 4 threads, at each maker's recommended setting, and each engine at its best; iPhone: at 1 thread,
   as shipped, CPU only at 1 and at 2 threads, and each at its best), `phones.csv`
   has a line per phone and setting, `phones/<phone>/results.jsonl` every row, with each sentence's first chunks.
   `--case LABEL` runs one case.

On a device cloud: `pkg/android/TTSBench.apk` with `TTSBench-test.apk` (an instrumentation test,
`androidx.test.runner.AndroidJUnitRunner`), or `pkg/ios/TTSBench.ipa` with `TTSBenchUITests.ipa` (XCUITest), and one
test per case. `collect.py` rebuilds `results.jsonl` from whichever logs the cloud returns.

The app carries Phonon's model, which is licensed for non-commercial use only: measure with it, don't distribute it.

## The inputs: what version 2 is

| Input | Version | From |
| --- | --- | --- |
| NeuTTS Mini 1 | the two Q8_0 GGUFs and their Core ML models | Hugging Face `neuphonic/neutts-mini-1`, revision `eeded02` |
| Voice `amelia` | | this repository: `neutts/voices/amelia.mtv`, its transcript in `voices.json` (the same file was called `en_1` until 18 Dec 2026) |
| Phonon | **0.9.0**, iPhone | `PhononCore.xcframework.zip` of the github.com/gradium-ai/xn-ptts release v0.9.0 (SHA-256 as in its `SHA256SUMS`) |
| Phonon | **0.9.0**, Android | built from tag v0.9.0 (`cdb528c`) as their `android/build.sh` builds it: Rust 1.100.1, cargo-ndk 4.1.2, NDK 29.0.14206865, API 26, `+dotprod,+fp16` |
| Phonon 40M multilingual | Hugging Face revision `6cd789ef` | `gradium/phonon-40m-multilingual` (gated, CC BY-NC 4.0). Android: its `model.q8.gguf`; iPhone: exported for Core ML by v0.9.0's own `export_coreml` |
| Kokoro-82M | v1.0, fp32 | `kokoro-multi-lang-v1_0.tar.bz2`, sherpa-onnx's `tts-models` release (Apache 2.0) |
| sherpa-onnx | 2.0.3 (`38016c6`), ONNX Runtime 1.28.2 | Android: its release; iPhone: built from source on ONNX Runtime's static iPhone build |
| nlohmann/json | 3.12.0 | its release's `json.hpp` (the Android benchmark program's JSON) |
| Sentences | | `sentences.txt`, here |

Three of these are built by `fetch.sh` from their pinned source, because nobody publishes a build of them: Phonon's
Android library, Phonon's model exported for Core ML, and sherpa-onnx for iPhone. The builds map their folders to fixed
names and zero archive dates, so they don't depend on where they run: two builds in different folders came out byte for
byte the same, and are pinned like any download. The Core ML export is the exception in part: each export writes the
time and new random ids into its description files, and the same model description bytes in a different order. Its
weights, tokenizer and voice are pinned by their bytes; those five files by a form without the time, the ids and the
order (`pins.py`).

Phonon's Android library is checked as it is built: stripped, with dotprod code, aligned for 16 KB pages (the flags of
their own `android/build.sh`), and holding no path of the machine that built it.

## Files

| File | What |
| --- | --- |
| `fetch.sh`, `inputs.sha256`, `pins.py` | the inputs, their pins, and the check |
| `build.sh`, `android/build.sh` | the packages |
| `cases.py`, `sentences.txt`, `lexicon-extra.txt` | the cases |
| `android/ttsbench.cpp`, `ios/TTSBench/main.mm` | the benchmark programs: every engine's case, timed the same way |
| `android/TTSBench/`, `ios/TTSBenchUITests/` | the runners: one process per case |
| `first_speech.h` | the first-speech rule |
| `run-android.sh`, `run-ios.sh`, `collect.py`, `report.py` | running it, and the report |
