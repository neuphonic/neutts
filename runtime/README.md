# NeuTTS

On-device text to speech with streaming and word timings, on [ggml](https://github.com/ggml-org/ggml). Voices are
`.mtv` files.

## Build

Needs CMake 3.20+ and a C++20 compiler: Apple clang, GCC 11+ or clang 16+, or on Windows clang-cl (Visual Studio's C++
Clang tools; add `-T ClangCL` to the first command, and the program is `build\Release\neutts.exe`).

```sh
git submodule update --init         # ggml, in third_party/ggml
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --config Release
```

ggml is a submodule at a pinned commit. Without the submodule, the build downloads the same commit and checks its
hash.

The build also downloads ICU 78.3's sources, for the text front-end, checks them against a pinned hash, and builds them with
only the data the front-end uses: 0.8 MB instead of 33 MB, compiled into the library, so there is no data file to ship.

On Intel and AMD the processor needs AVX2 (Intel from 2013, AMD from 2015). On ARM Linux, add
`-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16` for a processor that has both (a Raspberry Pi 5, AWS Graviton2 and newer):
the engine is much faster with them.

`-DNEUTTS_SHARED=ON` builds libneutts as a shared library that exports only the `neutts_*` API. A system ICU 78
works too: `-DNEUTTS_ICU=OFF` (on macOS, add `-DICU_ROOT=$(brew --prefix icu4c@78)`).
[src/runtime/text/icu/README.md](src/runtime/text/icu/README.md) says what the small ICU keeps.

## Models

The model files are on [Hugging Face](https://huggingface.co/neuphonic/neutts-mini-1), for people who accept the terms on that
page. Do that once, then:

```sh
scripts/get_models.sh models        # --cpu-only leaves out the Neural Engine's models
```

It needs `curl`. It uses your Hugging Face token (`HF_TOKEN`, or the one `hf auth login` saved), or asks for it, and
checks every file.

On Apple chips with the int8 matrix instructions, the first load also writes a copy of the weights arranged for the CPU:
about 50 MB, or about 90 MB on chips with SME. It goes beside the model files, or in the system's caches folder where
theirs is read-only, as inside an app. The library makes it again if it is deleted.

## Phones

Two scripts build what an app takes in, with each target's ICU (built on first use):

```sh
scripts/build_apple.sh              # dist/apple/NeuTTS.xcframework: macOS, iOS, iOS simulator (arm64); Swift: import NeuTTS

export ANDROID_NDK=/path/to/ndk     # r28 or newer
export ANDROID_HOME=/path/to/sdk    # an Android SDK with a platform (platforms/android-*)
scripts/build_android.sh            # dist/android: libs/arm64-v8a/libneutts.so, include/neutts.h, neutts-data/, neutts.aar
```

The Android build also needs a JDK (`javac`), `make`, `curl`, `zip`, `unzip`, `python3`, and GCC or clang for building ICU
for the computer itself (`cc` and `c++`, or what `CC` and `CXX` name).

On phones, ggml's CPU code is in the library three times, once per CPU tier, and the library runs the newest tier the
CPU supports: `baseline` (any arm64 CPU), `a11` (half-precision arithmetic: Apple A11 and later) and `a13` (the int8
dot product too: Apple A13 and later, and most current Android phones). `NEUTTS_CPU_TIER=<tier>` in the environment
forces a tier the CPU supports, for testing.

On Android, the `a13` tier uses Arm's [KleidiAI](https://github.com/ARM-software/kleidiai) kernels, which
`build_android.sh` downloads: its SME kernels where the CPU has SME, and otherwise its i8mm or dot-product ones. On an Arm server CPU with i8mm they cut the time to the first
audio by about a fifth. On phones they take about 47 MB more memory (median), and about 91 MB on phones with SME. The
audio differs a little from the other tiers'. Build with `NEUTTS_KLEIDIAI=OFF` to leave it out.

On iPhones and iPads with iOS 17.4 or later, whose audio decoder runs on the Neural Engine (see "The Neural Engine"
below), a stream's audio is decoded on a thread of its own. A stream that starts while the Neural Engine models still
load has no such thread. The audio is the same. If you set
`neutts_options.n_threads`, the library doesn't add this thread.

The library reads the text front-end's data (word lists and the Chinese pronunciation table) from the folder
`neutts_options.data_dir` names:

- **iOS and macOS:** the folder is inside the framework:
  `Bundle(identifier: "com.neuphonic.NeuTTS")!.path(forResource: "neutts-data", ofType: nil)`.
- **Android:** the AAR puts it in the app's assets, which aren't files: copy `assets/neutts-data` to the app's
  `filesDir` once (`AssetManager`) and pass that path.

In Gradle, the AAR is a [prefab](https://google.github.io/prefab/) package: turn on `buildFeatures { prefab = true }`,
depend on it, and in your `CMakeLists.txt` add `find_package(neutts REQUIRED CONFIG)` and
`target_link_libraries(<your library> neutts::neutts)`. Call the C API from your JNI code.

For iPhone and Mac apps there is a Swift package, which can also download the models in the app:
[swift/README.md](swift/README.md).

### The Neural Engine (iPhones and Macs)

On Apple chips with the int8 matrix instructions (iPhones since 2021, Macs since 2022), the library runs the prompt
and the audio decoder on the Neural Engine when the compiled Core ML models sit beside the model files. This cuts the
time to the first audio by about half or more against the CPU alone.

| File | Beside | Needs |
| --- | --- | --- |
| `neutts-backbone-q8_0.prefill.mlmodelc` (58 MB) | `neutts-backbone-q8_0.gguf` | iOS 18 / macOS 15 |
| `neutts-decoder-q8_0.seanet{1,2,4,8}.mlmodelc`, `.seanetp{1,2,4,8}.mlmodelc` (64 MB) | `neutts-decoder-q8_0.gguf` | iOS 17 / macOS 14 |

Without them, on an older chip or system, or with `neural_engine = NEUTTS_NEURAL_ENGINE_OFF`, the CPU runs everything.
A device compiles the models on their first load, which takes several seconds; later loads take a fraction of a second.
By default (`NEUTTS_NEURAL_ENGINE_BACKGROUND`) they load in the background: the model speaks on the CPU at once, and the
Core ML models go to work together, from the first synthesis that starts after all of them are ready
(`neutts_model_compute` says which is in use). Short voice clips (about 3 s) give the fastest first audio.

After some seconds without a request, the next first audio takes longer. If your app knows that speech is coming, for
example when the user starts to talk to an assistant, call `neutts_model_prepare(model)`: it returns at once, wakes the
Neural Engine and the CPU in the background, and changes no audio. Without the Neural Engine it does nothing.

## Run

```sh
build/neutts --backbone models/neutts-backbone-q8_0.gguf --decoder models/neutts-decoder-q8_0.gguf \
    --voice ../neutts/voices/arthur.mtv --voice-text "People look, but no one ever finds it." \
    --text "It costs \$5 on 3 May." --data build/neutts-data --out hello.wav
```

Languages: English (`en`, or `en-GB` for British readings of numbers, dates and times), French, German, Spanish,
Portuguese, Italian, Korean, Chinese and Japanese. A voice sounds best in the language of its recording: use one in
the language of the text, built-in or cloned. It can speak the others too, but less reliably.

One call speaks at most 30 s: longer text is refused, or the audio stops at the limit (`neutts_audio_cut_short`). Split
long text at sentences or paragraphs, or stream it [sentence by sentence](#use-from-c): the limit is then each sentence's,
and a call takes up to 2,000 characters, or 600 without a space (as in Chinese and Japanese). The audio starts at the
first word.

Japanese (`ja`) needs a dictionary, which turns its writing into sounds: the folder `japanese` (107 MB), which
`scripts/get_models.sh --japanese` puts beside the model files. The library looks for it there, then says so if it is
missing. `-DNEUTTS_JAPANESE=OFF` builds the library without Japanese.

Make a voice from a recording, with the voice encoder (`neutts-voice-encoder-q8_0.gguf`, 50 MB, which nothing else needs;
`scripts/get_models.sh --cloning models` downloads it):

```sh
build/neutts --backbone models/neutts-backbone-q8_0.gguf --decoder models/neutts-decoder-q8_0.gguf \
    --encoder models/neutts-voice-encoder-q8_0.gguf --clone me.wav --voice me.mtv \
    --voice-text "Every word I say in the recording." --data build/neutts-data
```

Then use `me.mtv` as any other voice, with the same text. In code: `neutts_voice_create`, or `neutts_voice_create_ex`,
which also says what may be wrong (too little or too much speech, a noise at an edge, word times that may be off, steady
noise, echo, the sound quality of a phone call, a transcript that doesn't match). NeuTTS trims the recording and evens
out its level. Cut any pause of several seconds first. If the recording could make a better voice, a warning says why.

## Use from C

See [include/neutts.h](include/neutts.h). Text goes in as written; the front-end spells out numbers, dates and
symbols for each language.

A long text starts sooner when it is made sentence by sentence. The pauses between sentences are then often shorter:

```c
neutts_stream_options stream = neutts_stream_options_default();
stream.sentences = 1;
neutts_synthesize_stream_ex(model, voice, text, "en", 0, &stream, on_audio, NULL, NULL, user, NULL);
```

## Telemetry

The Python package and the iPhone, Mac and Android libraries send anonymous usage counts (calls, languages, speed and
errors) to guide development; never text or audio. Each report also has the library version, the platform and the
processor type, and from an app its bundle ID or package name.

Turn it off with `NEUTTS_TELEMETRY=0` or `DO_NOT_TRACK=1` in the environment, set before the first model opens (the
library reads them once), or for one model with `neutts_options.telemetry = 0` (Python:
`NeuTTSMini(..., telemetry=False)`). Build without it with
`NEUTTS_TELEMETRY_DEFAULT=-1`: `-DNEUTTS_TELEMETRY_DEFAULT=-1` for CMake, `-Ccmake.define.NEUTTS_TELEMETRY_DEFAULT=-1`
for a Python wheel, or in the environment of `scripts/build_apple.sh` and `scripts/build_android.sh`.

How Neuphonic handles personal data is set out in its [privacy policy](https://neuphonic.com/legal/privacy-policy).

## Licence

[NeuTTS Open License v1.1](LICENSE). Third-party code: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
