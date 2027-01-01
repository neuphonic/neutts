# NeuTTS

**Text to speech that runs on your own device.** NeuTTS is a family of small speech models from [Neuphonic](https://neuphonic.com), with the code to run them in Python, Swift, Android and C.

**Introducing NeuTTS Mini 1**, our newest model: fast, multilingual speech that runs on your device. It speaks nine languages from an 80 MB download, needs no GPU, and runs on phones, laptops and servers. It supports streaming, clones a voice from a few seconds of audio, and timestamps every word.

**NeuTTS Mini 1:** **[Hear it in your browser](https://huggingface.co/spaces/neuphonic/neutts-mini-1)** · [Model](https://huggingface.co/neuphonic/neutts-mini-1) · [PyPI](https://pypi.org/project/neutts/) · [Website](https://neuphonic.com/models/neutts-mini-1)

https://github.com/user-attachments/assets/4b2a3c81-0ff2-48af-8876-05110f379c64

**#1 on the [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard?model=neuphonic/neutts-mini-1)** (23 December 2026) across its nine languages, with built-in voices (2.36% average error rate) and with voice cloning (1.94%), and #1 in English with built-in voices (1.07%).

[Try it](#try-it) · [What you get](#what-you-get) · [Performance](#performance) · [Choose a runtime](#choose-a-runtime) · [Models](#models) · [Voices](#voices) · [Quick start](#quick-start) · [FAQ](#faq) · [Guides](#guides)

## Try it

```sh
pip install neutts
```

```python
from neutts import NeuTTSMini
import soundfile as sf

tts = NeuTTSMini()
sf.write("hello.wav", tts.infer("Hello from my own computer."), tts.sample_rate)
```

This is the small install, for Python 3.10 or newer. It needs three libraries (`numpy`, `soundfile` and `huggingface_hub`), about 130 MB on Linux, and runs NeuTTS Mini 1 without PyTorch or a GPU.

The first run asks for your Hugging Face token and downloads the model: see [Get the model](#get-the-model).

## What you get

- **Small:** NeuTTS Mini 1 is an 80 MB download.
- **Quick to start speaking:** audio streams out while the rest of the sentence is still being made.
- **Nine languages:** NeuTTS Mini 1 speaks English, French, German, Spanish, Portuguese, Italian, Korean, Chinese and Japanese.
- **Plain text in:** numbers, dates, times and prices are read out in full, the way each language says them, in all nine languages.
- **Word timings:** know when each word is spoken, in the words you wrote, for captions or highlighting.
- **Voice cloning:** NeuTTS Mini 1 copies a voice from a few seconds of audio, on the device.

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/leaderboard-built-in-dark.svg">
  <img alt="Scatter chart of average error over nine languages against model size, with built-in voices. NeuTTS Mini 1 has the lowest error (2.36%) and the fewest parameters of the 12 models; the next is pokka with 2.85%." src="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/leaderboard-built-in-light.svg" width="410">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/leaderboard-cloning-dark.svg">
  <img alt="Scatter chart of average error over nine languages against model size, with voice cloning. NeuTTS Mini 1 has the lowest error (1.94%) and the fewest parameters of the 11 models; the next is OmniVoice with 1.99%." src="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/leaderboard-cloning-light.svg" width="410">
</picture>

Error is the share of words that a speech recogniser hears wrongly, or of characters in Chinese, Japanese and Korean.

**Time to first speech heard** is the time from the request until a listener hears speech, in an app that plays every sample from the first chunk on. **Real-time factor** is the time it takes to make the speech, divided by the length of the speech: 0.05 is 20 times faster than real time. **Peak memory** is the most memory the app used at once.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/phone-benchmark-android-dark.svg">
  <img alt="Bar chart, medians over 43 Android phones: time to first speech heard: NeuTTS Mini 1 47 ms, Phonon 40M 209 ms, Kokoro-82M 2,752 ms; real-time factor: NeuTTS Mini 1 0.095, Phonon 40M 0.193, Kokoro-82M 1.081" src="https://raw.githubusercontent.com/neuphonic/neutts/main/assets/phone-benchmark-android-light.svg" width="600">
</picture>

| | NeuTTS Mini 1 | Phonon 40M | Kokoro-82M |
|---|---:|---:|---:|
| Time to first speech heard | 47 ms | 209 ms | 2,752 ms |
| Real-time factor | 0.095 | 0.193 | 1.081 |
| Peak memory | 206 MB | 262 MB | 673 MB |

Medians over 43 Android phones in December 2026, NeuTTS Mini 1 at its default threads and Phonon 40M at two threads, as in Gradium's Android guide, and Kokoro-82M at two threads. Five short English sentences each. NeuTTS and Phonon ran as 8-bit models. Kokoro ran in full precision and makes each sentence or clause whole, so its first speech comes when one is finished.

Measured with an earlier 16M audio decoder; the released 10.7M decoder is smaller and measured as fast or faster.

## Choose a runtime

| You want to… | Use | Model | Works on |
|---|---|---|---|
| [Add speech to a Python script or server](#python) | Python, `NeuTTSMini` | NeuTTS Mini 1 | macOS 13+ on Apple silicon, Linux x86-64 and ARM64 (glibc 2.28+), 64-bit Windows |
| [Make a speech file from the terminal](#command-line) | The `neutts` tool, built from source | NeuTTS Mini 1 | macOS, Linux, Windows |
| [Add speech to an iPhone or Mac app](#iphone-and-mac-apps) | Swift package, built from source | NeuTTS Mini 1 | iOS 16+, macOS 13+ on Apple silicon |
| [Add speech to an Android app](#android) | Android library (AAR), built from source | NeuTTS Mini 1 | Android 7+, 64-bit ARM |
| [Call it from C, C++ or another language](#c-and-c) | C library, built from source | NeuTTS Mini 1 | All of the above |
| [Clone a voice on the device](#clone-a-voice) | Any of the above | NeuTTS Mini 1 | All of the above |
| [Speak with emotion](#emotions) | PyTorch or llama.cpp, `NeuTTS2E` | NeuTTS-2E | macOS, Linux, Windows |

NeuTTS Mini 1 needs a processor with AVX2 on Intel and AMD (from 2013 and 2015). In Python on ARM Linux it needs Armv8.2 with the dot product and half-precision instructions, such as a Raspberry Pi 5 or AWS Graviton2.

## Models

| | NeuTTS Mini 1 | NeuTTS-2E |
|---|---|---|
| **Best for** | Phones and computers, cloning voices | Emotions |
| **Languages** | 9: English, French, German, Spanish, Portuguese, Italian, Korean, Chinese and Japanese | English |
| **Voices** | 20 stock voices, or cloned from a recording | 4 speakers, 6 emotions and neutral |
| **Parameters** | ~37M | ~236M |
| **Streaming** | Yes | With GGUF |
| **Licence** | NeuTTS Open License 1.1 | Apache 2.0 |

Parameters are for the speech model, without the part that turns its output into sound.

| Model | Hugging Face |
|---|---|
| NeuTTS Mini 1 | [Model](https://huggingface.co/neuphonic/neutts-mini-1) |
| NeuTTS-2E | [Model](https://huggingface.co/neuphonic/neutts-2e) · [Q8 GGUF](https://huggingface.co/neuphonic/neutts-2e-q8-gguf) · [Q4 GGUF](https://huggingface.co/neuphonic/neutts-2e-q4-gguf) · [Demo](https://huggingface.co/spaces/neuphonic/neutts-2e) |

The earlier models, NeuTTS-Air and NeuTTS-Nano, still work: from 2.0.0 they need `pip install "neutts[torch]"`, and code written for 1.4.1 runs without changes. See the [examples](https://github.com/neuphonic/neutts/blob/main/examples/README.md).

### Get the model

Every NeuTTS model downloads from a gated Hugging Face repository with your own account. Once per computer:

1. Accept the terms on the model's page: [NeuTTS Mini 1](https://huggingface.co/neuphonic/neutts-mini-1), or for NeuTTS-Air, NeuTTS-Nano and NeuTTS-2E their own page and [NeuCodec's](https://huggingface.co/neuphonic/neucodec).
2. Log in with `hf auth login`, or set `HF_TOKEN` to a [token](https://huggingface.co/settings/tokens) with read access. In a terminal, Python asks for the token if you skip this step.

For apps and the command line, download the files into a folder:

```sh
runtime/scripts/get_models.sh runtime/models    # --cpu-only leaves out the Neural Engine's files
```

Add `--cloning` if you want to make new voices, and `--japanese` for Japanese.

Python can use that folder too: `NeuTTSMini("runtime/models")`. Never put your token inside an app.

## Voices

**NeuTTS Mini 1** comes with 20 voices ([the list](https://github.com/neuphonic/neutts/blob/main/neutts/voices/VOICES.md)):

| Language | Voices |
| --- | --- |
| English | `arthur` (male, British), `nora` (female, American) |
| German | `jonas` (male), `lena` (female) |
| Spanish | `javier` (male), `valeria` (female) |
| French | `camille` (female), `louis` (male), `elise` (female) |
| Italian | `giulia` (female), `luca` (male) |
| Japanese | `haruka` (female), `ren` (male) |
| Korean | `minji` (female), `junho` (male) |
| Portuguese | `rafael` (male), `sofia` (female) |
| Chinese | `wei` (male), `lin` (female), `jun` (male) |

A voice sounds best in the language of its recording, and without a `speaker` each language uses the first voice listed for it. Use a voice in the language of the text, built-in or cloned; a voice can speak other languages too, but less reliably. Japanese also needs a dictionary (107 MB). Python downloads it the first time you use Japanese, unless you gave it a folder; `get_models.sh --japanese` puts it in a folder. To use your own, see [Clone a voice](#clone-a-voice). The other voices of version 2.0 still work, with a warning that names their replacement.

<details>
<summary>How to record a good voice to clone</summary>

1. Mono, 16 to 44 kHz, saved as a `.wav` file.
2. Up to 20 seconds of speech. The best length for NeuTTS Mini 1 is 5 to 8 seconds.
3. Clean, with little or no background noise.
4. Natural, continuous speech with few pauses, as in a conversation.

Only clone a voice with the speaker's permission.

</details>

**NeuTTS-2E** has four speakers: `emily`, `paul`, `sophie` and `steven`.

## Quick start

### Python

<details open>
<summary>NeuTTS Mini 1 in Python</summary>

```sh
pip install neutts
```

```python
from neutts import NeuTTSMini
import soundfile as sf

tts = NeuTTSMini()    # open it once and keep it

# A whole sentence
wav = tts.infer("It costs $5 on 3 May.", speaker="arthur")
sf.write("speech.wav", wav, tts.sample_rate)

# In pieces, to play while the rest is being made
for chunk in tts.infer_stream("You can hear this before it is finished."):
    ...    # a NumPy array of float32 samples, mono, 24 kHz

# With the time of each word, in seconds
# Each word comes back as you wrote it, such as "$5"; as_written=False gives the form the model reads
wav, words = tts.infer_with_words("Follow along with me.")
for word in words:
    print(word.text, word.start, word.end)

# Both: each piece of audio with the words whose times became known since the last one
for chunk, words in tts.infer_stream_with_words("Follow along with me."):
    ...

# Another language
wav = tts.infer("Das kostet 5 Euro.", language="de")
```

Languages: `en`, `fr`, `de`, `es`, `pt`, `it`, `ko`, `zh`, `ja`.

Options when you open the model, as in `NeuTTSMini(seed=0)`:

| Option | What it does |
|---|---|
| `language="en-GB"` | Reads numbers, dates and times the British way. In Python, `en-AU`, `en-IE`, `en-IN`, `en-NZ` and `en-ZA` use the same readings. Other English regions use American readings, with a warning unless you pass `en` or `en-US`. The voice's accent stays the same. A call can also take `language`, as in the last example. |
| `seed=0` | Uses the same random seed for every call. |
| `n_threads=4` | Sets the number of threads. By default it picks a good number for the computer. |
| `neural_engine="off"` | On a Mac, uses the processor only and skips the extra download. |

On a Mac with an M2 or newer, part of the model runs on the Neural Engine (macOS 14, or macOS 15 for all of it). It loads in the background while the processor speaks. Call `tts.prepare()` when you know that speech is coming: after a quiet spell, it wakes the Neural Engine.

A long text starts sooner with `sentences=True` in `infer_stream` or `infer_stream_with_words`: it is made sentence by sentence.

</details>

### Command line

<details>
<summary>Make a speech file from the terminal</summary>

The tool is built from source. You need `curl`, CMake 3.20 or newer and a C++20 compiler (on Linux, GCC 11 or newer, or clang 16 or newer). From a clone of this repository (`git clone --recurse-submodules`):

```sh
cd runtime
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --config Release
scripts/get_models.sh models
```

```sh
build/neutts --backbone models/neutts-backbone-q8_0.gguf --decoder models/neutts-decoder-q8_0.gguf \
    --voice ../neutts/voices/arthur.mtv --voice-text "People look, but no one ever finds it." \
    --data build/neutts-data --text "Hello from my own computer." --out hello.wav
```

`--voice-text` is what the voice's recording says: [`voices.json`](https://github.com/neuphonic/neutts/blob/main/neutts/voices/voices.json) has it for each voice. Add `--lang de` for another language, or `--stream` to see how soon the first audio came. `build/neutts --help` lists the rest.

On Windows, add `-T ClangCL` to the first `cmake` command; the program is then `build\Release\neutts.exe`. [Build guide](https://github.com/neuphonic/neutts/blob/main/runtime/README.md#build)

</details>

### iPhone and Mac apps

<details>
<summary>Add speech to a Swift app</summary>

1. On a Mac with Xcode, build the library and download the model. From a clone of this repository (`git clone --recurse-submodules`):

   ```sh
   cd runtime
   scripts/build_apple.sh
   scripts/get_models.sh /path/to/MyApp/Models
   cp ../neutts/voices/arthur.mtv /path/to/MyApp/Models
   ```

2. In Xcode, choose **File > Add Package Dependencies > Add Local** and pick the `runtime` folder. Add its `NeuTTS` library to your app.
3. Add `Models` to the app target as a folder, not a group. It is about 200 MB, or 80 MB if you use `get_models.sh --cpu-only`. Credit `arthur.mtv`'s recording in your app: see [VOICES.md](https://github.com/neuphonic/neutts/blob/main/neutts/voices/VOICES.md).
4. Add this file:

```swift
import AVFoundation
import NeuTTS

// Keep one Speaker for as long as the app runs. Create it and call speak() off the main thread.
final class Speaker {
    private var model: OpaquePointer?
    private var voice: OpaquePointer?
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format = AVAudioFormat(standardFormatWithSampleRate: Double(NEUTTS_SAMPLE_RATE), channels: 1)!

    init(models: URL) throws {
        let data = Bundle(identifier: "com.neuphonic.NeuTTS")!.path(forResource: "neutts-data", ofType: nil)!
        let path = { models.appendingPathComponent($0).path }
        var options = neutts_options_default()
        let opened = data.withCString { data in
            options.data_dir = data
            return neutts_model_open(path("neutts-backbone-q8_0.gguf"), path("neutts-decoder-q8_0.gguf"), &options, &model)
        }
        guard opened == NEUTTS_OK,
              neutts_voice_open(model, path("arthur.mtv"), "People look, but no one ever finds it.", "en", &voice) == NEUTTS_OK
        else { fatalError(String(cString: neutts_last_error())) }

        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        try engine.start()
        player.play()
    }

    // Each piece plays as soon as it is made.
    func speak(_ text: String) {
        _ = neutts_synthesize_stream(model, voice, text, "en", 0, { samples, count, user in
            Unmanaged<Speaker>.fromOpaque(user!).takeUnretainedValue().play(samples!, count)
            return 1   // 0 stops early
        }, Unmanaged.passUnretained(self).toOpaque(), nil)
    }

    private func play(_ samples: UnsafePointer<Float>, _ count: Int) {
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
        buffer.frameLength = AVAudioFrameCount(count)
        buffer.floatChannelData![0].update(from: samples, count: count)
        player.scheduleBuffer(buffer)
    }
}
```

Then:

```swift
let models = Bundle.main.url(forResource: "Models", withExtension: nil)!
let speaker = try Speaker(models: models)
speaker.speak("Hello from my iPhone.")
```

The Neural Engine is used on iPhones from 2021 and Macs from 2022, with iOS 17 or macOS 14 (iOS 18 or macOS 15 for all of it). The first time the app runs, the device prepares the Neural Engine's files in the background while the processor speaks.

The app can also download the model the first time it runs, instead of carrying it. [Swift guide](https://github.com/neuphonic/neutts/blob/main/runtime/swift/README.md)

</details>

### Android

<details>
<summary>Add speech to an Android app</summary>

The library has a C API, and the two files below connect it to Kotlin.

1. Build the library and download the model. The build needs the Android NDK (r28 or newer), an Android SDK with a platform, a JDK, CMake 3.20 or newer, GCC or clang, `make`, `curl`, `zip`, `unzip` and `python3`. From a clone of this repository (`git clone --recurse-submodules`):

   ```sh
   cd runtime
   export ANDROID_NDK=/path/to/ndk
   export ANDROID_HOME=/path/to/sdk
   scripts/build_android.sh
   scripts/get_models.sh --cpu-only models
   ```

2. Copy `dist/android/neutts.aar` into `app/libs`. Copy the two `.gguf` files from `models`, and `../neutts/voices/arthur.mtv`, into `app/src/main/assets`. Credit `arthur.mtv`'s recording in your app: see [VOICES.md](https://github.com/neuphonic/neutts/blob/main/neutts/voices/VOICES.md).
3. In `app/build.gradle.kts`:

   ```kotlin
   android {
       defaultConfig { ndk { abiFilters += "arm64-v8a" } }
       buildFeatures { prefab = true }
       externalNativeBuild { cmake { path = file("src/main/cpp/CMakeLists.txt") } }
   }
   dependencies { implementation(files("libs/neutts.aar")) }
   ```

4. In `app/src/main/cpp/CMakeLists.txt`:

   ```cmake
   cmake_minimum_required(VERSION 3.22)
   project(speaker CXX)
   find_package(neutts REQUIRED CONFIG)
   add_library(speaker SHARED speaker.cpp)
   target_link_libraries(speaker neutts::neutts)
   ```

5. Add these two files. If your package isn't `com.example.app`, change it in both:

`app/src/main/cpp/speaker.cpp`

```cpp
#include <jni.h>
#include <neutts.h>
#include <string>

static neutts_model * model = nullptr;
static neutts_voice * voice = nullptr;

// folder: the app's files folder, with the two .gguf files, arthur.mtv and neutts-data in it
extern "C" JNIEXPORT jboolean JNICALL Java_com_example_app_Speaker_open(JNIEnv * env, jobject, jstring folder) {
    const char * c = env->GetStringUTFChars(folder, nullptr);
    const std::string dir = std::string(c) + "/";
    env->ReleaseStringUTFChars(folder, c);

    const std::string data = dir + "neutts-data";
    neutts_options options = neutts_options_default();
    options.data_dir = data.c_str();
    return neutts_model_open((dir + "neutts-backbone-q8_0.gguf").c_str(), (dir + "neutts-decoder-q8_0.gguf").c_str(), &options, &model) == NEUTTS_OK &&
           neutts_voice_open(model, (dir + "arthur.mtv").c_str(), "People look, but no one ever finds it.", "en", &voice) == NEUTTS_OK;
}

// The text in UTF-8. Returns mono audio at 24 kHz, or null.
extern "C" JNIEXPORT jfloatArray JNICALL Java_com_example_app_Speaker_speak(JNIEnv * env, jobject, jbyteArray text) {
    std::string utf8(env->GetArrayLength(text), '\0');
    env->GetByteArrayRegion(text, 0, (jsize) utf8.size(), (jbyte *) utf8.data());

    neutts_audio * audio = nullptr;
    if (neutts_synthesize(model, voice, utf8.c_str(), "en", 0, &audio) != NEUTTS_OK) return nullptr;
    size_t count = 0;
    const float * samples = neutts_audio_samples(audio, &count);
    jfloatArray result = env->NewFloatArray((jsize) count);
    env->SetFloatArrayRegion(result, 0, (jsize) count, samples);
    neutts_audio_free(audio);
    return result;
}
```

`Speaker.kt`

```kotlin
package com.example.app

import android.content.Context
import android.media.AudioFormat
import android.media.AudioTrack
import java.io.File

// Keep one Speaker for as long as the app runs. Create it and call say() off the main thread.
class Speaker(context: Context) {
    private external fun open(folder: String): Boolean
    private external fun speak(text: ByteArray): FloatArray?

    init {
        System.loadLibrary("speaker")
        listOf("neutts-backbone-q8_0.gguf", "neutts-decoder-q8_0.gguf", "arthur.mtv", "neutts-data").forEach { copy(context, it) }
        check(open(context.filesDir.path)) { "NeuTTS can't open its files" }
    }

    fun say(text: String) {
        val audio = speak(text.toByteArray()) ?: return
        val format = AudioFormat.Builder().setSampleRate(24000)
            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build()
        val track = AudioTrack.Builder().setAudioFormat(format)
            .setTransferMode(AudioTrack.MODE_STATIC).setBufferSizeInBytes(audio.size * 4).build()
        track.write(audio, 0, audio.size, AudioTrack.WRITE_BLOCKING)
        track.play()
    }

    // The library reads files, and assets aren't files: copy them once.
    private fun copy(context: Context, name: String) {
        val inside = context.assets.list(name).orEmpty()
        val file = File(context.filesDir, name)
        if (inside.isNotEmpty()) inside.forEach { copy(context, "$name/$it") }
        else if (!file.exists()) {
            file.parentFile!!.mkdirs()
            context.assets.open(name).use { from -> file.outputStream().use { from.copyTo(it) } }
        }
    }
}
```

Then, on a background thread:

```kotlin
val speaker = Speaker(context)
speaker.say("Hello from my Android phone.")
```

To play audio while it is still being made, call `neutts_synthesize_stream` instead, as in the [C example](#c-and-c). [Android guide](https://github.com/neuphonic/neutts/blob/main/runtime/README.md#phones)

</details>

### C and C++

<details>
<summary>Use the C library</summary>

The C API is one header, [`neutts.h`](https://github.com/neuphonic/neutts/blob/main/runtime/include/neutts.h). Any language that can call C can use it. From a clone of this repository (`git clone --recurse-submodules`):

```sh
cd runtime
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNEUTTS_SHARED=ON
cmake --build build -j --config Release
scripts/get_models.sh models
```

`hello.c`, in the `runtime` folder:

```c
#include <stdio.h>
#include "neutts.h"

static int on_audio(const float *samples, size_t count, void *file) {
    fwrite(samples, sizeof(float), count, file);   // or play it: mono, 24 kHz, -1 to 1
    return 1;                                      // 0 stops early
}

int main(void) {
    neutts_options options = neutts_options_default();
    options.data_dir = "build/neutts-data";

    neutts_model *model = NULL;
    neutts_voice *voice = NULL;
    if (neutts_model_open("models/neutts-backbone-q8_0.gguf", "models/neutts-decoder-q8_0.gguf", &options, &model) != NEUTTS_OK ||
        neutts_voice_open(model, "../neutts/voices/arthur.mtv", "People look, but no one ever finds it.", "en", &voice) != NEUTTS_OK) {
        fprintf(stderr, "%s\n", neutts_last_error());
        return 1;
    }

    FILE *file = fopen("hello.f32", "wb");
    neutts_synthesize_stream(model, voice, "Hello from my own computer.", "en", 0, on_audio, file, NULL);
    fclose(file);

    neutts_voice_close(voice);
    neutts_model_close(model);
    return 0;
}
```

On macOS or Linux:

```sh
cc hello.c -Iinclude -Lbuild -lneutts -Wl,-rpath,build -o hello
./hello    # writes hello.f32: raw float samples, mono, 24 kHz
```

Open the model once and reuse it. `neutts_synthesize` returns a whole sentence at once, with word timings. [Runtime guide](https://github.com/neuphonic/neutts/blob/main/runtime/README.md)

</details>

### Clone a voice

<details>
<summary>Clone a voice with NeuTTS Mini 1</summary>

You need [a good recording](#voices) of a few seconds (5 to 8 work best) and every word that is said in it. Everything runs on your own device. Making a voice is only needed once.

In Python:

```python
from neutts import NeuTTSMini
import soundfile as sf

tts = NeuTTSMini()
tts.add_voice("me", "me.wav", "Every word I say in the recording.", save_as="me.mtv")
sf.write("cloned.wav", tts.infer("This is my own voice.", speaker="me"), tts.sample_rate)
```

The first recording downloads the voice encoder (50 MB). Next time, add the saved voice instead, which doesn't need it: `tts.add_voice("me", "me.mtv", "Every word I say in the recording.")`. For a recording in another language, add `language="de"`. The voice can speak the other languages too. `tts.remove_voice("me")` frees a voice you no longer need.

NeuTTS trims the recording and evens out its level. Cut any pause of several seconds first. If the recording could make a better voice, a warning says why.

From the [command line](#command-line), after `scripts/get_models.sh --cloning models`:

```sh
build/neutts --backbone models/neutts-backbone-q8_0.gguf --decoder models/neutts-decoder-q8_0.gguf \
    --encoder models/neutts-voice-encoder-q8_0.gguf --clone me.wav --voice me.mtv \
    --voice-text "Every word I say in the recording." \
    --data build/neutts-data --text "This is my own voice." --out cloned.wav
```

In an app, or in C:

```c
// samples: float, mono, -1 to 1. Writes me.mtv, which neutts_voice_open opens like any other voice.
neutts_voice_create(model, "models/neutts-voice-encoder-q8_0.gguf", samples, count, sample_rate,
                    "Every word I say in the recording.", "en", "me.mtv");
```

Only the app or computer that makes the voice needs the encoder. You can also make `me.mtv` on a computer and ship it in your app.

Only clone a voice with the speaker's permission.

</details>

### Emotions

<details>
<summary>Speak with emotion with NeuTTS-2E</summary>

NeuTTS-2E is a separate model, in English.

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

The emotions are `angry`, `disgusted`, `fearful`, `happy`, `neutral`, `sad` and `surprised`.

Or from a clone of this repository:

```sh
python -m examples.basic_example_emotions \
    --input_text "I can't believe it's finally here!" --speaker emily --emotion happy
```

To stream it, `pip install "neutts[all]"` (it adds llama.cpp and ONNX Runtime) and run `examples.basic_streaming_example_emotions` with the GGUF files. The [examples guide](https://github.com/neuphonic/neutts/blob/main/examples/README.md#gguf-backbones) has the fastest way to install llama.cpp for your computer.

[Watch the NeuTTS-2E demo](https://github.com/user-attachments/assets/07bf3eaf-2ade-47c4-9d8e-82b583bfbd88)

</details>

## FAQ

**Do I need a GPU?** No. NeuTTS Mini 1 is made for the processor in an ordinary phone or computer, and on Apple devices it also uses the Neural Engine.

**Does it work offline?** Yes, once the model is on the device. Your text and audio stay on it.

**Does NeuTTS Mini 1 send anything?** Anonymous usage counts can be disabled with `NEUTTS_TELEMETRY=0`, set before the first model opens. See our [privacy policy](https://neuphonic.com/legal/privacy-policy).

**How are numbers and dates read?** NeuTTS Mini 1 writes them out in the language you choose.

**Will I get the same audio every time?** Each call prints the random seed it used. With NeuTTS Mini 1, the same text, voice and `seed` give the same audio on a newly opened model and the same computer.

**How long can the text be?** NeuTTS Mini 1 speaks up to 30 seconds a call: text that would clearly take longer is refused, and audio that reaches the limit stops there with a warning. Split long text at sentences or paragraphs, or stream it with `sentences=True`. NeuTTS-2E handles about 30 seconds of audio at a time.

**Can I use a model in several processes?** Open it in each process. With `multiprocessing`, use the `spawn` start method, or open the model inside the worker.

## Building from source

`pip install .` builds NeuTTS Mini 1's engine, so it needs git and a C++20 compiler (on Linux, GCC 11 or newer, or clang 16 or newer). pip fetches CMake by itself.

| System | Install first |
|---|---|
| macOS | `xcode-select --install` |
| Ubuntu or Debian | `sudo apt install build-essential git` |
| Windows | [Git](https://git-scm.com/downloads/win), and Visual Studio 2022 with **Desktop development with C++** and **C++ Clang tools for Windows**. Visual Studio 2026 doesn't work yet. |

| If it says | Do this |
|---|---|
| `CMAKE_CXX_COMPILER not set` | Install the compiler above, then try again. |
| `Visual Studio's C++ Clang tools are not installed` | Add them in the Visual Studio Installer. Without them, NeuTTS installs without Mini 1's engine. |

The build also downloads source code, so it needs an internet connection.

## Guides

- [Runtime](https://github.com/neuphonic/neutts/blob/main/runtime/README.md): build options, phones and the Neural Engine
- [Swift](https://github.com/neuphonic/neutts/blob/main/runtime/swift/README.md): iPhone and Mac apps, and downloading the model inside the app
- [Examples](https://github.com/neuphonic/neutts/blob/main/examples/README.md): scripts for each model, and a [notebook](https://github.com/neuphonic/neutts/blob/main/examples/interactive_example.ipynb)

Something not working? [Open an issue](https://github.com/neuphonic/neutts/issues) with your version, device and a short example.

## Working on NeuTTS

PyAudio needs PortAudio first: `brew install portaudio` on macOS, `sudo apt install portaudio19-dev` on Ubuntu or Debian.

```sh
pip install -r requirements-dev.txt
pip install -e ".[all]"
pre-commit install
pytest tests/
```

`RUN_SLOW=true pytest tests/` also loads every official model and codec.

## Licence

Copyright 2025-2026 Neuphonic Limited.

The code, NeuTTS Mini 1 and NeuTTS-Nano are under the [NeuTTS Open License 1.1](https://github.com/neuphonic/neutts/blob/main/LICENSE). NeuTTS-Air and NeuTTS-2E are under Apache 2.0. NeuTTS Mini 1's model files include parts of [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base), under Apache 2.0, and its stock voices are made from openly licensed recordings: see [THIRD_PARTY_NOTICES.md](https://github.com/neuphonic/neutts/blob/main/THIRD_PARTY_NOTICES.md) and [VOICES.md](https://github.com/neuphonic/neutts/blob/main/neutts/voices/VOICES.md). The runtime's third-party code is listed in its [notices](https://github.com/neuphonic/neutts/blob/main/runtime/THIRD_PARTY_NOTICES.md), and the Python package's in [THIRD_PARTY_NOTICES.md](https://github.com/neuphonic/neutts/blob/main/THIRD_PARTY_NOTICES.md).

Please don't use these models to deceive or harm people. Our only website is [neuphonic.com](https://neuphonic.com): sites such as neutts.com are not ours.
