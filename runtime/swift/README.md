# NeuTTS in an iPhone or Mac app

Two modules: `NeuTTS`, the C API ([include/neutts.h](../include/neutts.h)), and `NeuTTSModels`, which downloads the model
files in the app. Needs iOS 16 or macOS 13.

1. Build the library: `scripts/build_apple.sh`.
2. In Xcode: File > Add Package Dependencies > Add Local, and choose the folder with `Package.swift`.
3. Get the model files onto the device, in one of the two ways below.

The model's Hugging Face page asks you to accept its terms, so downloads from there need a token. `scripts/get_models.sh`
uses yours on your own computer (`HF_TOKEN`, or the one `hf auth login` saved), or asks for it. **Never put your token in an
app**: anyone who has the app can read it.

## In the app

`scripts/get_models.sh MyApp/Models` downloads everything, about 200 MB (`--cpu-only`: about 80 MB, without the Neural
Engine's models). Add the folder to the app target as a folder, not a group, so the `.mlmodelc` folders stay whole:

```swift
let models = Bundle.main.url(forResource: "Models", withExtension: nil)!
let backbone = models.appendingPathComponent("neutts-backbone-q8_0.gguf").path
let decoder = models.appendingPathComponent("neutts-decoder-q8_0.gguf").path
```

### A complete example

1. On a Mac with Xcode, build the library and download the model. From a clone of this repository (`git clone --recurse-submodules`):

   ```sh
   cd runtime
   scripts/build_apple.sh
   scripts/get_models.sh /path/to/MyApp/Models
   cp ../neutts/voices/arthur.mtv /path/to/MyApp/Models
   ```

2. In Xcode, choose **File > Add Package Dependencies > Add Local** and pick the `runtime` folder. Add its `NeuTTS` library to your app.
3. Add `Models` to the app target as a folder, not a group. It is about 200 MB, or 80 MB if you use `get_models.sh --cpu-only`.
4. `arthur.mtv` is made from the VCTK Corpus, under CC BY 4.0: credit it in your app, as [VOICES.md](https://github.com/neuphonic/neutts/blob/main/neutts/voices/VOICES.md) says.
5. Add this file:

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

Two calls can make speech start sooner. `neutts_model_prepare(model)`, when you know that speech is coming, wakes the Neural Engine after a quiet spell. For a long text, `neutts_synthesize_stream_ex` with `sentences = 1` makes it sentence by sentence:

```swift
var options = neutts_stream_options_default()
options.sentences = 1
_ = neutts_synthesize_stream_ex(model, voice, text, "en", 0, &options, onAudio, nil, nil, user, nil)   // onAudio and user as in speak()
```

## Downloaded by the app

Put the folder `get_models.sh` made on your own server, with its `SHA256SUMS`, if the model's licence lets you:

```swift
import NeuTTS
import NeuTTSModels

let models = NeuTTSModels(source: URL(string: "https://example.com/neutts-mini-1/")!)
try await models.downloadModel { print("\(Int($0 * 100))%") }   // about 80 MB, the first time only

var options = neutts_options_default()
let data = Bundle(identifier: "com.neuphonic.NeuTTS")!.path(forResource: "neutts-data", ofType: nil)!
var model: OpaquePointer?
let status = data.withCString { data -> neutts_status in
    options.data_dir = data
    return neutts_model_open(models.backbone.path, models.decoder.path, &options, &model)
}
guard status == NEUTTS_OK else { fatalError(String(cString: neutts_last_error())) }

try await models.downloadNeuralEngine()   // about 120 MB, only on devices that use it
```

The app can speak as soon as `downloadModel` is done. The Neural Engine's models are used from the next
`neutts_model_open` on.

For Japanese, download its dictionary too (about 107 MB); the open model finds it. With `get_models.sh`, `--japanese` adds it.

```swift
try await models.downloadJapanese()
```

To let people use their own voice, download the voice encoder too, then make a voice file from a recording:

```swift
try await models.downloadVoiceEncoder()   // about 50 MB

// samples: [Float], mono, -1 to 1, 5 to 8 seconds of speech. sampleRate: theirs, Int32. transcript: every word in it.
let file = URL.documentsDirectory.appendingPathComponent("me.mtv")
let made = neutts_voice_create(model, models.voiceEncoder.path, samples, samples.count, sampleRate, transcript, "en", file.path)
guard made == NEUTTS_OK else { fatalError(String(cString: neutts_last_error())) }
```

Then open `me.mtv` with `neutts_voice_open` and the same transcript, as any other voice. With `get_models.sh`, `--cloning` adds the
encoder. Only clone a voice with the speaker's permission.

In an app for people who have their own Hugging Face account, such as a developer tool, the app can ask for their token and
download from the model's page:

```swift
let models = NeuTTSModels(source: NeuTTSModels.huggingFace(), token: tokenTheyTyped)
```

Keep such a token in the Keychain. It goes only to huggingface.co, never to the servers its downloads redirect to. The errors
(`NeuTTSModelsError`) say whether the token is wrong or the terms aren't accepted yet.
