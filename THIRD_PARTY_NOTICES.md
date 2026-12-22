# Third-party notices: the neutts Python package

NeuTTS: Copyright 2025-2026 Neuphonic Limited, under the NeuTTS Open License 1.0 ([LICENSE](LICENSE)). The parts below keep their own licences.

NeuTTS Mini 1's runtime, which the package builds and loads, lists its own in
[runtime/THIRD_PARTY_NOTICES.md](runtime/THIRD_PARTY_NOTICES.md). The package also contains, or downloads:

| Component | Where | Licence |
| --- | --- | --- |
| Voice recordings from FLEURS | 20 of the 22 voices in `neutts/voices` are made from them. Each voice is a short excerpt of one recording, encoded by the model; some of the recordings were first cleaned with [NVIDIA NemotronLabs RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE) (OpenMDW 1.1). [VOICES.md](neutts/voices/VOICES.md) names each recording and the changes. | CC BY 4.0 ([licence](https://creativecommons.org/licenses/by/4.0/)): [FLEURS](https://huggingface.co/datasets/google/fleurs), Google |
| Voice recordings from Mozilla Common Voice | the voices `amelia` and `oscar` in `neutts/voices`, made in the same way ([VOICES.md](neutts/voices/VOICES.md)) | CC0 1.0: [Common Voice](https://commonvoice.mozilla.org) |
| Parts of [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base), Copyright 2026 Alibaba Cloud | in NeuTTS Mini 1's model files, which the package downloads: the voice encoder (`neutts-voice-encoder-q8_0.gguf`) is the encoder of [Qwen3-TTS-Tokenizer-12Hz](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz), converted and quantised to 8 bits; the decoder (`neutts-decoder-q8_0.gguf`) holds the two quantiser output projections of Qwen3-TTS's 12 Hz speech tokenizer, unchanged, and an inverse computed from them; the backbone (`neutts-backbone-q8_0.gguf`) holds Qwen3-TTS's text tokenizer (vocabulary and merges), used only to count tokens for the length limit. The voice encoder file is Qwen3-TTS's encoder as a whole, and the whole file is under the Apache License 2.0; in the other two files, only the parts listed are | Apache 2.0: [licence text](https://www.apache.org/licenses/LICENSE-2.0) |

`neutts[torch]`, the install for NeuTTS-Air, Nano and 2E, which read phonemes, also installs eSpeak NG through the [espeakng-loader](https://pypi.org/project/espeakng-loader/) package. It is not part of the neutts package, and NeuTTS Mini 1 doesn't use it. eSpeak NG is under the GPL 3.0 or later: [its COPYING](https://github.com/espeak-ng/espeak-ng/blob/master/COPYING).
