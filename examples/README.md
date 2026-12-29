# Examples

The models download from Hugging Face the first time they run. Accept the terms on each model's page (for NeuTTS-Air,
NeuTTS-Nano and NeuTTS-2E, also on [NeuCodec's](https://huggingface.co/neuphonic/neucodec)), then log in with
`hf auth login` or set `HF_TOKEN` to a [token](https://huggingface.co/settings/tokens) with read access.

### NeuTTS Mini 1

```bash
python -m examples.basic_example_mini \
  --input_text "Hallo, wie geht es dir?" \
  --speaker lena \
  --language de
```

Add `--stream` to make the audio in pieces, or `--backbone` with a folder that holds the model's files.

### GGUF Backbones

To run the model with `llama-cpp-python` in GGUF format, select a GGUF backbone when initializing the example script.

```bash
python -m examples.basic_example \
  --input_text "My name is Andy. I'm 25 and I just moved to London. The underground is pretty confusing, but it gets me around in no time at all." \
  --ref_audio ./samples/jo.wav \
  --ref_text ./samples/jo.txt \
  --backbone neuphonic/neutts-nano-q4-gguf
```

`pip install "neutts[all]"` adds `llama-cpp-python` and ONNX Runtime. For the best speed, build `llama-cpp-python` for your computer:

**macOS, Apple silicon**

```sh
CMAKE_ARGS="-DGGML_METAL=OFF -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple" pip install "neutts[llama]" --force-reinstall --no-cache-dir
```

**Linux**, with OpenBLAS installed (`sudo apt-get install libopenblas-dev` on Ubuntu)

```sh
CMAKE_ARGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS" pip install "neutts[llama]" --force-reinstall --no-cache-dir
```

**Windows**, in PowerShell, with [OpenBLAS](https://github.com/OpenMathLib/OpenBLAS/blob/develop/docs/install.md) installed

```pwsh
$env:CMAKE_ARGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS"; pip install "neutts[llama]" --force-reinstall --no-cache-dir
```

For a GPU, use the flags in the [llama-cpp-python guide](https://github.com/abetlen/llama-cpp-python/blob/main/README.md).

### Pre-encode a reference

Reference encoding can be done ahead of time to reduce latency whilst inferencing the model; to pre-encode a reference you only need to provide a reference audio, as in the following script:

```bash
python -m examples.encode_reference \
 --ref_audio  ./samples/jo.wav \
 --output_path ./samples/jo.pt
 ```

Note that `basic_streaming_example.py` requires a pre-encoded reference. `basic_example.py` will encode your reference if a pre-encoding does not exist, and will save and use it in future runs with the same reference.

### Minimal Latency Example

To take advantage of encoding references ahead of time, we have compiled the codec decoder into an [onnx graph](https://huggingface.co/neuphonic/neucodec-onnx-decoder) that enables inferencing NeuTTS without loading the encoder.
This helps in resource-constrained environments.

To test the decoder, `pip install "neutts[all]"` and run the following:

```bash
python -m examples.basic_example \
  --input_text "My name is Andy. I'm 25 and I just moved to London. The underground is pretty confusing, but it gets me around in no time at all." \
  --ref_audio samples/jo.wav \
  --ref_text samples/jo.txt \
  --backbone neuphonic/neutts-nano-q4-gguf \
  --codec neuphonic/neucodec-onnx-decoder
```

Since the onnx codec is decoder-only, this requires the pre-encoded reference (e.g. `samples/jo.pt`) to already exist alongside the wav.

### Offline Usage

`NeuTTS` also takes folders that hold the files of a model's Hugging Face repo, for both the backbone and the codec:

```python
tts = NeuTTS(
    backbone_repo="/path/to/neutts-nano",
    codec_repo="/path/to/neucodec-onnx-decoder",
    language="en-us",
)
```

A folder with a GGUF file needs the path of the file itself. The PyTorch codecs also load an encoder by name (`facebook/w2v-bert-2.0` for NeuCodec, `ntu-spml/distilhubert` for Distill-NeuCodec), which has to be in the Hugging Face cache already. The ONNX decoders need nothing else, but they can't encode a reference. Set `HF_HUB_OFFLINE=1` to stop any check for updates.

### Streaming Support

To stream the model output in chunks, try out the `basic_streaming_example.py` example. Streaming uses the GGUF backbones. Install `neutts[all]` and `pyaudio` to run this example. `pyaudio` needs the PortAudio library on macOS and Linux:

```bash
# macOS
brew install portaudio && pip install pyaudio

# Ubuntu/Debian
sudo apt install portaudio19-dev && pip install pyaudio

# Windows (prebuilt wheels)
pip install pyaudio
```

```bash
python -m examples.basic_streaming_example \
  --input_text "My name is Andy. I'm 25 and I just moved to London. The underground is pretty confusing, but it gets me around in no time at all." \
  --ref_codes samples/jo.pt \
  --ref_text samples/jo.txt \
  --backbone neuphonic/neutts-nano-q4-gguf
```

With a GGUF file of your own, also pass `--language` with its eSpeak language code, such as `en-us`.

### Emotional TTS (NeuTTS-2E)

NeuTTS-2E uses fixed speakers with bundled pre-encoded references, so the emotional examples take a `--speaker` (`emily`, `paul`, `sophie`, `steven`) and an `--emotion` (`angry`, `disgusted`, `fearful`, `happy`, `neutral`, `sad`, `surprised`) instead of reference arguments:

```bash
python -m examples.basic_example_emotions \
  --input_text "I can't believe it's finally here!" \
  --speaker emily \
  --emotion happy
```

Streaming (GGUF backbones, `neuphonic/neutts-2e-q8-gguf` by default):

```bash
python -m examples.basic_streaming_example_emotions \
  --input_text "I can't believe it's finally here!" \
  --speaker emily \
  --emotion happy \
  --backbone neuphonic/neutts-2e-q4-gguf
```
