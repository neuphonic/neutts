import argparse

import numpy as np
import soundfile as sf
from neutts import NeuTTSMini


def main(input_text, speaker, language, backbone, seed, stream, output_path):
    tts = NeuTTSMini(backbone_repo=backbone, language=language, seed=seed)

    print(f"Generating audio for input text: {input_text}")
    if stream:
        # Each chunk can be played as soon as it arrives.
        wav = np.concatenate(list(tts.infer_stream(input_text, speaker=speaker)))
    else:
        wav = tts.infer(input_text, speaker=speaker)

    print(f"Saving output to {output_path}")
    sf.write(output_path, wav, tts.sample_rate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuTTS Mini 1 Example")
    parser.add_argument(
        "--input_text", type=str, required=True, help="Input text to be converted to speech"
    )
    parser.add_argument(
        "--speaker",
        type=str,
        default=None,
        choices=list(NeuTTSMini.SPEAKERS),
        help="One of the stock speakers",
    )
    parser.add_argument("--language", type=str, default="en", help="Language of the input text")
    parser.add_argument(
        "--backbone",
        type=str,
        default="neuphonic/neutts-mini-1",
        help="Huggingface repo or local folder containing the model's files",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Optional seed for reproducible generation"
    )
    parser.add_argument("--stream", action="store_true", help="Generate the audio in chunks")
    parser.add_argument(
        "--output_path", type=str, default="output.wav", help="Path to save the output audio"
    )
    main(**vars(parser.parse_args()))
