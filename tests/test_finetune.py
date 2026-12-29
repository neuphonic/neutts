from pathlib import Path

import pytest

for package in ("accelerate", "datasets", "fire", "loguru", "omegaconf"):
    pytest.importorskip(package, reason="needs neutts[finetune]")

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from examples import finetune, phonemize_dataset  # noqa: E402


@pytest.fixture()
def tiny_backbone(tmp_path):
    """A small random model with NeuTTS's special tokens, saved to a folder."""
    vocab = Tokenizer(models.WordLevel({"<unk>": 0, "<pad>": 1}, unk_token="<unk>"))
    vocab.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=vocab, unk_token="<unk>", pad_token="<pad>"
    )
    tokenizer.add_tokens(
        ["<|SPEECH_GENERATION_START|>", "<|SPEECH_GENERATION_END|>"]
        + [f"<|speech_{i}|>" for i in range(8)]
    )
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    path = tmp_path / "backbone"
    Qwen2ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def test_finetune_example_trains_and_saves(tiny_backbone, tmp_path, monkeypatch):
    rows = [{"_id": str(i), "text": "Hello there.", "codes": [i % 8] * 4} for i in range(20)]
    asked = {}

    def load_dataset(name, **kwargs):
        asked.update(kwargs)
        return Dataset.from_list(rows).to_iterable_dataset()

    monkeypatch.setattr(finetune, "load_dataset", load_dataset)
    config = OmegaConf.load(Path(finetune.__file__).with_name("finetune_config.yaml"))
    config.update(
        restore_from=str(tiny_backbone),
        save_root=str(tmp_path),
        max_seq_len=64,
        num_samples=8,
        warmup_ratio=1.0,
        max_steps=2,
        logging_steps=1,
    )
    OmegaConf.save(config, tmp_path / "config.yaml")

    finetune.main(str(tmp_path / "config.yaml"))

    assert asked["streaming"]
    AutoModelForCausalLM.from_pretrained(tmp_path / config.run_name)
    assert (tmp_path / config.run_name / "tokenizer.json").is_file()
    args = torch.load(tmp_path / config.run_name / "training_args.bin", weights_only=False)
    assert args.warmup_steps == 2


def test_finetune_example_trains_on_a_phonemized_dataset(tiny_backbone, tmp_path, monkeypatch):
    rows = [{"text": "Hello there.", "codes": [i % 8] * 4} for i in range(8)]
    Dataset.from_list(rows).save_to_disk(tmp_path / "raw")
    phonemize_dataset.main(
        str(tmp_path / "raw"), str(tmp_path / "phonemized"), load_from_disk_path=True
    )
    phonemized = Dataset.load_from_disk(tmp_path / "phonemized")
    assert all(phonemized["phones"])

    def no_phonemizer(language):
        raise AssertionError("the dataset already has phones")

    monkeypatch.setattr(finetune, "BasePhonemizer", no_phonemizer)
    config = OmegaConf.load(Path(finetune.__file__).with_name("finetune_config.yaml"))
    config.update(
        restore_from=str(tiny_backbone),
        save_root=str(tmp_path),
        dataset_name=str(tmp_path / "phonemized"),
        dataset_from_disk=True,
        max_seq_len=64,
        max_steps=1,
        logging_steps=1,
    )
    OmegaConf.save(config, tmp_path / "config.yaml")

    finetune.main(str(tmp_path / "config.yaml"))

    AutoModelForCausalLM.from_pretrained(tmp_path / config.run_name)
