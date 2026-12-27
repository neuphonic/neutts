import warnings

import math
import re
import os
import torch

from fire import Fire
from omegaconf import OmegaConf
from functools import partial
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    default_data_collator,
)
from transformers.utils import is_torch_bf16_gpu_available
from loguru import logger as LOGGER
from datasets import Dataset, load_dataset, load_from_disk

from neutts.phonemizers import BasePhonemizer

warnings.filterwarnings("ignore")


ACRONYM = re.compile(r"(?:[a-zA-Z]\.){2,}")
ACRONYM_NO_PERIOD = re.compile(r"(?:[A-Z]){2,}")
DEFAULT_DATASET = "neuphonic/emilia-yodas-english-neucodec"
DEFAULT_LANGUAGE = "en-us"


def data_filter(sample):
    text = sample["text"]

    if len(text) == 0:
        return False

    if re.search(r"\d", text):
        return False

    if re.search(ACRONYM, text) or re.search(ACRONYM_NO_PERIOD, text):
        return False

    if text[-1] not in ".,?!":
        return False

    if "£" in text or "$" in text:
        return False

    return True


def normalize_phones(phones):
    if isinstance(phones, list):
        phones = " ".join(str(phone) for phone in phones)

    return " ".join(str(phones).split())


def get_phones(sample, g2p=None):
    if sample.get("phones"):
        return normalize_phones(sample["phones"])

    text = sample.get("text")
    phones = g2p.phonemize([text]) if g2p and text else None

    # SAFE CHECK
    if not phones or not phones[0]:
        LOGGER.warning(f"⚠️ No phones for sample: {sample.get('__key__', '<unknown>')} text={text}")
        return None

    return normalize_phones(phones[0])


def preprocess_sample(sample, tokenizer, max_len, g2p=None):

    # get special tokens
    speech_gen_start = tokenizer.convert_tokens_to_ids("<|SPEECH_GENERATION_START|>")
    ignore_index = -100  # this is from LLaMA

    # unpack sample
    vq_codes = sample["codes"]

    phones = get_phones(sample, g2p)
    if not phones:
        return None

    codes_str = "".join([f"<|speech_{i}|>" for i in vq_codes])

    # get chat format
    chat = f"""user: Convert the text to speech:<|TEXT_PROMPT_START|>{phones}<|TEXT_PROMPT_END|>\nassistant:<|SPEECH_GENERATION_START|>{codes_str}<|SPEECH_GENERATION_END|>"""  # noqa
    ids = tokenizer.encode(chat)

    # pad to make seq len
    if len(ids) < max_len:
        ids = ids + [tokenizer.pad_token_id] * (max_len - len(ids))
    else:
        ids = ids[:max_len]

    # convert to tensor
    input_ids = torch.tensor(ids, dtype=torch.long)

    labels = torch.full_like(input_ids, ignore_index)
    speech_gen_start_idx = (input_ids == speech_gen_start).nonzero(as_tuple=True)[0]
    if len(speech_gen_start_idx) > 0:
        speech_gen_start_idx = speech_gen_start_idx[0]
        labels[speech_gen_start_idx:] = input_ids[speech_gen_start_idx:]

    # create attention mask
    attention_mask = (input_ids != tokenizer.pad_token_id).long()

    # return in hf format
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def load_samples(num_samples, name=DEFAULT_DATASET, split="train", from_disk=False):
    if from_disk:
        dataset = load_from_disk(name)
        if isinstance(dataset, dict):
            dataset = dataset[split]
        return dataset.select(range(min(num_samples, len(dataset))))

    # streaming downloads only the part of the dataset that holds these rows
    stream = load_dataset(name, split=split, streaming=True)
    return Dataset.from_list(list(stream.take(num_samples)))


def main(config_fpath: str):

    # load config
    print(f"Loading config from {config_fpath}")
    config = OmegaConf.load(config_fpath)
    checkpoints_dir = os.path.join(config.save_root, config.run_name)
    LOGGER.info(f"Logging to: {checkpoints_dir}")

    restore_from = config.restore_from

    print(f"Loading checkpoint from {restore_from}")
    tokenizer = AutoTokenizer.from_pretrained(restore_from)
    model = AutoModelForCausalLM.from_pretrained(restore_from, dtype="auto")

    dataset = load_samples(
        config.get("num_samples", 2000),
        name=config.get("dataset_name", DEFAULT_DATASET),
        split=config.get("dataset_split", "train"),
        from_disk=config.get("dataset_from_disk", False),
    )

    g2p = None
    if "phones" not in dataset.column_names:
        LOGGER.warning(
            "Dataset has no `phones` column, so its text is phonemized now. "
            "Run examples/phonemize_dataset.py once to do this before finetuning."
        )
        # the phonemizer that NeuTTS uses for inference, with the espeak-ng that neutts installs
        g2p = BasePhonemizer(config.get("language", DEFAULT_LANGUAGE))

    partial_preprocess = partial(
        preprocess_sample,
        tokenizer=tokenizer,
        max_len=config.max_seq_len,
        g2p=g2p,
    )

    if "text" in dataset.column_names:
        dataset = dataset.filter(data_filter)
    dataset = dataset.map(partial_preprocess, remove_columns=dataset.column_names)

    training_args = TrainingArguments(
        output_dir=checkpoints_dir,
        do_train=True,
        learning_rate=config.lr,
        max_steps=config.max_steps,
        bf16=is_torch_bf16_gpu_available(),
        per_device_train_batch_size=config.per_device_train_batch_size,
        warmup_steps=math.ceil(config.warmup_ratio * config.max_steps),
        save_steps=config.save_steps,
        logging_steps=config.logging_steps,
        save_strategy="steps",
        ignore_data_skip=True,
        dataloader_drop_last=True,
        remove_unused_columns=False,
        torch_compile=config.get("torch_compile", False),
        dataloader_num_workers=config.get("dataloader_num_workers", 0),
    )

    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=dataset,
        data_collator=default_data_collator,
    )
    trainer.train()
    trainer.save_model(checkpoints_dir)


if __name__ == "__main__":
    Fire(main)
