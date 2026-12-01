#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

"""Supervised fine-tuning entrypoint.

Prompts are rendered with the checkpoint's own chat template
(``tokenizer.apply_chat_template``) instead of hand written strings, so the
instruction/response format always matches what the base model was tuned on.
"""

import hashlib
import os
import random
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.distributed as dist
import transformers
from datasets import load_dataset
from packaging.version import Version
from transformers import Trainer

from prompt_utils import IGNORE_INDEX, make_tokenize_fn

try:
    HF_MAJOR = Version(transformers.__version__).major
except Exception:  # pragma: no cover - defensive
    HF_MAJOR = 4

@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="checkpoint/base")
    torch_dtype: str = field(
        default="auto",
        metadata={"help": "auto | bfloat16 | float16 | float32"},
    )


@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    dev_data_path: str = field(default=None, metadata={"help": "Path to the dev data."})
    system_prompt: Optional[str] = field(
        default=None,
        metadata={"help": "Override the chat template's built-in system prompt."},
    )
    prompt_mode: str = field(
        default="chat",
        metadata={"help": "chat: use tokenizer.apply_chat_template, plain: fallback template."},
    )


@dataclass
class LoraArguments:
    """Adapter training. Off by default: the launcher decides full FT vs LoRA."""

    use_lora: bool = field(default=False)
    lora_r: int = field(default=16)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.05)
    lora_target_modules: str = field(
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    )
    merge_lora_on_save: bool = field(
        default=False,
        metadata={"help": "Save a standalone full model instead of adapter weights."},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=4096,
        metadata={"help": "Maximum sequence length."},
    )
    preprocessing_num_workers: int = field(
        default=-1,
        metadata={"help": "Workers for dataset.map; -1 derives the count from os.cpu_count()."},
    )


DTYPE_MAP = {
    "auto": "auto",
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances):
        input_ids = [torch.tensor(x["input_ids"], dtype=torch.long) for x in instances]
        labels = [torch.tensor(x["labels"], dtype=torch.long) for x in instances]
        lengths = torch.tensor([len(x) for x in input_ids], dtype=torch.long)

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id or 0

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=pad_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        # Mask by position: pad_token_id may equal eos_token_id, and comparing
        # values would silently drop real tokens in that case.
        attention_mask = torch.arange(input_ids.size(1))[None, :] < lengths[:, None]
        return dict(input_ids=input_ids, labels=labels, attention_mask=attention_mask)


def _fingerprint(*parts) -> str:
    payload = "\x1f".join(str(p) for p in parts)
    # datasets appends a shard suffix such as "_00000_of_00072" to this value.
    # Keep enough digest for cache identity while leaving room for that suffix.
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:40]


def _from_pretrained(model_name_or_path, torch_dtype, cache_dir):
    """``torch_dtype`` is named ``dtype`` from transformers v5 on."""
    kwargs = dict(cache_dir=cache_dir)
    kwargs["dtype" if HF_MAJOR >= 5 else "torch_dtype"] = torch_dtype
    try:
        return transformers.AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)
    except TypeError:
        # Extremely old/new signatures: retry with the other spelling.
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
        elif "torch_dtype" in kwargs:
            kwargs["dtype"] = kwargs.pop("torch_dtype")
        return transformers.AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)


def _build_trainer(model, training_args, data_module, tokenizer):
    attempts = [{"processing_class": tokenizer}] if HF_MAJOR >= 5 else [{"tokenizer": tokenizer}]
    attempts.append({"processing_class": tokenizer} if HF_MAJOR < 5 else {"tokenizer": tokenizer})
    error = None
    for extra in attempts:
        try:
            return Trainer(model=model, args=training_args, **data_module, **extra)
        except TypeError as exc:
            error = exc
    raise error


def _apply_lora(model, lora_args, training_args):
    """Freeze the base weights and train low-rank adapters instead."""
    from peft import LoraConfig, get_peft_model

    targets = [t.strip() for t in lora_args.lora_target_modules.split(",") if t.strip()]
    lora_config = LoraConfig(
        r=lora_args.lora_r,
        lora_alpha=lora_args.lora_alpha,
        lora_dropout=lora_args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets or None,
    )
    model = get_peft_model(model, lora_config)
    if training_args.gradient_checkpointing:
        # Frozen embeddings produce grad-less inputs, which reentrant
        # checkpointing would skip.
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        base.enable_input_require_grads()
    if training_args.local_rank in (0, -1):
        model.print_trainable_parameters()
    return model


def _save_model(model, tokenizer, training_args, lora_args):
    """Write either adapter weights or a regular HF checkpoint."""
    if lora_args.use_lora and not lora_args.merge_lora_on_save:
        model.save_pretrained(training_args.output_dir)
    else:
        model_to_save = model
        if lora_args.use_lora:
            model_to_save = model.merge_and_unload()
        # ZeRO-2 keeps full parameters on every rank, so gathering on rank 0
        # yields a regular HF checkpoint with no shard consolidation step.
        state_dict = {k: v.detach().to("cpu") for k, v in model_to_save.state_dict().items()}
        model_to_save.save_pretrained(
            training_args.output_dir, state_dict=state_dict, safe_serialization=True
        )
    tokenizer.save_pretrained(training_args.output_dir)


def train():
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, LoraArguments, TrainingArguments)
    )
    model_args, data_args, lora_args, training_args = parser.parse_args_into_dataclasses()
    transformers.set_seed(training_args.seed)

    torch_dtype = DTYPE_MAP.get(model_args.torch_dtype.lower(), "auto")
    model = _from_pretrained(
        model_args.model_name_or_path, torch_dtype, training_args.cache_dir
    )
    model.config.use_cache = False
    if lora_args.use_lora:
        model = _apply_lora(model, lora_args, training_args)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        padding_side="right",
        use_fast=True,
    )
    tokenizer.model_max_length = training_args.model_max_length
    if tokenizer.pad_token is None:
        # Reusing eos avoids resizing embeddings; the collator masks by length.
        tokenizer.pad_token = tokenizer.eos_token

    if tokenizer.chat_template is None and data_args.prompt_mode == "chat":
        if training_args.local_rank in (0, -1):
            print(
                "warning: tokenizer has no chat_template, using the plain fallback template",
                flush=True,
            )
        data_args.prompt_mode = "plain"

    raw_train = load_dataset(
        "json", data_files=data_args.data_path, split="train", cache_dir=training_args.cache_dir
    )
    raw_dev = (
        load_dataset(
            "json",
            data_files=data_args.dev_data_path,
            split="train",
            cache_dir=training_args.cache_dir,
        )
        if data_args.dev_data_path
        else None
    )
    _barrier()

    num_workers = training_args.preprocessing_num_workers
    if num_workers < 0:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        num_workers = max(1, (os.cpu_count() or 2) // max(1, world_size))

    tokenize_fn = make_tokenize_fn(
        tokenizer,
        training_args.model_max_length,
        data_args.system_prompt,
        data_args.prompt_mode,
    )
    fp_params = (
        data_args.data_path,
        data_args.prompt_mode,
        data_args.system_prompt,
        training_args.model_max_length,
        model_args.model_name_or_path,
    )

    train_dataset = raw_train.map(
        tokenize_fn,
        batched=True,
        batch_size=1000,
        num_proc=num_workers,
        remove_columns=raw_train.column_names,
        load_from_cache_file=True,
        desc="Tokenizing train dataset",
        new_fingerprint=_fingerprint("train", *fp_params, len(raw_train)),
    )
    dev_dataset = (
        raw_dev.map(
            tokenize_fn,
            batched=True,
            batch_size=1000,
            num_proc=num_workers,
            remove_columns=raw_dev.column_names,
            load_from_cache_file=True,
            desc="Tokenizing dev dataset",
            new_fingerprint=_fingerprint("dev", *fp_params, len(raw_dev)),
        )
        if raw_dev is not None
        else None
    )
    _barrier()

    if training_args.local_rank in (0, -1):
        empty_targets = sum(
            1 for row in train_dataset["labels"] if all(x == IGNORE_INDEX for x in row)
        )
        print(f"train examples: {len(train_dataset)}", flush=True)
        if empty_targets:
            print(f"warning: {empty_targets} examples have no supervised token left", flush=True)
        for index in random.sample(range(len(train_dataset)), min(3, len(train_dataset))):
            row = train_dataset[index]
            kept = [t for t in row["labels"] if t != IGNORE_INDEX]
            print(
                f"sample {index}: {len(row['input_ids'])} tokens, "
                f"{len(kept)} supervised tokens; "
                f"{tokenizer.decode(kept[:40], skip_special_tokens=False)!r}",
                flush=True,
            )

    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    data_module = dict(
        train_dataset=train_dataset, eval_dataset=dev_dataset, data_collator=data_collator
    )

    trainer = _build_trainer(model, training_args, data_module, tokenizer)

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_state()

    _barrier()
    if trainer.args.should_save:
        trained = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
        _save_model(trained, tokenizer, training_args, lora_args)
    _barrier()


if __name__ == "__main__":
    train()
