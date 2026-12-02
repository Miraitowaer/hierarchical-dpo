"""Online hierarchical DPO with line-diff token masking.

For every prompt the policy samples several translations, executes them, and
groups candidates as:

* perfect: runs and matches the reference stdout,
* sync: runs but produces a different stdout,
* failed: does not compile or run.

Preference pairs follow perfect > sync > failed.  Every pair contributes two
objectives: standard DPO over the complete responses and H-DPO over the
chosen/rejected line-diff regions, where one-sided blocks are represented by a
``[MISSING BLOCK PUNISHMENT]`` placeholder on the opposite side.  Prompts and
full responses are rendered with the tokenizer's chat template, so the policy
sees the same format during SFT, mining and preference training.
"""

from __future__ import annotations

import difflib
import gc
import itertools
import json
import logging
import multiprocessing
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from accelerate import Accelerator, InitProcessGroupKwargs
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    set_seed,
)

from ours_common import (
    IGNORE_INDEX,
    build_texts,
    extract_code,
    parse_translation_direction,
    render_prompt,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("ours-hdpo")


@dataclass
class ScriptArguments:
    sft_model_path: str = field(metadata={"help": "Merged SFT checkpoint."})
    data_path: str = field(metadata={"help": "JSONL data produced by weighted_sampling.py."})
    output_dir: str = field(metadata={"help": "Training output directory."})

    max_pairs: int = field(
        default=4,
        metadata={"help": "Maximum preference pairs retained per source prompt."},
    )
    num_generations: int = field(default=4)
    temperature: float = field(default=0.8)
    top_p: float = field(default=0.95)
    max_new_tokens: int = field(default=768)
    max_perfect: int = field(default=2)
    max_sync: int = field(default=3)
    max_failed: int = field(default=3)

    learning_rate: float = field(default=5e-7)
    per_device_train_batch_size: int = field(default=1)
    gradient_accumulation_steps: int = field(default=32)
    gradient_checkpointing: bool = field(default=True)
    num_train_epochs: float = field(default=3.0)
    beta: float = field(default=0.2)
    max_length: int = field(default=4096)
    logging_steps: int = field(default=1)
    save_steps: int = field(
        default=0,
        metadata={
            "help": "Periodic DeepSpeed checkpoints; disabled by default because "
            "each one stores full optimizer state. The final model is always saved."
        },
    )
    seed: int = field(default=42)

    context_k: int = field(
        default=0,
        metadata={
            "help": "Diff-mask context tokens on each side; 0 uses only the "
            "changed lines."
        },
    )
    mask_length_norm: bool = field(
        default=False,
        metadata={"help": "Normalize masked log-probabilities by token count."},
    )
    include_gt: bool = field(
        default=True,
        metadata={"help": "Always retain the ground-truth Correct anchor."},
    )
    use_hierarchical_pairs: bool = field(
        default=True,
        metadata={
            "help": "Use Correct-Flawed/Flawed-Error tiers; False uses binary "
            "Correct-vs-rest DPO."
        },
    )
    use_diff_mask: bool = field(
        default=True,
        metadata={"help": "Optimize the masked H-DPO objective alongside global DPO."},
    )
    torch_dtype: str = field(
        default="float16",
        metadata={"help": "Policy/reference parameter dtype: float16 or bfloat16."},
    )

    execution_timeout: float = field(default=120.0)
    compile_timeout: float = field(default=120.0)
    memory_limit_mb: int = field(default=2048)
    execution_workers: int = field(default=8)
    save_rollouts: bool = field(
        default=True,
        metadata={"help": "Write one JSONL rollout trace per rank and epoch."},
    )


class CodeExecutor:
    """Compile/run candidates and compare stdout with the reference program."""

    def __init__(
        self,
        execution_timeout: float = 120.0,
        compile_timeout: float = 120.0,
        memory_limit_mb: int = 2048,
    ):
        self.execution_timeout = execution_timeout
        self.compile_timeout = compile_timeout
        self.memory_limit_mb = memory_limit_mb

    def _limited(self, command: list[str]) -> list[str]:
        """Apply a soft 2 GB virtual-memory cap to one program."""
        if self.memory_limit_mb <= 0:
            return command
        limit_kb = self.memory_limit_mb * 1024
        joined = " ".join(shlex.quote(part) for part in command)
        return ["/bin/bash", "-c", f"ulimit -S -v {limit_kb}; exec {joined}"]

    @staticmethod
    def detect_language(instruction: str, gt_code: str) -> str:
        category, target = parse_translation_direction(instruction)
        if category != "unknown":
            return target
        lowered = (instruction or "").lower()
        for language in ("python", "java", "cpp", "c++"):
            if f" to {language}" in lowered:
                return "cpp" if language == "c++" else language
        fenced = re.search(r"```([a-zA-Z0-9_+#]+)", gt_code or "")
        if fenced:
            return fenced.group(1).lower()
        return "python"

    def run_code_sync(self, code: str, language: str, input_str: str = "") -> tuple[bool, str]:
        code = extract_code(code)
        if not code:
            return False, ""

        # Each program gets a single 120 s budget covering both compilation
        # and execution. ``compile_timeout`` caps the compile phase inside
        # that shared deadline; it does not add to it.
        deadline = time.monotonic() + max(1.0, float(self.execution_timeout))

        def run_with_budget(command: list[str], timeout: float, **kwargs):
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            return subprocess.run(
                command,
                timeout=min(max(1.0, float(timeout)), budget),
                **kwargs,
            )

        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                if language in {"python", "py"}:
                    path = Path(temp_dir) / "candidate.py"
                    path.write_text(code, encoding="utf-8")
                    proc = run_with_budget(
                        self._limited([sys.executable, str(path)]),
                        self.execution_timeout,
                        input=input_str,
                        text=True,
                        capture_output=True,
                    )
                    return proc.returncode == 0, proc.stdout.strip() if proc.returncode == 0 else ""

                if language in {"cpp", "c++"}:
                    source = Path(temp_dir) / "candidate.cpp"
                    binary = Path(temp_dir) / "candidate.out"
                    source.write_text(code, encoding="utf-8")
                    compile_proc = run_with_budget(
                        self._limited(
                            ["g++", "-O2", "-w", str(source), "-o", str(binary)]
                        ),
                        self.compile_timeout,
                        capture_output=True,
                        text=True,
                    )
                    if compile_proc.returncode != 0:
                        return False, ""
                    proc = run_with_budget(
                        self._limited([str(binary)]),
                        self.execution_timeout,
                        input=input_str,
                        text=True,
                        capture_output=True,
                    )
                    return proc.returncode == 0, proc.stdout.strip() if proc.returncode == 0 else ""

                if language == "java":
                    class_match = re.search(r"\bclass\s+(\w+)", code)
                    class_name = class_match.group(1) if class_match else "Main"
                    source = Path(temp_dir) / f"{class_name}.java"
                    source.write_text(code, encoding="utf-8")
                    compile_proc = run_with_budget(
                        self._limited(["javac", str(source)]),
                        self.compile_timeout,
                        capture_output=True,
                        text=True,
                    )
                    if compile_proc.returncode != 0:
                        return False, ""
                    proc = run_with_budget(
                        self._limited(["java", "-cp", temp_dir, class_name]),
                        self.execution_timeout,
                        input=input_str,
                        text=True,
                        capture_output=True,
                    )
                    return proc.returncode == 0, proc.stdout.strip() if proc.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError, UnicodeDecodeError):
            # Candidate programs are untrusted: a crash, timeout or non-UTF-8
            # stdout must count as a failed sample, not abort the run.
            return False, ""
        return False, ""

    def batch_evaluate(
        self,
        gt_code: str,
        candidates: list[str],
        language: str,
        workers: int = 16,
    ) -> tuple[list[str], list[str], list[str]]:
        gt_success, gt_stdout = self.run_code_sync(gt_code, language)
        if not candidates:
            return [], [], []

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(candidates)))) as pool:
            results = list(pool.map(lambda item: self.run_code_sync(item, language), candidates))

        perfects, syncs, faileds = [], [], []
        for candidate, (success, stdout) in zip(candidates, results):
            if not success:
                faileds.append(candidate)
            elif gt_success and stdout == gt_stdout:
                perfects.append(candidate)
            else:
                syncs.append(candidate)
        return perfects, syncs, faileds


PLACEHOLDER = "[MISSING BLOCK PUNISHMENT]"


class MaskProcessor:
    """Build the global and diff-masked token views of one preference pair.

    The global view keeps the complete response and feeds standard DPO.  The
    masked view inserts :data:`PLACEHOLDER` opposite every one-sided diff block
    and supervises only differing tokens (plus placeholder tokens), feeding
    H-DPO.  Both views therefore describe the same pair and are optimized
    together in a single batch.
    """

    def __init__(
        self,
        tokenizer,
        max_length: int,
        context_k: int = 0,
        use_diff_mask: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.context_k = context_k
        self.use_diff_mask = use_diff_mask

    def build_diff_plan(self, chosen_code: str, rejected_code: str) -> dict:
        """Return diff spans and placeholder insertion offsets for both sides."""
        chosen_lines = chosen_code.splitlines(keepends=True)
        rejected_lines = rejected_code.splitlines(keepends=True)
        chosen_offsets = self._line_offsets(chosen_lines)
        rejected_offsets = self._line_offsets(rejected_lines)
        matcher = difflib.SequenceMatcher(None, chosen_lines, rejected_lines)

        plan = {
            "chosen_ranges": [],
            "rejected_ranges": [],
            "chosen_inserts": [],
            "rejected_inserts": [],
        }
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            if tag in {"replace", "delete"}:
                span = self._span(chosen_offsets, i1, i2)
                if span:
                    plan["chosen_ranges"].append(span)
            if tag in {"replace", "insert"}:
                span = self._span(rejected_offsets, j1, j2)
                if span:
                    plan["rejected_ranges"].append(span)
            # Lines exist only in the chosen response: the rejected side gets
            # a placeholder at the matching line boundary (and vice versa).
            if tag == "delete":
                plan["rejected_inserts"].append(
                    self._boundary(rejected_offsets, j1, len(rejected_code))
                )
            elif tag == "insert":
                plan["chosen_inserts"].append(
                    self._boundary(chosen_offsets, i1, len(chosen_code))
                )
        return plan

    def get_dual_diff_ranges(
        self, chosen_code: str, rejected_code: str
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        plan = self.build_diff_plan(chosen_code, rejected_code)
        return plan["chosen_ranges"], plan["rejected_ranges"]

    @staticmethod
    def _line_offsets(lines: list[str]) -> list[tuple[int, int]]:
        offsets = []
        position = 0
        for line in lines:
            offsets.append((position, position + len(line)))
            position += len(line)
        return offsets

    @staticmethod
    def _span(
        offsets: list[tuple[int, int]], start: int, end: int
    ) -> Optional[tuple[int, int]]:
        if start >= end or start >= len(offsets):
            return None
        return offsets[start][0], offsets[min(end, len(offsets)) - 1][1]

    @staticmethod
    def _boundary(offsets: list[tuple[int, int]], index: int, length: int) -> int:
        if index < len(offsets):
            return offsets[index][0]
        return length

    @staticmethod
    def _augment_code(code: str, insert_offsets: list[int]) -> tuple[str, list[tuple[int, int]]]:
        """Insert placeholders into ``code`` and return their character spans."""
        positions = sorted({pos for pos in insert_offsets if 0 <= pos <= len(code)})
        if not positions:
            return code, []
        pieces: list[str] = []
        spans: list[tuple[int, int]] = []
        cursor = 0
        length = 0
        for position in positions:
            piece = code[cursor:position]
            pieces.append(piece)
            length += len(piece)
            insertion = PLACEHOLDER + "\n"
            pieces.append(insertion)
            spans.append((length, length + len(PLACEHOLDER)))
            length += len(insertion)
            cursor = position
        pieces.append(code[cursor:])
        return "".join(pieces), spans

    @staticmethod
    def _shift_ranges(
        ranges: list[tuple[int, int]], insert_offsets: list[int]
    ) -> list[tuple[int, int]]:
        positions = sorted(set(insert_offsets))
        if not positions:
            return list(ranges)
        insertion_len = len(PLACEHOLDER) + 1

        def shift(offset: int) -> int:
            return offset + insertion_len * sum(1 for pos in positions if pos <= offset)

        return [(shift(start), shift(end)) for start, end in ranges]

    def _find_code_span(self, full_text: str, code: str, prompt_chars: int):
        if not code:
            return None
        start = full_text.find(code, prompt_chars)
        if start < 0:
            start = full_text.find(code)
        if start < 0:
            # A single odd candidate should not abort an hours-long run.
            logger.warning("candidate code missing from rendered chat text; skipping pair")
            return None
        return start, start + len(code)

    def tokenize_and_mask(
        self,
        prompt_text: str,
        full_chosen: str,
        full_rejected: str,
        chosen_code: str,
        rejected_code: str,
    ):
        """Return ``{"global": (chosen, rejected), "masked": ...}`` token views.

        Each side is ``(input_ids, attention_mask, labels)``.  ``masked`` is
        ``None`` when the ablation disables the diff-mask objective.
        """
        if not full_chosen.startswith(prompt_text) or not full_rejected.startswith(prompt_text):
            raise ValueError("full response text does not start with the rendered prompt")

        chosen_global = self._encode_response(full_chosen, prompt_text)
        rejected_global = self._encode_response(full_rejected, prompt_text)
        if chosen_global is None or rejected_global is None:
            return None
        result = {"global": (chosen_global, rejected_global), "masked": None}
        if not self.use_diff_mask:
            return result

        plan = self.build_diff_plan(chosen_code, rejected_code)
        chosen_masked = self._encode_masked_side(
            prompt_text,
            full_chosen,
            chosen_code,
            plan["chosen_ranges"],
            plan["chosen_inserts"],
        )
        rejected_masked = self._encode_masked_side(
            prompt_text,
            full_rejected,
            rejected_code,
            plan["rejected_ranges"],
            plan["rejected_inserts"],
        )
        if chosen_masked is None or rejected_masked is None:
            return None
        result["masked"] = (chosen_masked, rejected_masked)
        return result

    def _encode_response(self, full_text: str, prompt_text: str):
        encoded = self.tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        if len(encoded.input_ids) > self.max_length:
            return None
        input_ids = torch.tensor(encoded.input_ids, dtype=torch.long)
        attention_mask = torch.tensor(encoded.attention_mask, dtype=torch.long)
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        prompt_chars = len(prompt_text)
        for index, (start, end) in enumerate(encoded.offset_mapping):
            if start == 0 and end == 0:
                continue
            if start >= prompt_chars:
                labels[index] = input_ids[index]
        if not torch.any(labels != IGNORE_INDEX):
            return None
        return input_ids, attention_mask, labels

    def _encode_masked_side(
        self,
        prompt_text: str,
        full_text: str,
        code: str,
        diff_ranges: list[tuple[int, int]],
        insert_offsets: list[int],
    ):
        code_span = self._find_code_span(full_text, code, len(prompt_text))
        if code_span is None:
            return None
        code_start, code_end = code_span
        augmented_code, placeholder_spans = self._augment_code(code, insert_offsets)
        augmented_text = full_text[:code_start] + augmented_code + full_text[code_end:]
        encoded = self.tokenizer(
            augmented_text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        if len(encoded.input_ids) > self.max_length:
            return None
        focus = self._shift_ranges(diff_ranges, insert_offsets) + placeholder_spans
        if not focus:
            return None
        return self._mask_encoding(
            encoded,
            (code_start, code_start + len(augmented_code)),
            focus,
        )

    def _mask_encoding(self, encoded, code_span, focus_ranges):
        input_ids = torch.tensor(encoded.input_ids, dtype=torch.long)
        attention_mask = torch.tensor(encoded.attention_mask, dtype=torch.long)
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        offsets = encoded.offset_mapping
        code_start, code_end = code_span

        code_tokens = []
        focus = set()
        for index, (start, end) in enumerate(offsets):
            if (start == 0 and end == 0) or end <= code_start or start >= code_end:
                continue
            code_tokens.append(index)
            for focus_start, focus_end in focus_ranges:
                if max(start, code_start + focus_start) < min(
                    end, code_start + focus_end
                ):
                    focus.add(index)
                    break

        if not focus:
            return None
        if self.context_k > 0:
            position = {token_index: pos for pos, token_index in enumerate(code_tokens)}
            expanded = set(focus)
            for token_index in focus:
                pos = position[token_index]
                lo = max(0, pos - self.context_k)
                hi = min(len(code_tokens) - 1, pos + self.context_k)
                expanded.update(code_tokens[lo : hi + 1])
            focus = expanded

        for index in focus:
            labels[index] = input_ids[index]
        return input_ids, attention_mask, labels


def _sequence_logps(model, input_ids, attention_mask, labels, length_norm: bool):
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_labels = labels[:, 1:]
    safe_labels = shift_labels.clone()
    safe_labels[safe_labels == IGNORE_INDEX] = 0
    token_logps = torch.gather(
        logits[:, :-1, :].log_softmax(-1),
        2,
        safe_labels.unsqueeze(2),
    ).squeeze(2)

    valid = (shift_labels != IGNORE_INDEX).float()
    if length_norm:
        denominator = valid.sum(-1).clamp(min=1.0)
        return (token_logps * valid).sum(-1) / denominator
    return (token_logps * valid).sum(-1)


def _dpo_from_logps(policy_logps, ref_logps, beta: float):
    if policy_logps.shape[0] % 2:
        raise ValueError("DPO batch must contain chosen/rejected pairs")
    chosen_policy = policy_logps[::2]
    rejected_policy = policy_logps[1::2]
    chosen_ref = ref_logps[::2]
    rejected_ref = ref_logps[1::2]

    chosen_rewards = beta * (chosen_policy - chosen_ref)
    rejected_rewards = beta * (rejected_policy - rejected_ref)
    margins = chosen_rewards - rejected_rewards
    loss = -F.logsigmoid(margins).mean()
    metrics = {
        "chosen": chosen_rewards.mean().item(),
        "rejected": rejected_rewards.mean().item(),
        "accuracies": (chosen_rewards > rejected_rewards).float().mean().item(),
        "margins": margins.mean().item(),
        "logps_chosen": chosen_policy.mean().item(),
        "logps_rejected": rejected_policy.mean().item(),
    }
    return loss, metrics


def compute_dpo_loss(
    model,
    ref_model,
    batch,
    beta: float = 0.1,
    length_norm: bool = False,
):
    """Compute ``L_DPO + L_H-DPO`` over one shared forward pass.

    Rows ``[:num_global]`` are the complete-response views (chosen/rejected
    adjacent); rows after that are placeholder-augmented diff-masked views.
    """
    policy_logps = _sequence_logps(
        model,
        batch["input_ids"],
        batch["attention_mask"],
        batch["labels"],
        length_norm,
    )
    with torch.no_grad():
        ref_logps = _sequence_logps(
            ref_model,
            batch["input_ids"],
            batch["attention_mask"],
            batch["labels"],
            length_norm,
        )

    num_global = int(batch.get("num_global", policy_logps.shape[0]))
    if num_global % 2:
        raise ValueError("global DPO rows must contain chosen/rejected pairs")
    if (policy_logps.shape[0] - num_global) % 2:
        raise ValueError("masked H-DPO rows must contain chosen/rejected pairs")

    global_loss, global_metrics = _dpo_from_logps(
        policy_logps[:num_global], ref_logps[:num_global], beta
    )
    loss = global_loss
    metrics = {
        "loss/global_dpo": float(global_loss.detach()),
        "rewards/chosen": global_metrics["chosen"],
        "rewards/rejected": global_metrics["rejected"],
        "rewards/accuracies": global_metrics["accuracies"],
        "rewards/margins": global_metrics["margins"],
        "logps/chosen": global_metrics["logps_chosen"],
        "logps/rejected": global_metrics["logps_rejected"],
    }

    if num_global < policy_logps.shape[0]:
        masked_loss, masked_metrics = _dpo_from_logps(
            policy_logps[num_global:], ref_logps[num_global:], beta
        )
        loss = loss + masked_loss
        metrics.update(
            {
                "loss/h_dpo": float(masked_loss.detach()),
                "h_dpo/accuracies": masked_metrics["accuracies"],
                "h_dpo/margins": masked_metrics["margins"],
                "h_dpo/logps_chosen": masked_metrics["logps_chosen"],
                "h_dpo/logps_rejected": masked_metrics["logps_rejected"],
            }
        )
    metrics["loss/total"] = float(loss.detach())
    return loss, metrics


def sample_with_cap(items: list[str], cap: int) -> list[str]:
    unique = list(dict.fromkeys(item for item in items if item))
    if cap > 0 and len(unique) > cap:
        return random.sample(unique, cap)
    return unique


def build_perfect_pool(
    gt_code: str,
    perfects: list[str],
    cap: int,
    include_gt: bool = True,
) -> list[str]:
    """Keep the ground-truth anchor, then cap model-generated Correct samples."""
    generated = [item for item in dict.fromkeys(perfects) if item and item != gt_code]
    if not include_gt:
        return sample_with_cap(generated, cap)
    if not gt_code:
        return sample_with_cap(generated, cap)
    remaining = max(0, cap - 1) if cap > 0 else 0
    if cap > 0 and len(generated) > remaining:
        generated = random.sample(generated, remaining)
    return [gt_code, *generated]


def build_pairs(
    perfect: list[str],
    sync: list[str],
    failed: list[str],
    max_pairs: int,
) -> list[tuple[str, str]]:
    pairs = []
    if perfect and sync:
        pairs.extend(itertools.product(perfect, sync))
    if sync and failed:
        pairs.extend(itertools.product(sync, failed))
    if not sync and perfect and failed:
        pairs.extend(itertools.product(perfect, failed))
    random.shuffle(pairs)
    return pairs[:max_pairs]


def build_binary_pairs(
    correct: list[str],
    negative: list[str],
    max_pairs: int,
) -> list[tuple[str, str]]:
    """Binary-DPO ablation: Correct vs. (Flawed union Error)."""
    pairs = list(itertools.product(correct, negative))
    random.shuffle(pairs)
    return pairs[:max_pairs]


def save_model(model, tokenizer, accelerator: Accelerator, output_dir: str) -> None:
    accelerator.wait_for_everyone()
    unwrapped = accelerator.unwrap_model(model)
    if accelerator.is_main_process:
        logger.info("saving final model to %s", output_dir)
        state_dict = accelerator.get_state_dict(model)
        state_dict = {key: value.detach().to("cpu") for key, value in state_dict.items()}
        unwrapped.save_pretrained(
            output_dir,
            state_dict=state_dict,
            safe_serialization=True,
            max_shard_size="10GB",
        )
        tokenizer.save_pretrained(output_dir)


def iter_instructions(dataset) -> list[str]:
    """Read instructions from either our nested rows or a flat JSONL table."""
    columns = set(dataset.column_names)
    if "instruction" in columns:
        return [str(value or "") for value in dataset["instruction"]]
    if "data" in columns:
        return [str(row.get("instruction", "") or "") for row in dataset["data"]]
    raise SystemExit(
        "training rows need either an `instruction` column or a nested `data` "
        f"column; found columns: {sorted(columns)}"
    )


def collate_training_rows(batch):
    """Transpose rows into column lists without tensorizing string fields.

    Score rows carry nullable diagnostics such as ``loss=None``, which the
    default collate rejects, and prompt text must stay a Python string for the
    generation loop.  Only the mined token pairs are turned into tensors later.
    """
    if "data" in batch[0]:
        rows = [dict(item["data"]) for item in batch]
    else:
        rows = [dict(item) for item in batch]
    keys = list(rows[0].keys())
    return {"data": {key: [row.get(key) for row in rows] for key in keys}}


def collate_token_pairs(pairs, pad_token_id: int):
    """Pad global and masked views into one row-batched dictionary.

    Chosen/rejected rows stay adjacent.  Global rows come first and masked rows
    follow, so :func:`compute_dpo_loss` can split the two objectives exactly.
    """
    global_rows = []
    masked_rows = []
    for pair in pairs:
        global_rows.extend(pair["global"])
        if pair.get("masked") is not None:
            masked_rows.extend(pair["masked"])
    rows = global_rows + masked_rows
    if not rows:
        raise ValueError("cannot collate an empty token-pair list")

    max_len = max(row[0].numel() for row in rows)

    def stack(index: int, pad_value: int):
        return torch.stack(
            [
                F.pad(row[index], (0, max_len - row[index].numel()), value=pad_value)
                for row in rows
            ]
        )

    return {
        "input_ids": stack(0, pad_token_id),
        "attention_mask": stack(1, 0),
        "labels": stack(2, IGNORE_INDEX),
        "num_global": len(global_rows),
    }


def check_toolchain(dataset) -> None:
    """Fail fast when the execution sandbox cannot compile a target language."""
    targets = set()
    for instruction in iter_instructions(dataset):
        _, target = parse_translation_direction(instruction)
        targets.add(target)

    required = {"python": [], "cpp": ["g++"], "java": ["javac", "java"]}
    missing = []
    for target in sorted(targets):
        for tool in required.get(target, []):
            if shutil.which(tool) is None:
                missing.append(f"{tool} (needed for {target})")
    if missing:
        raise SystemExit(
            "missing execution toolchain: " + ", ".join(sorted(set(missing)))
        )


def main() -> None:
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        log_with="tensorboard",
        project_dir=args.output_dir,
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(minutes=180))],
    )
    if accelerator.is_main_process:
        accelerator.init_trackers(project_name="ours-hdpo", config=vars(args))
        logger.info("output: %s", args.output_dir)

    dtype_map = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if args.torch_dtype not in dtype_map:
        raise SystemExit(f"unsupported torch_dtype: {args.torch_dtype}")
    model_dtype = dtype_map[args.torch_dtype]

    model = AutoModelForCausalLM.from_pretrained(
        args.sft_model_path,
        torch_dtype=model_dtype,
        trust_remote_code=True,
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False

    ref_model = AutoModelForCausalLM.from_pretrained(
        args.sft_model_path,
        torch_dtype=model_dtype,
        trust_remote_code=True,
    )
    ref_model.config.use_cache = False
    ref_model.eval()
    ref_model.requires_grad_(False)
    ref_model = ref_model.to(accelerator.device)

    tokenizer = AutoTokenizer.from_pretrained(
        args.sft_model_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if not getattr(tokenizer, "is_fast", False):
        raise SystemExit(
            "a fast tokenizer is required for character offsets; install `tokenizers` "
            "or use a checkpoint that ships tokenizer.json"
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("json", data_files=args.data_path, split="train")
    check_toolchain(dataset)

    # The shared DeepSpeed config declares no optimizer section, so Accelerate
    # needs a real torch optimizer rather than a DummyOptim placeholder.
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.per_device_train_batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_training_rows,
    )
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    executor = CodeExecutor(
        args.execution_timeout,
        args.compile_timeout,
        args.memory_limit_mb,
    )
    masker = MaskProcessor(
        tokenizer,
        args.max_length,
        context_k=args.context_k,
        use_diff_mask=args.use_diff_mask,
    )
    rollout_dir = Path(args.output_dir) / "rollouts"
    if args.save_rollouts:
        rollout_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    micro_step = 0
    model.train()
    for epoch in range(int(args.num_train_epochs)):
        rollout_handle = None
        if args.save_rollouts:
            rollout_file = (
                rollout_dir / f"epoch-{epoch}_rank{accelerator.process_index}.jsonl"
            )
            rollout_handle = open(rollout_file, "w", encoding="utf-8")

        progress = tqdm(dataloader, disable=not accelerator.is_local_main_process)
        try:
            for batch_data in progress:
                micro_step += 1
                if "data" in batch_data:
                    data_source = batch_data["data"]
                else:
                    data_source = batch_data
                instructions = data_source["instruction"]
                inputs = data_source["input"]
                gt_outputs = data_source["gt_code"]

                token_pairs = []
                mined_count = 0
                group_totals = {"perfect": 0, "sync": 0, "failed": 0}
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                accelerator.unwrap_model(model).eval()

                for instruction, input_text, gt_raw in zip(
                    instructions, inputs, gt_outputs
                ):
                    instruction = str(instruction or "")
                    input_text = str(input_text or "")
                    gt_code = extract_code(str(gt_raw or ""))
                    language = executor.detect_language(instruction, gt_code)
                    prompt_text = render_prompt(
                        tokenizer,
                        instruction,
                        input_text,
                        system_prompt=None,
                        prompt_mode="chat",
                    )
                    encoded_prompt = tokenizer(
                        prompt_text,
                        add_special_tokens=False,
                        return_tensors="pt",
                    ).to(accelerator.device)

                    with torch.inference_mode():
                        generated = accelerator.unwrap_model(model).generate(
                            **encoded_prompt,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=True,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            num_return_sequences=args.num_generations,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                            use_cache=True,
                        )
                    response_ids = generated[:, encoded_prompt.input_ids.shape[1] :]
                    decoded = tokenizer.batch_decode(
                        response_ids, skip_special_tokens=True
                    )
                    candidates = list(
                        dict.fromkeys(extract_code(text) for text in decoded if extract_code(text))
                    )
                    del generated, response_ids, encoded_prompt
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    perfects, syncs, faileds = executor.batch_evaluate(
                        gt_code,
                        candidates,
                        language,
                        workers=args.execution_workers,
                    )
                    group_totals["perfect"] += len(perfects)
                    group_totals["sync"] += len(syncs)
                    group_totals["failed"] += len(faileds)

                    if rollout_handle is not None and candidates:
                        debug_item = {
                            "micro_step": micro_step,
                            "global_step": global_step,
                            "epoch": epoch,
                            "instruction": instruction,
                            "input": input_text,
                            "language": language,
                            "gt_code": gt_code,
                            "candidates": candidates,
                            "perfect_count": len(perfects),
                            "sync_count": len(syncs),
                            "failed_count": len(faileds),
                            "perfect_samples": perfects[:1],
                            "sync_samples": syncs[:3],
                            "failed_samples": faileds[:3],
                        }
                        rollout_handle.write(
                            json.dumps(debug_item, ensure_ascii=False) + "\n"
                        )
                        rollout_handle.flush()

                    perfect_pool = build_perfect_pool(
                        gt_code,
                        perfects,
                        args.max_perfect,
                        include_gt=args.include_gt,
                    )
                    sync_pool = sample_with_cap(syncs, args.max_sync)
                    failed_pool = sample_with_cap(faileds, args.max_failed)
                    if args.use_hierarchical_pairs:
                        pairs = build_pairs(
                            perfect_pool,
                            sync_pool,
                            failed_pool,
                            args.max_pairs,
                        )
                    else:
                        pairs = build_binary_pairs(
                            perfect_pool,
                            sync_pool + failed_pool,
                            args.max_pairs,
                        )

                    for chosen, rejected in pairs:
                        if chosen == rejected:
                            continue
                        _, full_chosen = build_texts(
                            tokenizer,
                            instruction,
                            input_text,
                            output=chosen,
                            system_prompt=None,
                            prompt_mode="chat",
                        )
                        _, full_rejected = build_texts(
                            tokenizer,
                            instruction,
                            input_text,
                            output=rejected,
                            system_prompt=None,
                            prompt_mode="chat",
                        )
                        encoded_pair = masker.tokenize_and_mask(
                            prompt_text,
                            full_chosen,
                            full_rejected,
                            chosen,
                            rejected,
                        )
                        if encoded_pair is None:
                            continue
                        token_pairs.append(encoded_pair)
                        mined_count += 1

                accelerator.unwrap_model(model).train()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

                if mined_count > 0:
                    batch = collate_token_pairs(
                        token_pairs, tokenizer.pad_token_id
                    )
                    batch = {
                        key: value.to(accelerator.device) if torch.is_tensor(value) else value
                        for key, value in batch.items()
                    }
                    with accelerator.accumulate(model):
                        loss, metrics = compute_dpo_loss(
                            model,
                            ref_model,
                            batch,
                            beta=args.beta,
                            length_norm=args.mask_length_norm,
                        )
                        accelerator.backward(loss)
                        optimizer.step()
                        optimizer.zero_grad()
                else:
                    # Keep optimizer steps in sync when a batch yields no
                    # preference pairs.
                    warmup_input = tokenizer(
                        instructions[0],
                        return_tensors="pt",
                        add_special_tokens=False,
                    ).input_ids.to(accelerator.device)
                    warmup_input = warmup_input[:, : min(10, warmup_input.shape[1])]
                    if warmup_input.shape[1] == 0:
                        warmup_input = torch.tensor(
                            [[tokenizer.eos_token_id]], device=accelerator.device
                        )
                    with accelerator.accumulate(model):
                        warmup_loss = model(input_ids=warmup_input).logits.mean() * 0.0
                        accelerator.backward(warmup_loss)
                        optimizer.step()
                        optimizer.zero_grad()
                    loss = torch.tensor(0.0)
                    metrics = {"rewards/accuracies": 0.0}

                if not accelerator.sync_gradients:
                    continue

                global_step += 1
                if global_step % args.logging_steps == 0:
                    logger.info(
                        "step=%d loss=%.4f pairs=%d P/S/F=%d/%d/%d",
                        global_step,
                        float(loss.detach()),
                        mined_count,
                        group_totals["perfect"],
                        group_totals["sync"],
                        group_totals["failed"],
                    )
                    accelerator.log(
                        {
                            "train/loss": float(loss.detach()),
                            "train/pairs": mined_count,
                            "train/perfect": group_totals["perfect"],
                            "train/sync": group_totals["sync"],
                            "train/failed": group_totals["failed"],
                            **metrics,
                        },
                        step=global_step,
                    )

                if args.save_steps > 0 and global_step > 0 and global_step % args.save_steps == 0:
                    accelerator.wait_for_everyone()
                    checkpoint_dir = os.path.join(
                        args.output_dir, f"checkpoint-{global_step}"
                    )
                    accelerator.save_state(checkpoint_dir)
                    if accelerator.is_main_process:
                        tokenizer.save_pretrained(checkpoint_dir)
                        logger.info("saved checkpoint %s", checkpoint_dir)
        finally:
            if rollout_handle is not None:
                rollout_handle.close()
                rollout_handle = None

    save_model(model, tokenizer, accelerator, args.output_dir)
    accelerator.end_training()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
