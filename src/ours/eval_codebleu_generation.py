"""Score SFT generations with CodeBLEU for difficulty-aware sampling.

Each rank evaluates a contiguous data shard on one GPU and writes
``temp_rank_<rank>.jsonl``.  ``merge_final_results.py`` then merges the shards.
Prompts are rendered with the tokenizer's chat template, matching SFT and DPO
training instead of relying on a model-specific string prefix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ours_common import (
    REPO_ROOT,
    build_texts,
    codebleu_language,
    extract_code,
    parse_translation_direction,
    render_prompt,
)

MATCH_BASED_DIR = REPO_ROOT / "evaluation" / "evaluator" / "match_based"
IGNORE_INDEX = -100


def _load_codebleu_modules():
    if str(MATCH_BASED_DIR) not in sys.path:
        sys.path.insert(0, str(MATCH_BASED_DIR))
    try:
        from CodeBLEU import bleu, syntax_match, weighted_ngram_match
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "CodeBLEU dependencies are missing. Install them with "
            "`python -m pip install -r src/ours/requirements-codebleu.txt`."
        ) from exc
    return bleu, syntax_match, weighted_ngram_match


def compute_local_codebleu(
    gt_code: str,
    rollout_code: str,
    target_language: str,
    modules,
) -> float:
    clean_gt = extract_code(gt_code)
    clean_rollout = extract_code(rollout_code)
    if not clean_gt:
        raise ValueError("reference code is empty")
    if not clean_rollout:
        raise ValueError("generated rollout is empty")

    keyword_language, parser_language, use_dataflow = codebleu_language(
        target_language
    )
    bleu, syntax_match, weighted_ngram_match = modules

    references = [[clean_gt]]
    hypotheses = [clean_rollout]
    tokenized_hyps = [text.split() for text in hypotheses]
    tokenized_refs = [[text.split() for text in reference] for reference in references]

    ngram_score = bleu.corpus_bleu(tokenized_refs, tokenized_hyps)

    keyword_path = MATCH_BASED_DIR / "CodeBLEU" / "keywords" / f"{keyword_language}.txt"
    if not keyword_path.is_file():
        raise ValueError(f"missing CodeBLEU keyword list: {keyword_path}")
    keywords = [
        line.strip() for line in keyword_path.read_text(encoding="utf-8").splitlines()
    ]

    def make_weights(reference_tokens):
        return {token: 1.0 if token in keywords else 0.2 for token in reference_tokens}

    weighted_refs = [
        [
            [reference_tokens, make_weights(reference_tokens)]
            for reference_tokens in reference
        ]
        for reference in tokenized_refs
    ]
    weighted_ngram_score = weighted_ngram_match.corpus_bleu(
        weighted_refs, tokenized_hyps
    )
    syntax_score = syntax_match.corpus_syntax_match(
        references, hypotheses, parser_language
    )

    if not use_dataflow:
        raise ValueError(f"data-flow matching is required for {target_language!r}")
    from CodeBLEU import dataflow_match

    dataflow_score = dataflow_match.corpus_dataflow_match(
        references, hypotheses, parser_language
    )
    # CodeBLEU component weights: alpha=0.1, beta=0.1, gamma=0.4, delta=0.4.
    weights = (0.1, 0.1, 0.4, 0.4)

    scores = (ngram_score, weighted_ngram_score, syntax_score, dataflow_score)
    return float(sum(weight * score for weight, score in zip(weights, scores)))


def calculate_loss(
    model,
    tokenizer,
    prompt_text: str,
    full_text: str,
    device: torch.device,
    max_length: int,
) -> float:
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template full text does not start with the prompt")

    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device)
    labels = input_ids.clone()
    prompt_chars = len(prompt_text)
    for index, (start, end) in enumerate(encoded.offset_mapping[0].tolist()):
        if (start == 0 and end == 0) or end <= prompt_chars:
            labels[0, index] = IGNORE_INDEX
    if torch.all(labels == IGNORE_INDEX):
        raise ValueError("no supervised tokens remain after prompt masking")

    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
    return float(outputs.loss.item())


def generate_batch(
    model,
    tokenizer,
    prompt_texts: list[str],
    device: torch.device,
    max_new_tokens: int,
) -> list[str]:
    """Greedy-decode a batch of prompts in one ``generate`` call.

    A batch of N sequences reads the model weights once per decoding step
    instead of N times, which is the dominant cost for 6.7B checkpoints.
    Left padding keeps the response slice at a fixed offset.
    """
    encoded = tokenizer(
        prompt_texts,
        add_special_tokens=False,
        return_tensors="pt",
        padding=True,
    ).to(device)
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    response_ids = generated[:, encoded.input_ids.shape[1] :]
    return [
        tokenizer.decode(row, skip_special_tokens=True).strip()
        for row in response_ids
    ]


def load_rows(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError:
            handle.seek(0)
            data = [json.loads(line) for line in handle if line.strip()]
    if not isinstance(data, list):
        raise ValueError(f"expected a JSON list or JSONL file: {path}")
    return data


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_model(model_path: str, device: torch.device, dtype_name: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if dtype_name == "auto":
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    else:
        dtype = getattr(torch, dtype_name)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            trust_remote_code=True,
        )
    return model.to(device).eval(), tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--per_category_limit",
        type=int,
        default=0,
        help="Maximum samples per translation direction; 0 evaluates the full pool.",
    )
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="Debug cap after sharding.")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Prompts decoded per generate() call; raise it to fill spare VRAM.",
    )
    parser.add_argument(
        "--compute_loss",
        type=int,
        default=0,
        help="Also run a teacher-forced loss forward per sample (slower, unused by sampling).",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "bfloat16", "float16", "float32"),
    )
    parser.add_argument("--system_prompt", default=None)
    parser.add_argument("--prompt_mode", default="chat", choices=("chat", "plain"))
    parser.add_argument("--write_text_samples", action="store_true")
    return parser.parse_args()


def _file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.world_size < 1 or not 0 <= args.rank < args.world_size:
        raise SystemExit("world_size must be positive and rank must be in [0, world_size)")

    device = resolve_device(args.device)
    print(f"[rank {args.rank}] loading model on {device}: {args.model_path}", flush=True)
    model, tokenizer = load_model(args.model_path, device, args.dtype)
    codebleu_modules = _load_codebleu_modules()

    full_data = load_rows(args.data_path)
    if args.per_category_limit > 0:
        rng = random.Random(args.sample_seed)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in full_data:
            category, _ = parse_translation_direction(item.get("instruction", ""))
            grouped.setdefault(category, []).append(item)
        subset = []
        for category in sorted(grouped):
            items = grouped[category]
            if len(items) > args.per_category_limit:
                items = rng.sample(items, args.per_category_limit)
            print(f"[subset] {category}: {len(items)}", flush=True)
            subset.extend(items)
        full_data = subset

    chunk_size = math.ceil(len(full_data) / args.world_size) if full_data else 0
    start = args.rank * chunk_size
    end = min(start + chunk_size, len(full_data))
    local_data = full_data[start:end]
    if args.limit > 0:
        local_data = local_data[: args.limit]
    print(f"[rank {args.rank}] processing {len(local_data)} samples", flush=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_path = output_dir / f"temp_rank_{args.rank}.jsonl"
    done_path = output_dir / f"temp_rank_{args.rank}.done"

    # Reuse shards only when they were produced by the same configuration;
    # otherwise a smoke pass could silently leak into a full-data pass.
    signature = {
        "model": str(Path(args.model_path).resolve()),
        "data_sha256": _file_sha256(args.data_path),
        "per_category_limit": args.per_category_limit,
        "sample_seed": args.sample_seed,
        "limit": args.limit,
        "max_new_tokens": args.max_new_tokens,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "prompt_mode": args.prompt_mode,
        "system_prompt": args.system_prompt,
        "world_size": args.world_size,
        "rank": args.rank,
    }
    meta_path = output_dir / f"temp_rank_{args.rank}.meta.json"
    previous = None
    if meta_path.exists():
        try:
            previous = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            previous = None
    if previous != signature:
        for stale in (temp_path, done_path):
            if stale.exists():
                stale.unlink()
        meta_path.write_text(json.dumps(signature, indent=2) + "\n", encoding="utf-8")
    elif done_path.exists():
        print(f"[rank {args.rank}] shard already complete", flush=True)
        return

    batch_size = max(1, args.batch_size)
    tokenizer.padding_side = "left"

    prepared_all = []
    for offset, item in enumerate(local_data):
        instruction = str(item.get("instruction", ""))
        input_text = str(item.get("input", "") or "")
        gt_code = str(item.get("output", "") or "")
        category, target_language = parse_translation_direction(instruction)
        prepared_all.append(
            {
                "sample_id": f"{category}_{start + offset}",
                "instruction": instruction,
                "input": input_text,
                "gt_code": gt_code,
                "category": category,
                "target_language": target_language,
                "prompt_only": render_prompt(
                    tokenizer,
                    instruction,
                    input_text,
                    system_prompt=args.system_prompt,
                    prompt_mode=args.prompt_mode,
                ),
            }
        )

    # Batches of similar prompt length waste less padding and, because decode
    # stops only when every sequence in the batch is done, keep one long sample
    # from holding short ones hostage.
    prompt_lengths = [
        len(ids)
        for ids in tokenizer(
            [row["prompt_only"] for row in prepared_all],
            add_special_tokens=False,
        )["input_ids"]
    ]
    order = sorted(range(len(prepared_all)), key=lambda index: prompt_lengths[index])

    progress = tqdm(
        total=len(prepared_all),
        position=args.rank,
        unit="sample",
        desc=f"rank {args.rank}",
    )

    # A long full-data pass may be interrupted; keep the complete prefix of a
    # previous shard so the rank resumes instead of rescoring everything.
    resume = 0
    if temp_path.exists():
        kept = 0
        with open(temp_path, "r", encoding="utf-8") as existing:
            for line in existing:
                if not line.endswith("\n"):
                    break
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    break
                kept += 1
        if kept:
            with open(temp_path, "r", encoding="utf-8") as existing, open(
                temp_path.with_suffix(".resume"), "w", encoding="utf-8"
            ) as rewrite:
                for index, line in enumerate(existing):
                    if index >= kept:
                        break
                    rewrite.write(line)
            temp_path.with_suffix(".resume").replace(temp_path)
            resume = kept
            progress.update(resume)
            print(
                f"[rank {args.rank}] resuming after {resume} finished samples",
                flush=True,
            )

    written = 0
    resume_batch = (resume // batch_size) * batch_size
    skip_in_batch = resume - resume_batch
    with open(temp_path, "a", encoding="utf-8") as shard:
        for batch_start in range(resume_batch, len(order), batch_size):
            batch_indexes = order[batch_start : batch_start + batch_size]
            prepared = [prepared_all[index] for index in batch_indexes]

            try:
                rollouts = generate_batch(
                    model,
                    tokenizer,
                    [row["prompt_only"] for row in prepared],
                    device,
                    args.max_new_tokens,
                )
                generation_error = None
            except Exception as exc:
                rollouts = [""] * len(prepared)
                generation_error = f"generation: {type(exc).__name__}: {exc}"

            pairs = list(zip(prepared, rollouts))
            if skip_in_batch:
                pairs = pairs[skip_in_batch:]
                skip_in_batch = 0
            for row, rollout in pairs:
                loss, loss_error = None, None
                if args.compute_loss:
                    _, full_text = build_texts(
                        tokenizer,
                        row["instruction"],
                        row["input"],
                        output=row["gt_code"],
                        system_prompt=args.system_prompt,
                        prompt_mode=args.prompt_mode,
                    )
                    try:
                        loss = calculate_loss(
                            model,
                            tokenizer,
                            row["prompt_only"],
                            full_text,
                            device,
                            args.max_length,
                        )
                    except Exception as exc:
                        loss_error = f"{type(exc).__name__}: {exc}"
                if generation_error:
                    loss_error = "; ".join(
                        part
                        for part in (loss_error, generation_error)
                        if part
                    )

                codebleu, codebleu_error = 0.0, None
                try:
                    codebleu = compute_local_codebleu(
                        row["gt_code"],
                        rollout,
                        row["target_language"],
                        codebleu_modules,
                    )
                    valid = True
                except Exception as exc:
                    valid = False
                    codebleu_error = f"{type(exc).__name__}: {exc}"

                shard.write(
                    json.dumps(
                        {
                            "category": row["category"],
                            "data": {
                                "id": row["sample_id"],
                                "loss": loss,
                                "loss_error": loss_error,
                                "p_score": 1.0 - codebleu + 0.001 if valid else None,
                                "codebleu": codebleu,
                                "codebleu_valid": valid,
                                "codebleu_error": codebleu_error,
                                "gt_code": row["gt_code"],
                                "rollout": rollout,
                                "instruction": row["instruction"],
                                "input": row["input"],
                            },
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1

                if args.write_text_samples:
                    category_dir = output_dir / row["category"]
                    category_dir.mkdir(parents=True, exist_ok=True)
                    loss_text = f"{loss:.5f}" if loss is not None else "n/a"
                    (category_dir / f"{row['sample_id']}.txt").write_text(
                        f"ID: {row['sample_id']}\nCodeBLEU: {codebleu:.5f}\n"
                        f"Loss: {loss_text}\n"
                        f"CodeBLEU valid: {valid}\nCodeBLEU error: {codebleu_error}\n"
                        + "-" * 30
                        + f"\nGT:\n{row['gt_code']}\n\nRollout:\n{rollout}",
                        encoding="utf-8",
                    )

            shard.flush()
            progress.update(len(batch_indexes))

    progress.close()
    done_path.write_text("ok\n", encoding="utf-8")
    print(f"[rank {args.rank}] wrote {written} rows to {temp_path}", flush=True)


if __name__ == "__main__":
    main()
