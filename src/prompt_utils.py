"""Prompt rendering and label masking for supervised fine-tuning.

Every instruct model ships its own chat template (``tokenizer.chat_template``)
that encodes the exact role markers, default system prompt and end-of-turn
tokens it was trained with.  Rendering through
``tokenizer.apply_chat_template`` keeps SFT data identical to that format, which
is why this module no longer keeps hand written prompt strings around.
"""

IGNORE_INDEX = -100

# When a sample has to be truncated we still keep this many target tokens so
# that the loss is never computed over an all-ignored sequence.
MIN_TARGET_TOKENS = 128


def build_messages(instruction, input_text="", system_prompt=None):
    """Build the chat messages used by both SFT and the preference stages."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    user = instruction if not input_text else f"{instruction}\n{input_text}"
    messages.append({"role": "user", "content": user})
    return messages


def render_prompt(tokenizer, instruction, input_text="", system_prompt=None, prompt_mode="chat"):
    """Render an inference prompt with the checkpoint's own chat template."""
    if prompt_mode == "chat" and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            build_messages(instruction, input_text, system_prompt),
            tokenize=False,
            add_generation_prompt=True,
        )
    return _plain_texts(tokenizer, instruction, input_text, None, system_prompt)[0]


def _chat_texts(tokenizer, instruction, input_text, output, system_prompt):
    messages = build_messages(instruction, input_text, system_prompt)

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if output is None:
        return prompt, None

    messages.append({"role": "assistant", "content": output})
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    eos = tokenizer.eos_token or ""
    if eos and not full.rstrip().endswith(eos.strip()):
        full += eos
    return prompt, full


def _plain_texts(tokenizer, instruction, input_text, output, system_prompt):
    """Fallback for checkpoints without a chat template."""
    body = instruction if not input_text else f"{instruction}\n{input_text}"
    if system_prompt:
        body = f"{system_prompt}\n\n{body}"
    prompt = f"### Instruction:\n{body}\n### Response:"
    if output is None:
        return prompt, None
    return prompt, f"{prompt}\n{output}{tokenizer.eos_token or ''}"


def build_texts(tokenizer, instruction, input_text="", output=None, system_prompt=None, prompt_mode="chat"):
    """Return ``(prompt_text, full_text)``; ``full_text`` is None without a target."""
    if prompt_mode == "chat" and getattr(tokenizer, "chat_template", None):
        return _chat_texts(tokenizer, instruction, input_text, output, system_prompt)
    return _plain_texts(tokenizer, instruction, input_text, output, system_prompt)


def encode_example(
    tokenizer,
    instruction,
    input_text="",
    output="",
    max_length=4096,
    system_prompt=None,
    prompt_mode="chat",
):
    """Tokenize one example and mask everything before the response.

    When ``prompt + response`` exceeds ``max_length`` the prompt is shortened
    first (it keeps its head) and at least ``MIN_TARGET_TOKENS`` response tokens
    are preserved, so a truncated example still contributes a usable loss.
    """
    prompt_text, full_text = build_texts(
        tokenizer, instruction, input_text, output, system_prompt, prompt_mode
    )
    try:
        encoded = tokenizer(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = encoded.get("offset_mapping")
    except (TypeError, ValueError, NotImplementedError):
        offsets = None
        encoded = tokenizer(full_text, add_special_tokens=False)

    full_ids = list(encoded["input_ids"])

    # Find the first token that reaches into the response.  Offsets keep the
    # boundary exact even when tokenising the prompt alone would merge a
    # different number of tokens.
    if offsets is not None:
        prompt_chars = len(prompt_text)
        prompt_len = len(full_ids)
        for index, (start, end) in enumerate(offsets):
            if not (start == 0 and end == 0) and end > prompt_chars:
                prompt_len = index
                break
    else:
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        prompt_len = min(len(prompt_ids), len(full_ids))

    target_len = len(full_ids) - prompt_len
    if len(full_ids) > max_length:
        keep_target = min(
            target_len,
            max_length,
            max(MIN_TARGET_TOKENS, max_length // 4),
        )
        keep_prompt = max(0, max_length - keep_target)
        full_ids = full_ids[:keep_prompt] + full_ids[prompt_len:prompt_len + keep_target]
        prompt_len = keep_prompt

    labels = [IGNORE_INDEX] * prompt_len + full_ids[prompt_len:]
    return {"input_ids": full_ids, "labels": labels}


def make_tokenize_fn(tokenizer, max_length, system_prompt=None, prompt_mode="chat"):
    """Build the ``dataset.map`` callback used for batched tokenisation."""

    def tokenize_fn(examples):
        instructions = examples["instruction"]
        inputs = examples["input"] if "input" in examples else [""] * len(instructions)
        outputs = examples["output"]

        input_ids, labels = [], []
        for instruction, input_text, output in zip(instructions, inputs, outputs):
            encoded = encode_example(
                tokenizer,
                instruction=instruction,
                input_text=input_text or "",
                output=output or "",
                max_length=max_length,
                system_prompt=system_prompt,
                prompt_mode=prompt_mode,
            )
            input_ids.append(encoded["input_ids"])
            labels.append(encoded["labels"])
        return {"input_ids": input_ids, "labels": labels}

    return tokenize_fn
