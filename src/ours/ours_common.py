"""Shared prompt, code and language helpers for the Ours pipeline."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.prompt_utils import (  # noqa: E402
    IGNORE_INDEX,
    build_messages,
    build_texts,
    render_prompt,
)

LANGUAGE_ALIASES = {
    "c++": "cpp",
    "cpp": "cpp",
    "c": "c",
    "c#": "c_sharp",
    "csharp": "c_sharp",
    "c_sharp": "c_sharp",
    "python": "python",
    "py": "python",
    "java": "java",
    "go": "go",
    "php": "php",
    "javascript": "javascript",
    "js": "javascript",
    "ruby": "ruby",
}

CODEBLEU_LANGS = {
    "python",
    "java",
    "cpp",
    "c_sharp",
    "go",
    "php",
    "javascript",
    "ruby",
}


def normalize_language(name: str) -> str:
    key = (name or "").strip().lower()
    return LANGUAGE_ALIASES.get(key, key)


def parse_translation_direction(instruction: str) -> tuple[str, str]:
    """Return ``(source2target, target_language)`` for an XLCoST instruction."""
    match = re.search(
        r"\bfrom\s+([a-z0-9+#]+)\s+to\s+([a-z0-9+#]+)",
        (instruction or "").lower(),
    )
    if not match:
        return "unknown", "python"
    source = normalize_language(match.group(1))
    target = normalize_language(match.group(2))
    return f"{source}2{target}", target


def codebleu_language(target_language: str) -> tuple[str, str, bool]:
    """Return ``(keyword_language, parser_language, use_dataflow)``."""
    target = normalize_language(target_language)
    if target not in CODEBLEU_LANGS:
        raise ValueError(f"unsupported CodeBLEU target language: {target_language!r}")
    return target, target, True


def extract_code(text: str) -> str:
    """Return the first fenced code block, or the cleaned text when unfenced."""
    if not text:
        return ""
    match = re.search(
        r"```(?:[a-zA-Z0-9_+#.\-]*)[ \t]*\r?\n?(.*?)```",
        text,
        flags=re.DOTALL,
    )
    if match:
        return match.group(1).strip()
    cleaned = re.sub(
        r"^\s*```(?:[a-zA-Z0-9_+#.\-]*)[ \t]*\r?\n?",
        "",
        text,
        count=1,
    )
    return cleaned.replace("```", "").strip()


__all__ = [
    "IGNORE_INDEX",
    "REPO_ROOT",
    "build_messages",
    "build_texts",
    "render_prompt",
    "normalize_language",
    "parse_translation_direction",
    "codebleu_language",
    "extract_code",
]
