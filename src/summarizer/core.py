"""Summarization logic: single pass for short texts, map-reduce for long ones."""

from __future__ import annotations

from typing import Callable, Protocol

from . import prompts

CHUNK_CHARS = 12_000
MAX_CHUNKS = 8  

MAX_TOKENS = {"short": 1500, "medium": 2500, "detailed": 4000} 


class Completer(Protocol):
    model: str

    def complete(self, system: str, user: str, max_tokens: int = ..., temperature: float = ...) -> str: ...


def split_into_chunks(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Split on paragraph boundaries into chunks of at most ~size characters."""
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    current = ""
    for para in text.split("\n"):
        
        while len(para) > size:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(para[:size])
            para = para[size:]
        if len(current) + len(para) + 1 > size:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n{para}" if current else para
    if current.strip():
        chunks.append(current)
    return chunks


def summarize(
    text: str,
    length: str,
    client: Completer,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[str, bool]:
    """Summarize text. Returns (markdown bullets, truncated?)."""
    if length not in prompts.LENGTHS:
        raise ValueError(f"length must be one of {prompts.LENGTHS}")
    say = on_progress or (lambda _msg: None)

    chunks = split_into_chunks(text)
    truncated = len(chunks) > MAX_CHUNKS
    chunks = chunks[:MAX_CHUNKS]

    if len(chunks) == 1:
        say("Summarizing...")
        out = client.complete(prompts.SYSTEM_PROMPT, prompts.summary_prompt(chunks[0], length), MAX_TOKENS[length])
        return clean_bullets(out), truncated

    notes = []
    for i, chunk in enumerate(chunks, start=1):
        say(f"Reading part {i}/{len(chunks)}...")
        notes.append(client.complete(prompts.CHUNK_SYSTEM_PROMPT, prompts.chunk_prompt(chunk, i, len(chunks)), 600))

    say("Combining parts into the final summary...")
    out = client.complete(prompts.SYSTEM_PROMPT, prompts.combine_prompt("\n".join(notes), length), MAX_TOKENS[length])
    return clean_bullets(out), truncated


def clean_bullets(text: str) -> str:
    """Normalize the model's output to consistent '- ' Markdown bullets."""
    lines = []
    for line in text.strip().splitlines():
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        if stripped.startswith(("* ", "• ", "+ ")):
            stripped = "- " + stripped[2:]
        lines.append(indent + stripped)
    return "\n".join(lines).strip()
