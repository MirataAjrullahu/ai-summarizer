"""Prompt templates for each summary length."""

from __future__ import annotations

LENGTHS = ("short", "medium", "detailed")

LENGTH_RULES = {
    "short": "Write 3 to 5 bullet points. Only the most important ideas. One sentence per bullet.",
    "medium": "Write 6 to 10 bullet points covering the main ideas and key supporting details.",
    "detailed": (
        "Write a thorough summary of 12 to 20 bullet points. Group related points under short "
        "'### ' subheadings, and use indented sub-bullets ('  - ') for supporting details, "
        "numbers, names and examples."
    ),
}

SYSTEM_PROMPT = (
    "You are a precise summarization assistant. You summarize only what the text says: "
    "no outside facts, no opinions, no invented details. Output GitHub-flavored Markdown "
    "bullet points starting with '- '. Do not add a title, preamble or closing remark."
)

CHUNK_SYSTEM_PROMPT = (
    "You extract the key points from one part of a longer text. Output concise Markdown "
    "bullet points starting with '- '. Keep concrete facts, names and numbers. No preamble."
)


def summary_prompt(text: str, length: str) -> str:
    if length not in LENGTH_RULES:
        raise ValueError(f"length must be one of {LENGTHS}, got {length!r}")
    return f"{LENGTH_RULES[length]}\n\nText to summarize:\n\"\"\"\n{text}\n\"\"\""


def chunk_prompt(chunk: str, index: int, total: int) -> str:
    return f"This is part {index} of {total} of a longer text. List its key points.\n\n\"\"\"\n{chunk}\n\"\"\""


def combine_prompt(notes: str, length: str) -> str:
    return (
        f"Below are key-point notes taken from consecutive parts of one text. "
        f"Merge them into a single summary of the whole text, removing repetition.\n"
        f"{LENGTH_RULES[length]}\n\nNotes:\n\"\"\"\n{notes}\n\"\"\""
    )
