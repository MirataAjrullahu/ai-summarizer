"""Build and save the Markdown summary file."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

DEFAULT_DIR = Path("summaries")


def slugify(value: str, max_len: int = 60) -> str:
    value = re.sub(r"[^\w\s-]", "", value.lower())
    value = re.sub(r"[\s_-]+", "-", value).strip("-")
    return value[:max_len].rstrip("-") or "summary"


def render(title: str, source: str, length: str, model: str, bullets: str, truncated: bool = False) -> str:
    created = datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [
        f"# Summary: {title}",
        "",
        f"- **Source:** {source}",
        f"- **Length:** {length}",
        f"- **Model:** {model}",
        f"- **Created:** {created}",
        "",
    ]
    if truncated:
        parts += ["> Note: the source was very long, so only the first part was summarized.", ""]
    parts += ["## Key points", "", bullets, ""]
    return "\n".join(parts)


def default_path(title: str, length: str, out_dir: Path = DEFAULT_DIR) -> Path:
    return out_dir / f"{slugify(title)}-{length}.md"


def save(content: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
