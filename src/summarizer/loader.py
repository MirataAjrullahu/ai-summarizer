"""Load source text from a local file or a URL."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

USER_AGENT = "Mozilla/5.0 (compatible; ai-summarizer/0.1; +https://github.com/)"
REQUEST_TIMEOUT = 20  


_NOISE_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "iframe"]


class LoadError(Exception):
    """Raised when the source cannot be read."""


@dataclass
class Document:
    text: str
    title: str
    source: str


def is_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def load(source: str) -> Document:
    """Load a Document from a URL or a file path."""
    doc = load_url(source) if is_url(source) else load_file(source)
    if not doc.text.strip():
        raise LoadError(f"No readable text found in {source}")
    return doc


def load_file(path_str: str) -> Document:
    path = Path(path_str).expanduser()
    if not path.is_file():
        raise LoadError(f"File not found: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="latin-1")

    
    if path.suffix.lower() in (".html", ".htm"):
        title, text = extract_html(raw)
        return Document(text=text, title=title or path.stem, source=str(path))

    return Document(text=normalize(raw), title=path.stem, source=str(path))


def load_url(url: str) -> Document:
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise LoadError(f"Could not fetch {url}: {exc}") from exc

    content_type = resp.headers.get("Content-Type", "")
    if "html" in content_type or resp.text.lstrip().startswith("<"):
        title, text = extract_html(resp.text)
    else:
        title, text = "", normalize(resp.text)

    return Document(text=text, title=title or urlparse(url).netloc, source=url)


def extract_html(html: str) -> tuple[str, str]:
    """Return (title, main text) from an HTML page."""
    soup = BeautifulSoup(html, "lxml")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    for tag in soup(_NOISE_TAGS):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    blocks = [el.get_text(" ", strip=True) for el in root.find_all(["h1", "h2", "h3", "p", "li", "blockquote", "pre"])]
    text = "\n".join(b for b in blocks if b)
    if not text:  
        text = root.get_text("\n", strip=True)

    return title, normalize(text)

def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
