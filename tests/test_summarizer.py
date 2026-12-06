"""Tests run fully offline: the LLM and HTTP calls are faked."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from summarizer import cli, core, llm, loader, writer


class FakeClient:
    model = "fake-model"

    def __init__(self, reply: str = "* first point\n* second point"):
        self.reply = reply
        self.calls: list[str] = []

    def complete(self, system, user, max_tokens=1024, temperature=0.2):
        self.calls.append(user)
        return self.reply


# ---------- loader ----------

def test_is_url():
    assert loader.is_url("https://example.com/a")
    assert not loader.is_url("notes.txt")
    assert not loader.is_url("ftp://example.com")


def test_load_text_file(tmp_path: Path):
    f = tmp_path / "my notes.txt"
    f.write_text("Hello   world\n\n\n\nSecond line", encoding="utf-8")
    doc = loader.load(str(f))
    assert doc.title == "my notes"
    assert doc.text == "Hello world\n\nSecond line"


def test_missing_file_raises():
    with pytest.raises(loader.LoadError):
        loader.load("does-not-exist.txt")


def test_empty_file_raises(tmp_path: Path):
    f = tmp_path / "empty.txt"
    f.write_text("   \n", encoding="utf-8")
    with pytest.raises(loader.LoadError):
        loader.load(str(f))


def test_extract_html_strips_noise():
    html = """<html><head><title>My Post</title><script>var x=1;</script></head>
    <body><nav>Menu</nav><article><h1>Heading</h1><p>Real content here.</p></article>
    <footer>Copyright</footer></body></html>"""
    title, text = loader.extract_html(html)
    assert title == "My Post"
    assert "Real content here." in text
    assert "Menu" not in text and "Copyright" not in text and "var x" not in text


def test_load_url(monkeypatch):
    class Resp:
        headers = {"Content-Type": "text/html"}
        text = "<html><head><title>Page</title></head><body><p>Body text</p></body></html>"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(loader.requests, "get", lambda *a, **k: Resp())
    doc = loader.load("https://example.com/post")
    assert doc.title == "Page"
    assert doc.text == "Body text"
    assert doc.source == "https://example.com/post"


# ---------- core ----------

def test_short_text_single_call():
    client = FakeClient()
    bullets, truncated = core.summarize("Some short text.", "short", client)
    assert len(client.calls) == 1
    assert bullets == "- first point\n- second point"  # '*' normalized to '-'
    assert not truncated


def test_long_text_map_reduce():
    client = FakeClient()
    text = "\n".join(["word " * 500] * 10)  # ~25k chars -> 3 chunks
    core.summarize(text, "medium", client)
    chunks = core.split_into_chunks(text)
    assert len(chunks) > 1
    assert len(client.calls) == len(chunks) + 1  # one per chunk + combine


def test_chunks_respect_size():
    text = "\n".join(["x" * 5000] * 7) + "\n" + "y" * 30_000
    chunks = core.split_into_chunks(text, size=12_000)
    assert all(len(c) <= 12_000 for c in chunks)
    assert "".join(chunks).replace("\n", "") == text.replace("\n", "")


def test_very_long_text_is_truncated():
    client = FakeClient()
    text = "\n".join(["z" * 11_000] * (core.MAX_CHUNKS + 3))
    _, truncated = core.summarize(text, "short", client)
    assert truncated
    assert len(client.calls) == core.MAX_CHUNKS + 1


def test_invalid_length():
    with pytest.raises(ValueError):
        core.summarize("text", "huge", FakeClient())


# ---------- writer ----------

def test_slugify():
    assert writer.slugify("Hello, World! A Test") == "hello-world-a-test"
    assert writer.slugify("!!!") == "summary"


def test_render_contains_metadata():
    md = writer.render("Title", "src.txt", "short", "m", "- a")
    assert md.startswith("# Summary: Title")
    assert "**Length:** short" in md and "## Key points" in md and "- a" in md


# ---------- llm ----------

def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(llm.LLMError):
        llm.GroqClient()


def test_groq_client_parses_response(monkeypatch):
    class Resp:
        status_code = 200
        ok = True
        headers = {}

        def json(self):
            return {"choices": [{"message": {"content": "  - hi  "}}]}

    captured = {}

    def fake_post(url, json, headers, timeout):
        captured.update(url=url, json=json, headers=headers)
        return Resp()

    monkeypatch.setattr(llm.requests, "post", fake_post)
    client = llm.GroqClient(api_key="k", model="m")
    assert client.complete("sys", "user") == "- hi"
    assert captured["headers"]["Authorization"] == "Bearer k"
    assert captured["json"]["model"] == "m"


def test_groq_client_retries_on_429(monkeypatch):
    responses = []

    class R429:
        status_code = 429
        ok = False
        headers = {"retry-after": "0"}

    class ROk:
        status_code = 200
        ok = True
        headers = {}

        def json(self):
            return {"choices": [{"message": {"content": "done"}}]}

    seq = iter([R429(), ROk()])
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: responses.append(1) or next(seq))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    assert llm.GroqClient(api_key="k").complete("s", "u") == "done"
    assert len(responses) == 2


# ---------- cli ----------

def test_cli_end_to_end(tmp_path: Path, monkeypatch):
    src = tmp_path / "article.txt"
    src.write_text("Python is a programming language.", encoding="utf-8")
    out = tmp_path / "out.md"

    monkeypatch.setattr(cli, "GroqClient", lambda model=None: FakeClient("- Python is a language"))
    result = CliRunner().invoke(cli.main, [str(src), "--length", "short", "-o", str(out)])

    assert result.exit_code == 0, result.output
    saved = out.read_text(encoding="utf-8")
    assert "# Summary: article" in saved
    assert "- Python is a language" in saved


def test_cli_reports_errors():
    result = CliRunner().invoke(cli.main, ["nope.txt"])
    assert result.exit_code == 1
    assert "File not found" in result.output
