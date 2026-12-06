# AI Text Summarizer

A Python CLI tool that takes a **text file or URL** and returns a **bullet-point summary** written by an LLM, saved as a **Markdown** file.

- Three summary lengths: `short`, `medium`, `detailed`
- Works with `.txt`, `.md`, `.html` files and web pages
- Long texts are split into parts, summarized, then merged (map-reduce)
- Uses [Groq](https://console.groq.com)'s free tier (openai/gpt-oss-120b by default)
- Retries automatically when the free-tier rate limit is hit

## Setup

```bash
git clone https://github.com/MirataAjrullahu/ai-summarizer.git ai-summarizer
cd ai-summarizer

python -m venv .venv
source .venv/bin/activate  #for Mac and Linux
.venv\Scripts\activate     #for Windows     

pip install -e ".[dev]"          
```

Get a free API key at <https://console.groq.com/keys>, then copy the example file and paste your key into `.env`:

```bash
cp .env.example .env

```

## Usage

```bash
summarize article.txt                                 
summarize https://en.wikipedia.org/wiki/Python_(programming_language) --length short
summarize notes.md -l detailed -o my-summary.md
summarize article.txt --no-save                        
summarize --help
```

Without `pip install -e .`, run it as a module instead: `python -m summarizer article.txt` (from inside `src/`, or with `PYTHONPATH=src`).

| Option | Description |
|---|---|
| `-l, --length` | `short` (3–5 bullets), `medium` (6–10), `detailed` (12–20, grouped with sub-bullets) |
| `-o, --output` | Output path. Default: `summaries/<title>-<length>.md` |
| `-m, --model` | Groq model name (overrides `GROQ_MODEL`) |
| `--no-save` | Print the summary without writing a file |

### Example output

```markdown
# Summary: Python (programming language)

- **Source:** https://en.wikipedia.org/wiki/Python_(programming_language)
- **Length:** short
- **Model:** openai/gpt-oss-120b
- **Created:** 2026-11-27 19:50

## Key points

- Python is a high-level, general-purpose language that emphasizes readability.
- ...
```

## Project structure

```
src/summarizer/
  cli.py       # click command: argument parsing, output
  loader.py    # read a file or fetch + clean a web page
  core.py      # chunking and the summarize pipeline
  prompts.py   # prompt templates per length
  llm.py       # Groq API client (OpenAI-compatible, via requests)
  writer.py    # build and save the Markdown file
tests/         # offline tests (LLM and HTTP are mocked)
```

## Tests

```bash
pytest
```

## Notes

- The Groq free tier limits requests and tokens per minute/day. Very long pages are capped at 8 parts (~96k characters); the output file says so when that happens.
- Pages that need JavaScript to render their content may come back empty — save the text to a file and summarize that instead.
- Groq occasionally retires models. If you get a "model not found" error, pick a current one from <https://console.groq.com/docs/models> and set `GROQ_MODEL` in `.env`.
