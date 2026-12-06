"""Command-line interface."""

import sys
from pathlib import Path

import click
from dotenv import load_dotenv

from . import __version__, core, loader, writer
from .llm import GroqClient, LLMError
from .prompts import LENGTHS


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("source")
@click.option(
    "-l", "--length",
    type=click.Choice(LENGTHS, case_sensitive=False),
    default="medium", show_default=True,
    help="How long the summary should be.",
)
@click.option(
    "-o", "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Where to save the Markdown file. Default: summaries/<title>-<length>.md",
)
@click.option("-m", "--model", help="Groq model to use (overrides GROQ_MODEL).")
@click.option("--no-save", is_flag=True, help="Only print the summary, don't write a file.")
@click.version_option(__version__, prog_name="summarize")
def main(source: str, length: str, output: Path | None, model: str | None, no_save: bool) -> None:
    """Summarize SOURCE (a text file or a URL) into Markdown bullet points.

    \b
    Examples:
      summarize article.txt
      summarize https://example.com/post --length short
      summarize notes.md -l detailed -o my-summary.md
    """
    load_dotenv()
    length = length.lower()
    status = lambda msg: click.echo(click.style(msg, dim=True), err=True) 

    try:
        status(f"Loading {source} ...")
        doc = loader.load(source)
        client = GroqClient(model=model)
        bullets, truncated = core.summarize(doc.text, length, client, on_progress=status)
    except (loader.LoadError, LLMError) as exc:
        click.echo(click.style(f"Error: {exc}", fg="red"), err=True)
        sys.exit(1)

    content = writer.render(doc.title, doc.source, length, client.model, bullets, truncated)
    click.echo(content)

    if not no_save:
        path = writer.save(content, output or writer.default_path(doc.title, length))
        click.echo(click.style(f"Saved to {path}", fg="green"), err=True)


if __name__ == "__main__":  
    main()
