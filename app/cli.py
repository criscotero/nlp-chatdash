# app/cli.py
from pydantic_settings import SettingsConfigDict
import typer
from pathlib import Path
from app.config import settings


app = typer.Typer()

@app.command("build-index")
def build_index_cmd():
    """Build RAG FAQ index from data/faqs_train.csv"""
    from app.rag.train import build_faq_index
    build_faq_index()
    typer.echo("✅ Built RAG index (artifacts in data/artifacts/)")

@app.command("eval")
def eval_cmd():
    """Evaluate RAG on data/faqs_test.csv"""
    from app.rag.eval import evaluate
    m = evaluate()
    typer.echo(m)

@app.command("topics")
def topics_cmd():
    """Build topics artifacts from PDFs in data/raw/"""
    from app.pipeline.topics import build_topics_artifacts
    stats = build_topics_artifacts()
    typer.echo(stats)


@app.command("ingest-path")
def ingest_path_cmd(
    path: Path = typer.Argument(
        settings.DOCS_DIR_INIT,
        exists=True,
        file_okay=False,
        dir_okay=True,
    )
):
    """
    Ingest all PDFs in a folder (dedup) and rebuild topics once.
    Defaults to settings.DOCS_DIR_INIT (data/docs).
    """
    from app.pipeline.ingest import ingest_many

    pdfs = sorted(path.glob("*.pdf"))
    if not pdfs:
        typer.echo(f"⚠️ No PDFs found in {path}")
        raise typer.Exit(code=0)

    res = ingest_many(pdfs)
    typer.echo(res)

from app.config import settings
@app.command("init-corpus")
def init_corpus_cmd(path: Path = typer.Argument(
    settings.DOCS_DIR_INIT,
    exists=True, file_okay=False, dir_okay=True,
)):
    from app.pipeline.initialize import initialize_corpus
    res = initialize_corpus(path)
    typer.echo(res)

if __name__ == "__main__":
    app()
    