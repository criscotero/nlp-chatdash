# app/cli.py
import typer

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
    """Rebuild topics artifacts from PDFs in data/raw/"""
    from app.pipeline.topics_pipeline import build_topics_artifacts
    stats = build_topics_artifacts()
    typer.echo(stats)

if __name__ == "__main__":
    app()