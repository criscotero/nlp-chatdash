.PHONY: setup api dash train eval gradio pipeline topics ingest-path init-corpus

setup:
	uv init
	uv add -r requirements.txt
	uv sync

api:
	PYTHONPATH=. uv run uvicorn app_fastapi.main:app --reload --port 8000

dash:
	PYTHONPATH=. uv run streamlit run app/dashboard/dashboard_app.py

train:
	PYTHONPATH=. uv run python -m app.cli build-index

eval:
	PYTHONPATH=. uv run python -m app.cli eval

topics:
	PYTHONPATH=. uv run python -m app.cli topics

gradio:
	PYTHONPATH=. uv run python -m app.ui.gradio_app

ingest-path:
	PYTHONPATH=. uv run python -m app.cli ingest-path

init-corpus:
	PYTHONPATH=. uv run python -m app.cli init-corpus

pipeline:
	@echo "🚀 Running full pipeline: train → eval → gradio"
	$(MAKE) train && \
	$(MAKE) eval && \
	$(MAKE) init-corpus && \
	$(MAKE) gradio




