.PHONY: setup api dash train eval gradio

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

gradio:
	PYTHONPATH=. uv run python -m app.ui.gradio_app