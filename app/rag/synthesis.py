# app/rag/synthesis.py
from openai import OpenAI
from app.config import settings

client = OpenAI(api_key=settings.OPENAI_API_KEY)


def synth_with_hits(
    question: str,
    hits: list[dict],
    base_answer: str,
    max_chars: int = 1200,
    model: str = "gpt-4o-mini",   # you can swap with gpt-4o or gpt-4.1 for higher quality
) -> str:
    """
    Uses OpenAI to synthesize an answer from the base_answer and supporting hits.
    - question: user question
    - hits: list of dicts with 'text' fields from your RAG pipeline
    - base_answer: initial span (usually the top chunk text)
    - max_chars: max context length for stitched evidence
    - model: which OpenAI chat model to use
    """

    # Prepare stitched context from hits
    ctx = " ".join([h.get("text", "") for h in hits])[:max_chars]
    if not hits:
        return base_answer or "No encontré suficiente contexto en los documentos."

    # Call OpenAI chat
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Eres un asistente experto. Responde al usuario con precisión "
                    "basándote en el contexto de documentos provisto. "
                    "Si la respuesta no está en el contexto, indica que no hay suficiente información."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Pregunta: {question}\n\n"
                    f"Respuesta base (top chunk): {base_answer}\n\n"
                    f"Contexto adicional:\n{ctx}"
                ),
            },
        ],
        temperature=0.2,  # low temp for factual consistency
    )

    return response.choices[0].message.content.strip()