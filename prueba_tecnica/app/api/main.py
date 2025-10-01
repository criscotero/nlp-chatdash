from fastapi import FastAPI
from pydantic import BaseModel
from app.rag.infer import responder
app = FastAPI()
class Ask(BaseModel):
    question: str
    tau: float | None = None
    k: int = 5
@app.get("/health")
def health(): return {"ok": True}
@app.post("/ask")
def ask(payload: Ask):
    return responder(payload.question, tau=payload.tau, k=payload.k, debug=True)
