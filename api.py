"""
PolicyMind API Server
=====================
FastAPI wrapper exposing the RAG pipeline as a REST endpoint.

Run:  uvicorn app.api:app --reload
Docs: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import os

from app.rag_pipeline import build_pipeline, format_sources

app = FastAPI(
    title="PolicyMind RAG API",
    description="Insurance policy Q&A via Retrieval-Augmented Generation",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-load the chain once on first request
_chain = None

def get_chain():
    global _chain
    if _chain is None:
        _chain = build_pipeline()
    return _chain


class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = "default"


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    session_id: str


@app.get("/health")
def health():
    return {"status": "ok", "model": "gpt-3.5-turbo", "retriever": "FAISS"}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    chain = get_chain()
    result = chain({"question": req.question})

    answer = result.get("answer", "")
    source_docs = result.get("source_documents", [])
    sources = format_sources(source_docs).split(" | ") if source_docs else []

    return QueryResponse(
        answer=answer,
        sources=sources,
        session_id=req.session_id or "default"
    )


@app.post("/reset")
def reset_memory():
    """Reset conversation memory."""
    global _chain
    _chain = None
    return {"status": "Memory reset. Chain will reinitialise on next query."}
