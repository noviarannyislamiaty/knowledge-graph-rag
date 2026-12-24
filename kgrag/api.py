"""FastAPI service: POST /ask, GET /health, GET /stats, GET /entities/{name}.

Run: uvicorn kgrag.api:app --reload
"""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .pipeline import Pipeline, build

app = FastAPI(title="Knowledge Graph Builder + GraphRAG Q&A", version="1.0.0")


@lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    return build()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    include_baseline: bool = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/stats")
def stats() -> dict:
    return get_pipeline().kg.stats()


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    p = get_pipeline()
    out = p.qa.ask(req.question).to_dict()
    if req.include_baseline:
        b = p.baseline.answer(req.question)
        out["baseline"] = {"answer": b.answer,
                           "retrieved": [{"doc_id": s.doc_id, "sentence": s.text} for s in b.retrieved]}
    return out


@app.get("/entities/{name}")
def entity(name: str) -> dict:
    p = get_pipeline()
    ent = p.resolver.resolve(name)
    if ent is None or ent.name not in p.kg.g:
        raise HTTPException(status_code=404, detail=f"unknown entity: {name}")
    g = p.kg.g
    return {"name": ent.name, "type": ent.type, "aliases": list(ent.aliases),
            "out": [{"relation": k, "target": v} for _, v, k in g.out_edges(ent.name, keys=True)],
            "in": [{"relation": k, "source": u} for u, _, k in g.in_edges(ent.name, keys=True)]}
