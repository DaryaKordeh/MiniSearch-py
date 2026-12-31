"""FastAPI layer: validates requests and delegates to the search engine."""
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .engine import Document
from .loader import load_engine

app = FastAPI(title="MiniSearch", version="1.0.0")
engine = load_engine()
INDEX_PAGE = Path(__file__).parent / "static" / "index.html"


class NewDocument(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=10_000)


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(INDEX_PAGE)


@app.get("/api/search")
async def search(
    q: str = Query(min_length=1, max_length=200),
    method: Literal["bm25", "tfidf"] = "bm25",
    top_k: int = Query(5, ge=1, le=20),
) -> dict:
    results = engine.search(q, method, top_k)
    return {"query": q, "method": method, "results": [asdict(r) for r in results]}


# Both endpoints are async, so reads and writes to the index never overlap.
@app.post("/api/documents", status_code=201)
async def add_document(payload: NewDocument) -> dict:
    new_id = max(engine.documents, default=0) + 1
    document = Document(new_id, payload.title, payload.text)
    engine.add(document)
    return asdict(document)
