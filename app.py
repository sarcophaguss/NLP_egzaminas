"""FastAPI web application for H01: Similar Vilnius city issues & answers retrieval."""

from __future__ import annotations

import csv
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.classifier import CategoryClassifier
from src.config import PROJECT_ROOT, load_config
from src.retrieval import RetrievalEngine

STATIC_DIR = PROJECT_ROOT / "static"


class SearchRequest(BaseModel):
    query: str = Field(..., description="Lithuanian city issue description query")
    mode: Literal["hybrid", "baseline", "semantic"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    semantic_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    min_similarity: float = Field(default=0.42, ge=0.0, le=1.0)
    only_with_answers: bool = False
    min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    compare_ab: bool = False


class AppState:
    def __init__(self) -> None:
        self.config = load_config()
        self.engine: RetrievalEngine | None = None
        self.classifier: CategoryClassifier | None = None

    def ensure_loaded(self) -> tuple[RetrievalEngine, CategoryClassifier]:
        if self.engine is None:
            self.engine = RetrievalEngine(config=self.config)
        if self.classifier is None:
            self.classifier = CategoryClassifier(
                config=self.config, retrieval_engine=self.engine
            )
        return self.engine, self.classifier


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.ensure_loaded()
    yield


app = FastAPI(
    title="H01 · Panašių miesto problemų ir atsakymų paieška",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _read_json_artifact(filename: str) -> dict[str, Any]:
    path = PROJECT_ROOT / "artifacts" / filename
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/")
def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI file static/index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def health() -> dict[str, Any]:
    engine, clf = state.ensure_loaded()
    return {
        "status": "ok",
        "topic": state.config["topic"],
        "supported_language": state.config["supported_language"],
        "device": engine.device,
        "embedding_model": engine.embedding_model_name,
        "records_count": len(engine.records),
        "classifier_classes_count": len(clf.classes_),
    }


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return state.config


@app.get("/api/examples")
def get_examples() -> dict[str, Any]:
    results_path = PROJECT_ROOT / "results.csv"
    if not results_path.exists():
        return {"examples": []}
    with results_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {"examples": rows}


@app.get("/api/analytics")
def get_analytics() -> dict[str, Any]:
    return {
        "data_prep": _read_json_artifact("data_prep_stats.json"),
        "split": _read_json_artifact("split_stats.json"),
        "retrieval_eval": _read_json_artifact("retrieval_eval.json"),
        "classifier_eval": _read_json_artifact("classifier_eval.json"),
    }


@app.post("/api/search")
def search(req: SearchRequest) -> dict[str, Any]:
    engine, clf = state.ensure_loaded()
    classification = clf.predict(req.query, min_confidence=req.min_confidence)

    if req.compare_ab:
        baseline = engine.search(
            req.query,
            mode="baseline",
            top_k=req.top_k,
            only_with_answers=req.only_with_answers,
        )
        improved = engine.search(
            req.query,
            mode="hybrid",
            top_k=req.top_k,
            semantic_weight=req.semantic_weight,
            min_similarity=req.min_similarity,
            only_with_answers=req.only_with_answers,
        )
        return {
            "compare_ab": True,
            "query": req.query,
            "classification": classification,
            "baseline": baseline,
            "improved": improved,
        }

    retrieval = engine.search(
        req.query,
        mode=req.mode,
        top_k=req.top_k,
        semantic_weight=req.semantic_weight,
        min_similarity=req.min_similarity,
        only_with_answers=req.only_with_answers,
    )
    return {
        "compare_ab": False,
        "query": req.query,
        "classification": classification,
        "retrieval": retrieval,
    }


def main() -> None:
    cfg = load_config()
    srv = cfg.get("server", {})
    uvicorn.run(
        "app:app",
        host=str(srv.get("host", "127.0.0.1")),
        port=int(srv.get("port", 8000)),
        reload=False,
    )


if __name__ == "__main__":
    main()
