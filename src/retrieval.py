"""Baseline (word TF-IDF) and improved (hybrid semantic + lexical) retrieval for H01."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.prepare_data import normalize_for_search, normalize_text, validate_record_text

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))

from sentence_transformers import SentenceTransformer  # noqa: E402

_WORD_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)
_NON_LT_STOPWORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "how",
        "what",
        "where",
        "when",
        "why",
        "who",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "my",
        "your",
        "this",
        "that",
        "with",
        "from",
        "for",
        "and",
        "not",
        "have",
        "has",
        "reset",
        "password",
        "windows",
        "please",
        "help",
    }
)
_LT_DIACRITICS = set("ąčęėįšųūžĄČĘĖĮŠŲŪŽ")


def is_likely_non_lithuanian(query: str) -> bool:
    """Detect clearly non-Lithuanian queries (supported language is 'lt' only)."""
    if any(ch in _LT_DIACRITICS for ch in query):
        return False
    tokens = [tok.lower() for tok in _WORD_RE.findall(query)]
    if len(tokens) < 3:
        return False
    non_lt_hits = sum(1 for tok in tokens if tok in _NON_LT_STOPWORDS)
    return non_lt_hits >= 2 and (non_lt_hits / len(tokens)) >= 0.35


def _corpus_fingerprint(records: list[dict[str, Any]], model_name: str) -> str:
    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    for rec in records:
        hasher.update(str(rec["id"]).encode("utf-8"))
        hasher.update(rec["normalized_text"].encode("utf-8"))
    return hasher.hexdigest()[:16]


class RetrievalEngine:
    """Supports baseline word TF-IDF, semantic embeddings, and hybrid search."""

    def __init__(
        self,
        records: list[dict[str, Any]] | None = None,
        config: dict[str, Any] | None = None,
        device: str | None = None,
        load_semantic: bool = True,
    ) -> None:
        self.config = config or load_config()
        data_cfg = self.config["data"]
        ret_cfg = self.config["retrieval"]

        if records is not None:
            self.records = records
        else:
            prep_path = resolve_path(data_cfg["prepared_path"])
            with prep_path.open("r", encoding="utf-8") as fh:
                self.records = [json.loads(line) for line in fh if line.strip()]

        self.min_alpha_chars = int(data_cfg.get("min_alpha_chars", 3))
        self.embedding_model_name = str(ret_cfg["embedding_model"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Baseline word TF-IDF (normalized Lithuanian text with diacritics)
        self._baseline_vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._baseline_matrix = self._baseline_vec.fit_transform(
            [r["search_text"] for r in self.records]
        )

        # Improved lexical branch: char_wb + word TF-IDF on diacritic-folded text
        self._char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
        )
        self._char_matrix = self._char_vec.fit_transform(
            [r["search_text_ascii"] for r in self.records]
        )
        self._ascii_word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self._ascii_word_matrix = self._ascii_word_vec.fit_transform(
            [r["search_text_ascii"] for r in self.records]
        )

        self._st_model: SentenceTransformer | None = None
        self._embeddings: np.ndarray | None = None
        if load_semantic:
            self._ensure_semantic_ready()

    def _is_e5_model(self) -> bool:
        return "e5" in self.embedding_model_name.lower()

    def _format_passage(self, text: str) -> str:
        return f"passage: {text}" if self._is_e5_model() else text

    def _format_query(self, text: str) -> str:
        return f"query: {text}" if self._is_e5_model() else text

    def _resolve_local_snapshot(self) -> Path | None:
        hub_dir = PROJECT_ROOT / ".hf_cache" / "hub"
        repo_dir = hub_dir / f"models--{self.embedding_model_name.replace('/', '--')}"
        ref_main = repo_dir / "refs" / "main"
        snapshots_dir = repo_dir / "snapshots"
        if ref_main.is_file():
            rev = ref_main.read_text(encoding="utf-8").strip()
            candidate = snapshots_dir / rev
            if (candidate / "config.json").is_file() and (candidate / "modules.json").is_file():
                return candidate
        if snapshots_dir.is_dir():
            snaps = sorted(
                p
                for p in snapshots_dir.iterdir()
                if p.is_dir() and (p / "config.json").is_file() and (p / "modules.json").is_file()
            )
            if snaps:
                return snaps[-1]
        return None

    def _load_st_model(self) -> SentenceTransformer:
        local_snap = self._resolve_local_snapshot()
        if local_snap is not None:
            return SentenceTransformer(str(local_snap), device=self.device)
        hub_dir = PROJECT_ROOT / ".hf_cache" / "hub"
        hub_dir.mkdir(parents=True, exist_ok=True)
        try:
            return SentenceTransformer(
                self.embedding_model_name,
                device=self.device,
                cache_folder=str(hub_dir),
                local_files_only=True,
            )
        except Exception:
            return SentenceTransformer(
                self.embedding_model_name,
                device=self.device,
                cache_folder=str(hub_dir),
            )

    def _ensure_semantic_ready(self) -> None:
        if self._st_model is None:
            self._st_model = self._load_st_model()

        if self._embeddings is not None:
            return

        cache_npy = PROJECT_ROOT / "artifacts" / "embeddings_cache.npy"
        cache_meta = PROJECT_ROOT / "artifacts" / "embeddings_meta.json"
        fingerprint = _corpus_fingerprint(self.records, self.embedding_model_name)

        if cache_npy.exists() and cache_meta.exists():
            try:
                meta = json.loads(cache_meta.read_text(encoding="utf-8"))
                if (
                    meta.get("fingerprint") == fingerprint
                    and meta.get("count") == len(self.records)
                ):
                    loaded = np.load(cache_npy)
                    if loaded.shape[0] == len(self.records):
                        self._embeddings = loaded
                        return
            except Exception:
                pass

        passages = [self._format_passage(r["normalized_text"]) for r in self.records]
        emb = self._st_model.encode(
            passages,
            normalize_embeddings=True,
            batch_size=64,
            show_progress_bar=False,
        )
        self._embeddings = np.asarray(emb, dtype=np.float32)

        cache_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_npy, self._embeddings)
        cache_meta.write_text(
            json.dumps(
                {
                    "embedding_model": self.embedding_model_name,
                    "count": len(self.records),
                    "fingerprint": fingerprint,
                    "dim": int(self._embeddings.shape[1]),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _baseline_scores(self, query: str) -> np.ndarray:
        q_norm = normalize_for_search(query, ascii_fold=False)
        return (self._baseline_vec.transform([q_norm]) @ self._baseline_matrix.T).toarray()[0]

    def _lexical_scores(self, query: str) -> np.ndarray:
        q_ascii = normalize_for_search(query, ascii_fold=True)
        char_sims = (self._char_vec.transform([q_ascii]) @ self._char_matrix.T).toarray()[0]
        word_sims = (
            self._ascii_word_vec.transform([q_ascii]) @ self._ascii_word_matrix.T
        ).toarray()[0]
        return 0.60 * char_sims + 0.40 * word_sims

    def _semantic_scores(self, query: str) -> np.ndarray:
        self._ensure_semantic_ready()
        assert self._st_model is not None and self._embeddings is not None
        q_vec = self._st_model.encode(
            [self._format_query(normalize_text(query))],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(self._embeddings @ q_vec, dtype=np.float32)

    def search(
        self,
        query: str,
        mode: str | None = None,
        top_k: int | None = None,
        semantic_weight: float | None = None,
        min_similarity: float | None = None,
        only_with_answers: bool | None = None,
    ) -> dict[str, Any]:
        """Run retrieval query and return ranked matches or rejection explanation."""
        ret_cfg = self.config["retrieval"]
        active_mode = (mode or ret_cfg.get("mode", "hybrid")).lower()
        k = int(top_k if top_k is not None else ret_cfg.get("top_k", 5))
        sem_w = float(
            semantic_weight
            if semantic_weight is not None
            else ret_cfg.get("semantic_weight", 0.65)
        )
        threshold = float(
            min_similarity
            if min_similarity is not None
            else ret_cfg.get("min_similarity", 0.42)
        )
        ans_only = bool(
            only_with_answers
            if only_with_answers is not None
            else ret_cfg.get("only_with_answers", False)
        )

        clean_query = normalize_text(query)
        valid_text, invalid_reason = validate_record_text(
            clean_query, min_alpha_chars=self.min_alpha_chars
        )

        # Improved modes apply explicit noise & unsupported-language gates
        if active_mode in {"hybrid", "semantic"}:
            if not valid_text:
                return {
                    "query": query,
                    "mode": active_mode,
                    "status": "rejected",
                    "reason": f"noise_or_empty:{invalid_reason}",
                    "message": "Užklausa atmesta: per mažai raidžių (tuščia įvestis arba triukšmas).",
                    "max_similarity": 0.0,
                    "results": [],
                }
            if is_likely_non_lithuanian(clean_query):
                return {
                    "query": query,
                    "mode": active_mode,
                    "status": "rejected",
                    "reason": "unsupported_language",
                    "message": "Užklausa atmesta: palaikoma tik lietuvių kalba (lt).",
                    "max_similarity": 0.0,
                    "results": [],
                }

        if active_mode == "baseline":
            scores = self._baseline_scores(clean_query)
            sem_scores = np.zeros_like(scores)
            lex_scores = scores
        elif active_mode == "semantic":
            sem_scores = self._semantic_scores(clean_query)
            lex_scores = np.zeros_like(sem_scores)
            scores = sem_scores
        elif active_mode == "hybrid":
            sem_scores = self._semantic_scores(clean_query)
            lex_scores = self._lexical_scores(clean_query)
            scores = sem_w * sem_scores + (1.0 - sem_w) * lex_scores
        else:
            raise ValueError(f"Unsupported retrieval mode: {active_mode}")

        candidate_indices = [
            idx
            for idx, rec in enumerate(self.records)
            if (not ans_only or rec["has_answer"])
        ]
        if not candidate_indices:
            return {
                "query": query,
                "mode": active_mode,
                "status": "no_results",
                "reason": "no_candidates",
                "message": "Nerasta įrašų pagal pasirinktą filtrą.",
                "max_similarity": 0.0,
                "results": [],
            }

        cand_arr = np.asarray(candidate_indices, dtype=int)
        cand_scores = scores[cand_arr]
        max_sim = float(cand_scores.max()) if len(cand_scores) else 0.0

        order = np.argsort(-cand_scores)
        effective_threshold = 1e-9 if active_mode == "baseline" else threshold

        results: list[dict[str, Any]] = []
        for pos in order:
            idx = int(cand_arr[pos])
            score = float(scores[idx])
            if score < effective_threshold:
                break
            rec = self.records[idx]
            results.append(
                {
                    "rank": len(results) + 1,
                    "id": rec["id"],
                    "score": round(score, 4),
                    "semantic_score": round(float(sem_scores[idx]), 4),
                    "lexical_score": round(float(lex_scores[idx]), 4),
                    "report_description": rec["report_description"],
                    "report_answer": rec["report_answer"],
                    "display_answer": rec["report_answer"] or "atsakymo nėra",
                    "has_answer": rec["has_answer"],
                    "all_answers": rec["all_answers"],
                    "report_type": rec["report_type"],
                    "division_name": rec["division_name"],
                    "group_size": rec["group_size"],
                }
            )
            if len(results) >= k:
                break

        if not results:
            return {
                "query": query,
                "mode": active_mode,
                "status": "rejected" if active_mode != "baseline" else "no_results",
                "reason": "below_min_similarity" if active_mode != "baseline" else "zero_lexical_overlap",
                "message": (
                    f"Nerasta pakankamai panašių pranešimų (maks. panašumas {max_sim:.3f} < slenkstis {threshold:.2f})."
                    if active_mode != "baseline"
                    else "Bazinis TF-IDF nerado žodžių atitikmenų."
                ),
                "max_similarity": round(max_sim, 4),
                "results": [],
            }

        return {
            "query": query,
            "mode": active_mode,
            "status": "ok",
            "reason": None,
            "message": None,
            "max_similarity": round(max_sim, 4),
            "results": results,
        }
