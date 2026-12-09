"""Independent text-only report_type recommendation classifier with abstention threshold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import PROJECT_ROOT, load_config
from src.prepare_data import normalize_for_search, normalize_text, validate_record_text
from src.retrieval import RetrievalEngine, is_likely_non_lithuanian


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _load_cached_embeddings_map() -> dict[str, np.ndarray]:
    """Load precomputed prepared_records embeddings keyed by record ID if available."""
    prep_path = PROJECT_ROOT / "artifacts" / "prepared_records.jsonl"
    cache_npy = PROJECT_ROOT / "artifacts" / "embeddings_cache.npy"
    if not (prep_path.exists() and cache_npy.exists()):
        return {}
    records = _load_jsonl(prep_path)
    emb = np.load(cache_npy)
    if len(records) != emb.shape[0]:
        return {}
    return {str(rec["id"]): emb[idx] for idx, rec in enumerate(records)}


class CategoryClassifier:
    """Text-only hybrid classifier (BGE-M3 + TF-IDF) with min_confidence abstention."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        retrieval_engine: RetrievalEngine | None = None,
        semantic_weight: float = 0.65,
    ) -> None:
        self.config = config or load_config()
        clf_cfg = self.config["classifier"]
        self.min_confidence = float(clf_cfg.get("min_confidence", 0.35))
        self.random_state = int(clf_cfg.get("random_state", 42))
        self.min_alpha_chars = int(self.config["data"].get("min_alpha_chars", 3))
        self.semantic_weight = semantic_weight

        self._retrieval_engine = retrieval_engine
        self.tfidf_pipeline: Pipeline | None = None
        self.emb_clf: LogisticRegression | None = None
        self.classes_: list[str] = []

        model_path = PROJECT_ROOT / "artifacts" / "category_classifier.joblib"
        if model_path.exists():
            self.load(model_path)

    def _get_engine(self) -> RetrievalEngine:
        if self._retrieval_engine is None:
            self._retrieval_engine = RetrievalEngine(config=self.config)
        return self._retrieval_engine

    def _encode_records(self, records: list[dict[str, Any]]) -> np.ndarray:
        id_map = _load_cached_embeddings_map()
        if id_map and all(str(r["id"]) in id_map for r in records):
            return np.vstack([id_map[str(r["id"])] for r in records])
        engine = self._get_engine()
        engine._ensure_semantic_ready()
        assert engine._st_model is not None
        texts = [engine._format_passage(r["normalized_text"]) for r in records]
        return np.asarray(
            engine._st_model.encode(
                texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False
            ),
            dtype=np.float32,
        )

    def _encode_query(self, query: str) -> np.ndarray:
        engine = self._get_engine()
        engine._ensure_semantic_ready()
        assert engine._st_model is not None
        formatted = engine._format_query(normalize_text(query))
        return np.asarray(
            engine._st_model.encode(
                [formatted], normalize_embeddings=True, show_progress_bar=False
            ),
            dtype=np.float32,
        )

    def fit(
        self,
        train_records: list[dict[str, Any]] | None = None,
        save_path: Path | None = None,
    ) -> "CategoryClassifier":
        """Train text-only TF-IDF and embedding classifiers strictly on train_records."""
        if train_records is None:
            train_records = _load_jsonl(PROJECT_ROOT / "artifacts" / "classifier_train.jsonl")

        X_text = [r["search_text_ascii"] for r in train_records]
        y = np.array([r["report_type"] for r in train_records])

        self.tfidf_pipeline = Pipeline(
            [
                (
                    "features",
                    FeatureUnion(
                        [
                            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                            (
                                "char",
                                TfidfVectorizer(
                                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=2.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )
        self.tfidf_pipeline.fit(X_text, y)

        X_emb = self._encode_records(train_records)
        self.emb_clf = LogisticRegression(
            C=5.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=self.random_state,
        )
        self.emb_clf.fit(X_emb, y)
        self.classes_ = list(self.emb_clf.classes_)

        if save_path is not None:
            self.save(save_path)
        return self

    def save(self, path: Path | None = None) -> Path:
        target = path or (PROJECT_ROOT / "artifacts" / "category_classifier.joblib")
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "tfidf_pipeline": self.tfidf_pipeline,
                "emb_clf": self.emb_clf,
                "classes_": self.classes_,
                "semantic_weight": self.semantic_weight,
            },
            target,
        )
        return target

    def load(self, path: Path | None = None) -> "CategoryClassifier":
        target = path or (PROJECT_ROOT / "artifacts" / "category_classifier.joblib")
        payload = joblib.load(target)
        self.tfidf_pipeline = payload["tfidf_pipeline"]
        self.emb_clf = payload["emb_clf"]
        self.classes_ = list(payload["classes_"])
        self.semantic_weight = float(payload.get("semantic_weight", self.semantic_weight))
        return self

    def predict_proba_records(
        self, records: list[dict[str, Any]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (ensemble_probs, tfidf_probs, emb_probs) for a list of prepared records."""
        assert self.tfidf_pipeline is not None and self.emb_clf is not None
        X_text = [r["search_text_ascii"] for r in records]
        X_emb = self._encode_records(records)
        p_tfidf = self.tfidf_pipeline.predict_proba(X_text)
        p_emb = self.emb_clf.predict_proba(X_emb)
        p_ens = self.semantic_weight * p_emb + (1.0 - self.semantic_weight) * p_tfidf
        return p_ens, p_tfidf, p_emb

    def predict(
        self,
        query: str,
        min_confidence: float | None = None,
        query_embedding: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Predict recommended report_type from text only, or abstain below min_confidence."""
        if self.tfidf_pipeline is None or self.emb_clf is None:
            raise RuntimeError("Classifier is not trained or loaded yet.")

        threshold = float(
            min_confidence if min_confidence is not None else self.min_confidence
        )
        clean_query = normalize_text(query)
        valid_text, invalid_reason = validate_record_text(
            clean_query, min_alpha_chars=self.min_alpha_chars
        )
        if not valid_text:
            return {
                "status": "abstain",
                "reason": f"noise_or_empty:{invalid_reason}",
                "predicted_category": None,
                "display_category": "Kategorija nerekomenduojama (tuščia arba triukšminga įvestis)",
                "confidence": 0.0,
                "threshold": threshold,
                "top_candidates": [],
            }
        if is_likely_non_lithuanian(clean_query):
            return {
                "status": "abstain",
                "reason": "unsupported_language",
                "predicted_category": None,
                "display_category": "Kategorija nerekomenduojama (nepalaikoma užklausos kalba)",
                "confidence": 0.0,
                "threshold": threshold,
                "top_candidates": [],
            }

        q_ascii = normalize_for_search(clean_query, ascii_fold=True)
        p_tfidf = self.tfidf_pipeline.predict_proba([q_ascii])[0]
        q_emb = query_embedding if query_embedding is not None else self._encode_query(clean_query)
        p_emb = self.emb_clf.predict_proba(q_emb)[0]
        probs = self.semantic_weight * p_emb + (1.0 - self.semantic_weight) * p_tfidf

        order = np.argsort(-probs)
        top_candidates = [
            {"category": self.classes_[int(i)], "confidence": round(float(probs[int(i)]), 4)}
            for i in order[:3]
        ]
        best_idx = int(order[0])
        best_class = self.classes_[best_idx]
        best_prob = float(probs[best_idx])

        if best_prob < threshold:
            return {
                "status": "abstain",
                "reason": "below_min_confidence",
                "predicted_category": None,
                "display_category": (
                    f"Nepakankamas pasitikėjimas ({best_prob:.2f} < {threshold:.2f}) "
                    "– kategorija nerekomenduojama"
                ),
                "confidence": round(best_prob, 4),
                "threshold": threshold,
                "top_candidates": top_candidates,
            }

        return {
            "status": "ok",
            "reason": None,
            "predicted_category": best_class,
            "display_category": best_class,
            "confidence": round(best_prob, 4),
            "threshold": threshold,
            "top_candidates": top_candidates,
        }


def train_and_evaluate(write_outputs: bool = True) -> dict[str, Any]:
    """Train classifier on train split, evaluate on held-out test & rare sets, and save artifacts."""
    cfg = load_config()
    min_conf = float(cfg["classifier"].get("min_confidence", 0.35))

    train_records = _load_jsonl(PROJECT_ROOT / "artifacts" / "classifier_train.jsonl")
    test_records = _load_jsonl(PROJECT_ROOT / "artifacts" / "classifier_test.jsonl")
    rare_records = _load_jsonl(PROJECT_ROOT / "artifacts" / "classifier_rare.jsonl")

    clf = CategoryClassifier(config=cfg)
    clf.fit(
        train_records=train_records,
        save_path=(PROJECT_ROOT / "artifacts" / "category_classifier.joblib")
        if write_outputs
        else None,
    )

    p_ens, p_tfidf, p_emb = clf.predict_proba_records(test_records)
    y_true = np.array([r["report_type"] for r in test_records])
    classes = np.array(clf.classes_)

    def _eval_probs(probs: np.ndarray) -> dict[str, Any]:
        pred_idx = np.argmax(probs, axis=1)
        y_pred = classes[pred_idx]
        max_probs = probs[np.arange(len(probs)), pred_idx]
        accepted = max_probs >= min_conf
        cov = float(np.mean(accepted))
        sel_acc = float(accuracy_score(y_true[accepted], y_pred[accepted])) if np.any(accepted) else 0.0
        return {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
            "coverage_at_min_conf": round(cov, 4),
            "abstention_rate_test": round(1.0 - cov, 4),
            "selective_accuracy": round(sel_acc, 4),
            "y_pred": y_pred,
            "max_probs": max_probs,
        }

    tfidf_eval = _eval_probs(p_tfidf)
    emb_eval = _eval_probs(p_emb)
    ens_eval = _eval_probs(p_ens)

    y_pred_ens = ens_eval["y_pred"]
    max_probs_ens = ens_eval["max_probs"]
    cm = confusion_matrix(y_true, y_pred_ens, labels=clf.classes_).tolist()
    per_class = classification_report(
        y_true, y_pred_ens, labels=clf.classes_, output_dict=True, zero_division=0
    )

    # Error analysis: collect concrete misclassified test samples
    misclassified = []
    for rec, yt, yp, conf in zip(test_records, y_true, y_pred_ens, max_probs_ens):
        if yt != yp:
            misclassified.append(
                {
                    "id": rec["id"],
                    "text": rec["report_description"],
                    "true_category": str(yt),
                    "predicted_category": str(yp),
                    "confidence": round(float(conf), 4),
                    "abstained": bool(conf < min_conf),
                }
            )
    misclassified.sort(key=lambda item: -item["confidence"])

    # Evaluate abstention on unseen rare classes
    p_rare, _, _ = clf.predict_proba_records(rare_records)
    rare_max_probs = np.max(p_rare, axis=1)
    rare_abstain_rate = float(np.mean(rare_max_probs < min_conf)) if len(rare_records) else 0.0

    # Strip numpy arrays before JSON serialization
    for d in (tfidf_eval, emb_eval, ens_eval):
        d.pop("y_pred", None)
        d.pop("max_probs", None)

    summary = {
        "train_count": len(train_records),
        "test_count": len(test_records),
        "rare_count": len(rare_records),
        "num_classes": len(clf.classes_),
        "classes": clf.classes_,
        "min_confidence": min_conf,
        "models": {
            "tfidf_logreg": tfidf_eval,
            "bge_m3_logreg": emb_eval,
            "hybrid_ensemble": ens_eval,
        },
        "confusion_matrix": cm,
        "per_class_report": {
            cls: {
                "precision": round(float(per_class[cls]["precision"]), 4),
                "recall": round(float(per_class[cls]["recall"]), 4),
                "f1": round(float(per_class[cls]["f1-score"]), 4),
                "support": int(per_class[cls]["support"]),
            }
            for cls in clf.classes_
        },
        "rare_classes_abstention_rate": round(rare_abstain_rate, 4),
        "rare_classes_abstained_count": int(np.sum(rare_max_probs < min_conf)),
        "misclassified_count": len(misclassified),
        "top_misclassified_examples": misclassified[:12],
    }

    if write_outputs:
        eval_path = PROJECT_ROOT / "artifacts" / "classifier_eval.json"
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        eval_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return summary


def main() -> None:
    summary = train_and_evaluate(write_outputs=True)
    for name, metrics in summary["models"].items():
        print(
            f"{name:15s} | Acc={metrics['accuracy']:.4f} | Macro-F1={metrics['macro_f1']:.4f} "
            f"| SelAcc@{summary['min_confidence']}={metrics['selective_accuracy']:.4f} "
            f"(cov={metrics['coverage_at_min_conf']:.2%})"
        )
    print(
        f"Rare classes (<15 samples, n={summary['rare_count']}): "
        f"abstained {summary['rare_classes_abstained_count']}/{summary['rare_count']} "
        f"({summary['rare_classes_abstention_rate']:.2%})"
    )


if __name__ == "__main__":
    main()
