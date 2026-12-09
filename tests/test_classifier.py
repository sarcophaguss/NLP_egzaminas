"""Unit and integration tests for Stage 5 report_type recommendation classifier."""

import json

from src.classifier import CategoryClassifier
from src.config import PROJECT_ROOT
from src.retrieval import RetrievalEngine


def test_classifier_predicts_clear_lithuanian_categories():
    engine = RetrievalEngine()
    clf = CategoryClassifier(retrieval_engine=engine)

    car = clf.predict("Ilgą laiką stovi nenaudojamas apleistas automobilis")
    assert car["status"] == "ok"
    assert car["predicted_category"] == "Neeksploatuojami automobiliai"
    assert car["confidence"] >= 0.35
    assert len(car["top_candidates"]) == 3

    light = clf.predict("Neveikia gatvės apšvietimas prie laiptų")
    assert light["status"] == "ok"
    assert light["predicted_category"] == "Apšvietimo gedimai"


def test_classifier_abstains_on_noise_foreign_language_and_high_threshold():
    engine = RetrievalEngine()
    clf = CategoryClassifier(retrieval_engine=engine)

    noise = clf.predict("!!!!!")
    assert noise["status"] == "abstain"
    assert noise["predicted_category"] is None

    english = clf.predict("How do I reset my Windows 11 password?")
    assert english["status"] == "abstain"
    assert english["reason"] == "unsupported_language"
    assert english["predicted_category"] is None

    strict = clf.predict("Prašau sutvarkyti", min_confidence=0.99)
    assert strict["status"] == "abstain"
    assert strict["reason"] == "below_min_confidence"
    assert strict["predicted_category"] is None


def test_classifier_eval_artifact_exists_and_is_consistent():
    eval_path = PROJECT_ROOT / "artifacts" / "classifier_eval.json"
    assert eval_path.exists()
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    assert data["train_count"] == 650
    assert data["test_count"] == 163
    assert data["rare_count"] == 112
    assert data["num_classes"] == 11
    assert len(data["confusion_matrix"]) == 11
    assert data["models"]["hybrid_ensemble"]["accuracy"] >= 0.65
