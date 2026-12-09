"""Unit and integration tests for Stage 4 baseline and hybrid retrieval."""

import csv

from src.config import PROJECT_ROOT
from src.retrieval import RetrievalEngine, is_likely_non_lithuanian


def test_language_detector_handles_lt_ascii_and_english():
    assert is_likely_non_lithuanian("nesviecia gatveje lempa") is False
    assert is_likely_non_lithuanian("DGA") is False
    assert is_likely_non_lithuanian("How do I reset my Windows 11 password?") is True


def test_baseline_search_preserves_missing_and_present_answers():
    engine = RetrievalEngine(load_semantic=False)
    no_ans = engine.search(
        "Ilgą laiką stovi nenaudojamas apleistas automobilis", mode="baseline", top_k=5
    )
    assert no_ans["status"] == "ok"
    assert len(no_ans["results"]) == 5
    assert all(r["report_answer"] is None and r["display_answer"] == "atsakymo nėra" for r in no_ans["results"])

    with_ans = engine.search("Pavojingai pasviręs medis gali nuvirsti", mode="baseline", top_k=3)
    assert with_ans["results"][0]["has_answer"] is True
    assert with_ans["results"][0]["report_answer"]


def test_hybrid_search_handles_paraphrase_and_noisy_queries():
    engine = RetrievalEngine()
    paraphrase = engine.search("Ant pastato sienos pripaišyta nelegalių piešinių", mode="hybrid")
    assert paraphrase["status"] == "ok"
    assert any(r["report_type"] == "Grafičiai" for r in paraphrase["results"])

    noisy = engine.search("prasau izvezti siuksles prie konteineriu", mode="hybrid")
    assert noisy["status"] == "ok"
    assert any("šiukšl" in r["report_description"].lower() for r in noisy["results"])


def test_hybrid_rejects_unsupported_queries():
    engine = RetrievalEngine()

    noise = engine.search("!!!!!", mode="hybrid")
    assert noise["status"] == "rejected"
    assert noise["results"] == []

    english = engine.search("How do I reset my Windows 11 password?", mode="hybrid")
    assert english["status"] == "rejected"
    assert english["reason"] == "unsupported_language"
    assert english["results"] == []

    ood = engine.search("Kaip pasigaminti picos tešlą namuose?", mode="hybrid")
    assert ood["status"] == "rejected"
    assert ood["reason"] == "below_min_similarity"
    assert ood["results"] == []


def test_only_with_answers_filter():
    engine = RetrievalEngine(load_semantic=False)
    res = engine.search("Duobė kelyje", mode="baseline", top_k=5, only_with_answers=True)
    assert len(res["results"]) == 5
    assert all(r["has_answer"] and r["report_answer"] for r in res["results"])


def test_results_csv_populated():
    with (PROJECT_ROOT / "results.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 20
    for row in rows:
        assert row["baseline_output"].strip()
        assert row["improved_output"].strip()
        assert row["baseline_pass"] in {"TRUE", "FALSE"}
        assert row["improved_pass"] in {"TRUE", "FALSE"}
        assert row["explanation"].strip()
