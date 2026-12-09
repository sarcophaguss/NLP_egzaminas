"""Unit tests for Stage 3 fixed test set (results.csv) and grouped classifier split."""

import csv
from collections import Counter

from src.config import PROJECT_ROOT
from src.split_data import split_for_classifier


def test_results_csv_has_20_frozen_queries():
    results_path = PROJECT_ROOT / "results.csv"
    with results_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 20
    group_counts = Counter(r["test_group"] for r in rows)
    assert group_counts == {
        "standard": 5,
        "paraphrase": 5,
        "noisy_or_ambiguous": 5,
        "unsupported": 5,
    }
    for row in rows:
        assert row["test_id"].startswith("T")
        assert row["input"].strip()
        assert row["expected"].strip()
        assert row["criterion"].strip()


def test_grouped_split_prevents_duplicate_group_leakage():
    synthetic = []
    for i in range(40):
        cls = "A" if i < 20 else "B"
        grp = f"grp_{i // 2}"
        synthetic.append(
            {
                "id": f"ID-{i}",
                "duplicate_group": grp,
                "report_type": cls,
                "report_description": f"tekstas {i}",
            }
        )
    res = split_for_classifier(
        records=synthetic,
        config={
            "data": {"prepared_path": "artifacts/prepared_records.jsonl"},
            "classifier": {"min_class_count": 15, "test_size": 0.2, "random_state": 42},
        },
        write_outputs=False,
    )
    train_groups = {r["duplicate_group"] for r in res["train"]}
    test_groups = {r["duplicate_group"] for r in res["test"]}
    assert train_groups.isdisjoint(test_groups)
    assert len(res["train"]) + len(res["test"]) == 40


def test_real_classifier_split_is_stratified_and_disjoint():
    res1 = split_for_classifier(write_outputs=False)
    res2 = split_for_classifier(write_outputs=False)
    stats = res1["stats"]

    assert stats["group_overlap_count"] == 0
    assert stats["kept_classes_count"] == 11
    assert stats["rare_classes_count"] == 16
    assert stats["eligible_records"] == 813
    assert stats["rare_count"] == 112
    assert stats["train_count"] + stats["test_count"] == 813

    for cls, counts in stats["per_class_distribution"].items():
        assert counts["train"] > 0, f"Missing {cls} in train"
        assert counts["test"] > 0, f"Missing {cls} in test"

    assert [r["id"] for r in res1["test"]] == [r["id"] for r in res2["test"]]
