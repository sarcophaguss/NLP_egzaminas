"""Grouped train/test dataset splitting and rare-class handling for the H01 classifier."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.config import PROJECT_ROOT, load_config, resolve_path


def load_prepared_records(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load prepared records JSONL file."""
    if path is None:
        cfg = load_config()
        target = resolve_path(cfg["data"]["prepared_path"])
    else:
        target = resolve_path(path)
    with target.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_for_classifier(
    records: list[dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
    write_outputs: bool = True,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Split prepared records into stratified duplicate-group-disjoint train/test sets.

    Rare classes with fewer than `min_class_count` examples are separated into `rare_records`
    so that supervised training and Macro-F1 evaluation cover well-represented classes while
    rare classes can be evaluated for low-confidence abstention.
    """
    cfg = config or load_config()
    clf_cfg = cfg["classifier"]
    min_class_count = int(clf_cfg.get("min_class_count", 15))
    test_size = float(clf_cfg.get("test_size", 0.2))
    random_state = int(clf_cfg.get("random_state", 42))

    data = records if records is not None else load_prepared_records(cfg["data"]["prepared_path"])

    type_counts = Counter(
        rec["report_type"] for rec in data if rec.get("report_type")
    )
    kept_classes = sorted(
        cls for cls, cnt in type_counts.items() if cnt >= min_class_count
    )
    rare_classes = sorted(
        cls for cls, cnt in type_counts.items() if cnt < min_class_count
    )
    kept_class_set = set(kept_classes)

    eligible: list[dict[str, Any]] = []
    rare_records: list[dict[str, Any]] = []
    for rec in data:
        rtype = rec.get("report_type")
        if rtype in kept_class_set:
            eligible.append(rec)
        else:
            rare_records.append(rec)

    X_indices = np.arange(len(eligible))
    y = np.array([rec["report_type"] for rec in eligible])
    groups = np.array([rec["duplicate_group"] for rec in eligible])

    n_splits = max(2, round(1.0 / test_size))
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(X_indices, y, groups))

    train_records = [eligible[i] for i in train_idx]
    test_records = [eligible[i] for i in test_idx]

    train_groups = {r["duplicate_group"] for r in train_records}
    test_groups = {r["duplicate_group"] for r in test_records}
    group_overlap = train_groups & test_groups
    if group_overlap:
        raise RuntimeError(f"Duplicate group leakage detected: {len(group_overlap)} groups")

    train_counts = Counter(r["report_type"] for r in train_records)
    test_counts = Counter(r["report_type"] for r in test_records)
    rare_counts = Counter(r["report_type"] for r in rare_records)

    stats = {
        "strategy": "StratifiedGroupKFold",
        "group_key": "duplicate_group",
        "rare_class_policy": "exclude_below_min_class_count_and_abstain_via_min_confidence",
        "min_class_count": min_class_count,
        "test_size_target": test_size,
        "n_splits": n_splits,
        "random_state": random_state,
        "total_prepared_records": len(data),
        "eligible_records": len(eligible),
        "train_count": len(train_records),
        "test_count": len(test_records),
        "rare_count": len(rare_records),
        "actual_test_ratio": round(len(test_records) / len(eligible), 4) if eligible else 0.0,
        "kept_classes_count": len(kept_classes),
        "rare_classes_count": len(rare_classes),
        "group_overlap_count": len(group_overlap),
        "per_class_distribution": {
            cls: {
                "total": type_counts[cls],
                "train": train_counts[cls],
                "test": test_counts[cls],
            }
            for cls in kept_classes
        },
        "rare_class_distribution": {cls: rare_counts[cls] for cls in rare_classes},
    }

    if write_outputs:
        out_root = resolve_path(output_dir) if output_dir else (PROJECT_ROOT / "artifacts")
        _write_jsonl(out_root / "classifier_train.jsonl", train_records)
        _write_jsonl(out_root / "classifier_test.jsonl", test_records)
        _write_jsonl(out_root / "classifier_rare.jsonl", rare_records)
        out_root.mkdir(parents=True, exist_ok=True)
        with (out_root / "split_stats.json").open("w", encoding="utf-8") as fh:
            json.dump(stats, fh, ensure_ascii=False, indent=2)

    return {
        "train": train_records,
        "test": test_records,
        "rare": rare_records,
        "stats": stats,
    }


def main() -> None:
    result = split_for_classifier(write_outputs=True)
    stats = result["stats"]
    print(f"Strategy: {stats['strategy']} (grouped by {stats['group_key']})")
    print(
        f"Eligible (>= {stats['min_class_count']} samples): {stats['eligible_records']} "
        f"across {stats['kept_classes_count']} classes"
    )
    print(
        f"Train: {stats['train_count']} | Test: {stats['test_count']} "
        f"(ratio={stats['actual_test_ratio']:.2%}) | Group overlap: {stats['group_overlap_count']}"
    )
    print(
        f"Rare (< {stats['min_class_count']} samples): {stats['rare_count']} records "
        f"across {stats['rare_classes_count']} classes"
    )


if __name__ == "__main__":
    main()
