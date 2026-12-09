"""Data exploration, cleaning, normalization, and duplicate consolidation for H01."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_path

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)


def normalize_text(text: str | None) -> str:
    """Normalize Unicode (NFKC) and collapse internal/outer whitespace."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def fold_diacritics(text: str) -> str:
    """Strip combining diacritical marks (e.g., Lithuanian ąčęėįšųūž -> aceeisuuz)."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_for_search(text: str | None, ascii_fold: bool = False) -> str:
    """Normalize text for lexical/hybrid search, optionally folding diacritics and punctuation."""
    norm = normalize_text(text).lower()
    if not ascii_fold:
        return norm
    folded = fold_diacritics(norm)
    cleaned = _NON_ALNUM_RE.sub(" ", folded).replace("_", " ")
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def count_alpha_chars(text: str) -> int:
    """Count alphabetic characters in text."""
    return sum(1 for ch in text if ch.isalpha())


def validate_record_text(text: str | None, min_alpha_chars: int = 3) -> tuple[bool, str | None]:
    """Check whether a report description has enough meaningful alphabetic content."""
    norm = normalize_text(text)
    if not norm:
        return False, "empty"
    if count_alpha_chars(norm) < min_alpha_chars:
        return False, "too_few_alpha_chars"
    return True, None


def _pick_majority(values: list[str | None]) -> str | None:
    """Pick the most common non-empty value deterministically."""
    cleaned = [normalize_text(v) for v in values if v and normalize_text(v)]
    if not cleaned:
        return None
    counts = Counter(cleaned)
    # Break ties by frequency desc, then first appearance order
    first_idx = {val: idx for idx, val in enumerate(cleaned)}
    return min(counts, key=lambda val: (-counts[val], first_idx[val]))


def _rank_distinct_answers(items: list[dict[str, Any]]) -> list[str]:
    """Return distinct non-empty answers ordered by frequency desc, length desc, text asc."""
    answers = [
        normalize_text(item.get("report_answer"))
        for item in items
        if item.get("report_answer") and normalize_text(item.get("report_answer"))
    ]
    if not answers:
        return []
    counts = Counter(answers)
    return sorted(counts.keys(), key=lambda ans: (-counts[ans], -len(ans), ans))


def consolidate_duplicate_group(group_id: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    """Consolidate records sharing the same duplicate_group while preserving any recorded answers."""
    sorted_items = sorted(items, key=lambda r: str(r.get("id", "")))
    ranked_answers = _rank_distinct_answers(sorted_items)
    primary_answer = ranked_answers[0] if ranked_answers else None

    # Prefer representative item that carries the primary answer (else first by id)
    rep_item = sorted_items[0]
    if primary_answer is not None:
        for item in sorted_items:
            if normalize_text(item.get("report_answer")) == primary_answer:
                rep_item = item
                break

    descriptions = [normalize_text(item.get("report_description")) for item in sorted_items]
    rep_description = _pick_majority(descriptions) or normalize_text(rep_item.get("report_description"))

    distinct_types = sorted(
        {normalize_text(item.get("report_type")) for item in sorted_items if item.get("report_type")}
    )

    return {
        "id": rep_item["id"],
        "source_ids": [item["id"] for item in sorted_items],
        "duplicate_group": group_id,
        "group_size": len(sorted_items),
        "report_description": rep_description,
        "normalized_text": rep_description,
        "search_text": normalize_for_search(rep_description, ascii_fold=False),
        "search_text_ascii": normalize_for_search(rep_description, ascii_fold=True),
        "report_answer": primary_answer,
        "all_answers": ranked_answers,
        "has_answer": primary_answer is not None,
        "report_type": _pick_majority([item.get("report_type") for item in sorted_items]),
        "all_report_types": distinct_types,
        "division_name": _pick_majority([item.get("division_name") for item in sorted_items]),
        "status": _pick_majority([item.get("status") for item in sorted_items]),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_before_after_examples(
    filtered_rows: list[dict[str, Any]],
    groups: dict[str, list[dict[str, Any]]],
    prepared_by_group: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Select concrete before/after examples illustrating cleaning, consolidation, and folding."""
    examples: list[dict[str, Any]] = []

    if filtered_rows:
        f0 = filtered_rows[0]
        examples.append(
            {
                "kind": "noise_filtered",
                "before": {
                    "id": f0["id"],
                    "report_description": f0["report_description"],
                    "report_answer": f0.get("report_answer"),
                    "report_type": f0.get("report_type"),
                },
                "after": None,
                "note": f"Dropped record because description has fewer than minimum alphabetic characters ({f0['reason']}).",
            }
        )

    # Pick a large duplicate group with mixed answers (e.g., 'KET pažeidimas.' or similar)
    mixed_groups = [
        (gid, items)
        for gid, items in groups.items()
        if len(items) > 1
        and 0 < sum(1 for x in items if normalize_text(x.get("report_answer"))) < len(items)
        and gid in prepared_by_group
    ]
    if mixed_groups:
        gid, items = max(mixed_groups, key=lambda kv: len(kv[1]))
        prep = prepared_by_group[gid]
        examples.append(
            {
                "kind": "duplicate_consolidation_preserve_answer",
                "before": {
                    "duplicate_group": gid,
                    "raw_records_count": len(items),
                    "records_with_answer": sum(
                        1 for x in items if normalize_text(x.get("report_answer"))
                    ),
                    "sample_raw_record": {
                        "id": items[0]["id"],
                        "report_description": items[0]["report_description"],
                        "report_answer": items[0].get("report_answer"),
                    },
                },
                "after": {
                    "id": prep["id"],
                    "group_size": prep["group_size"],
                    "report_description": prep["report_description"],
                    "search_text_ascii": prep["search_text_ascii"],
                    "report_answer": prep["report_answer"],
                    "has_answer": prep["has_answer"],
                },
                "note": "Merged duplicate reports into one canonical entry while preserving recorded answer(s).",
            }
        )

    # Pick a record with Lithuanian diacritics to illustrate ASCII-folded search representation
    for prep in prepared_by_group.values():
        if prep["search_text"] != prep["search_text_ascii"] and len(prep["report_description"]) <= 90:
            examples.append(
                {
                    "kind": "diacritic_normalization",
                    "before": {"report_description": prep["report_description"]},
                    "after": {
                        "search_text": prep["search_text"],
                        "search_text_ascii": prep["search_text_ascii"],
                    },
                    "note": "Generated diacritic-folded search text alongside original normalized Lithuanian text.",
                }
            )
            break

    return examples


def prepare_dataset(
    config: dict[str, Any] | None = None,
    write_outputs: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run full data preparation pipeline and optionally persist prepared dataset and stats."""
    cfg = config or load_config()
    data_cfg = cfg["data"]
    min_alpha_chars = int(data_cfg.get("min_alpha_chars", 3))
    min_class_count = int(cfg.get("classifier", {}).get("min_class_count", 15))

    raw_path = resolve_path(data_cfg["raw_path"])
    raw_rows = _load_jsonl(raw_path)

    valid_rows: list[dict[str, Any]] = []
    filtered_rows: list[dict[str, Any]] = []
    filter_reason_counts: Counter[str] = Counter()

    for row in raw_rows:
        ok, reason = validate_record_text(row.get("report_description"), min_alpha_chars=min_alpha_chars)
        if ok:
            valid_rows.append(row)
        else:
            filter_reason_counts[reason or "invalid"] += 1
            filtered_rows.append(
                {
                    "id": row.get("id"),
                    "report_description": row.get("report_description"),
                    "report_answer": row.get("report_answer"),
                    "report_type": row.get("report_type"),
                    "reason": reason,
                }
            )

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in valid_rows:
        gid = row.get("duplicate_group") or normalize_for_search(row.get("report_description"), ascii_fold=False)
        groups[str(gid)].append(row)

    prepared_records: list[dict[str, Any]] = []
    prepared_by_group: dict[str, dict[str, Any]] = {}
    mixed_answer_groups = 0
    multi_answer_groups = 0
    multi_type_groups = 0

    for gid, items in groups.items():
        record = consolidate_duplicate_group(gid, items)
        prepared_records.append(record)
        prepared_by_group[gid] = record

        non_empty_ans_count = sum(1 for x in items if normalize_text(x.get("report_answer")))
        if 0 < non_empty_ans_count < len(items):
            mixed_answer_groups += 1
        if len(record["all_answers"]) > 1:
            multi_answer_groups += 1
        if len(record["all_report_types"]) > 1:
            multi_type_groups += 1

    prepared_records.sort(key=lambda r: str(r["id"]))

    raw_type_counts = Counter(row.get("report_type") for row in raw_rows if row.get("report_type"))
    prepared_type_counts = Counter(
        rec.get("report_type") for rec in prepared_records if rec.get("report_type")
    )

    stats: dict[str, Any] = {
        "raw_count": len(raw_rows),
        "valid_raw_count": len(valid_rows),
        "filtered_count": len(filtered_rows),
        "filter_reason_counts": dict(filter_reason_counts),
        "filtered_records": filtered_rows,
        "prepared_count": len(prepared_records),
        "duplicates_consolidated_count": len(valid_rows) - len(prepared_records),
        "multi_record_groups_count": sum(1 for items in groups.values() if len(items) > 1),
        "raw_with_answer_count": sum(1 for r in raw_rows if normalize_text(r.get("report_answer"))),
        "prepared_with_answer_count": sum(1 for r in prepared_records if r["has_answer"]),
        "mixed_answer_groups_count": mixed_answer_groups,
        "multi_answer_groups_count": multi_answer_groups,
        "multi_type_groups_count": multi_type_groups,
        "raw_distinct_report_types": len(raw_type_counts),
        "prepared_distinct_report_types": len(prepared_type_counts),
        "min_class_count_threshold": min_class_count,
        "classes_meeting_min_count": sum(
            1 for cnt in prepared_type_counts.values() if cnt >= min_class_count
        ),
        "classes_below_min_count": sum(
            1 for cnt in prepared_type_counts.values() if cnt < min_class_count
        ),
        "prepared_report_type_counts": dict(prepared_type_counts.most_common()),
        "before_after_examples": _build_before_after_examples(
            filtered_rows=filtered_rows,
            groups=groups,
            prepared_by_group=prepared_by_group,
        ),
    }

    if write_outputs:
        prepared_path = resolve_path(data_cfg["prepared_path"])
        stats_path = resolve_path(data_cfg["stats_path"])
        _write_jsonl(prepared_path, prepared_records)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        with stats_path.open("w", encoding="utf-8") as fh:
            json.dump(stats, fh, ensure_ascii=False, indent=2)

    return prepared_records, stats


def main() -> None:
    prepared_records, stats = prepare_dataset(write_outputs=True)
    print(f"Raw records: {stats['raw_count']}")
    print(f"Filtered noise records: {stats['filtered_count']} ({stats['filter_reason_counts']})")
    print(f"Prepared unique records: {len(prepared_records)}")
    print(f"Consolidated duplicate rows: {stats['duplicates_consolidated_count']}")
    print(
        f"Records with recorded answer: {stats['prepared_with_answer_count']} "
        f"(from {stats['raw_with_answer_count']} raw answer rows)"
    )
    print(
        f"Report types: {stats['prepared_distinct_report_types']} total, "
        f"{stats['classes_meeting_min_count']} with >= {stats['min_class_count_threshold']} samples"
    )


if __name__ == "__main__":
    main()
