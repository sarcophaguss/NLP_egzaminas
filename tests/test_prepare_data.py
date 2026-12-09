"""Unit tests for Stage 2 data cleaning, normalization, and duplicate consolidation."""

from src.prepare_data import (
    consolidate_duplicate_group,
    fold_diacritics,
    normalize_for_search,
    normalize_text,
    prepare_dataset,
    validate_record_text,
)


def test_text_normalization_and_diacritic_folding():
    assert normalize_text("  Duobė   kelyje\n\tčia ") == "Duobė kelyje čia"
    assert normalize_text(None) == ""
    assert fold_diacritics("Ąžuolų šakos nešviečia!") == "Azuolu sakos nesviecia!"
    assert normalize_for_search("Nešviečia!", ascii_fold=False) == "nešviečia!"
    assert normalize_for_search("Nešviečia!", ascii_fold=True) == "nesviecia"


def test_validate_record_text():
    assert validate_record_text("!!!!!", min_alpha_chars=3) == (False, "too_few_alpha_chars")
    assert validate_record_text("   ", min_alpha_chars=3) == (False, "empty")
    assert validate_record_text("DGA", min_alpha_chars=3) == (True, None)
    assert validate_record_text("Duobė", min_alpha_chars=3) == (True, None)


def test_consolidate_duplicate_group_preserves_answer_and_majority_type():
    items = [
        {
            "id": "ISSUES-00001",
            "report_description": "Duobė kelyje",
            "report_answer": None,
            "report_type": "Gatvių remontas",
            "division_name": "A",
            "status": "Išnagrinėta",
        },
        {
            "id": "ISSUES-00002",
            "report_description": "Duobė kelyje",
            "report_answer": "Darbai užsakyti.",
            "report_type": "Duobės, įgriuvos, šuliniai",
            "division_name": "B",
            "status": "Išnagrinėta",
        },
        {
            "id": "ISSUES-00003",
            "report_description": "Duobė kelyje",
            "report_answer": None,
            "report_type": "Duobės, įgriuvos, šuliniai",
            "division_name": "B",
            "status": "Išnagrinėta",
        },
    ]
    rec = consolidate_duplicate_group("grp123", items)
    assert rec["id"] == "ISSUES-00002"
    assert rec["group_size"] == 3
    assert rec["report_answer"] == "Darbai užsakyti."
    assert rec["has_answer"] is True
    assert rec["report_type"] == "Duobės, įgriuvos, šuliniai"
    assert rec["search_text_ascii"] == "duobe kelyje"


def test_consolidate_duplicate_group_keeps_missing_answer_as_none():
    items = [
        {
            "id": "ISSUES-00010",
            "report_description": "Šiukšlės",
            "report_answer": None,
            "report_type": "Aplinkos tvarkymas",
            "division_name": "Miesto aplinkos skyrius",
            "status": "Išnagrinėta",
        }
    ]
    rec = consolidate_duplicate_group("grp_no_ans", items)
    assert rec["report_answer"] is None
    assert rec["all_answers"] == []
    assert rec["has_answer"] is False


def test_prepare_dataset_on_real_records():
    records, stats = prepare_dataset(write_outputs=False)
    assert stats["raw_count"] == 1682
    assert stats["filtered_count"] == 1
    assert stats["prepared_count"] == 925
    assert stats["duplicates_consolidated_count"] == 756
    assert stats["prepared_with_answer_count"] == 215
    assert len(records) == 925
    assert all(r["duplicate_group"] for r in records)
