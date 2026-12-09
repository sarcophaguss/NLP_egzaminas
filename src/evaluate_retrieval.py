"""Evaluate baseline vs improved hybrid retrieval on the 20 frozen queries in results.csv."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT
from src.retrieval import RetrievalEngine

# Audited manual relevance sets (IDs in prepared_records.jsonl judged relevant to each query T01-T14).
# T15 is an intentionally ambiguous query without a concrete problem object; T16-T20 are unsupported.
RELEVANT_IDS: dict[str, set[str]] = {
    "T01": {"ISSUES-00132", "ISSUES-02779", "ISSUES-16383", "ISSUES-07879", "ISSUES-18852", "ISSUES-18231", "ISSUES-16320"},
    "T02": {"ISSUES-07222", "ISSUES-11303", "ISSUES-16611", "ISSUES-00373", "ISSUES-06880", "ISSUES-04716", "ISSUES-03680", "ISSUES-02908"},
    "T03": {"ISSUES-10022", "ISSUES-00536", "ISSUES-19738", "ISSUES-10554", "ISSUES-10228", "ISSUES-10056", "ISSUES-09365"},
    "T04": {"ISSUES-03035", "ISSUES-09854", "ISSUES-15971", "ISSUES-10096"},
    "T05": {"ISSUES-00922", "ISSUES-04694", "ISSUES-06824", "ISSUES-15551"},
    "T06": {"ISSUES-01911"},
    "T07": {"ISSUES-00271", "ISSUES-00970", "ISSUES-07655"},
    "T08": {"ISSUES-16643", "ISSUES-06284"},
    "T09": {"ISSUES-14349", "ISSUES-01643"},
    "T10": {"ISSUES-15868", "ISSUES-00373", "ISSUES-11303", "ISSUES-07222", "ISSUES-03680", "ISSUES-00080"},
    "T11": {"ISSUES-03967", "ISSUES-00485", "ISSUES-06638", "ISSUES-06632", "ISSUES-06643", "ISSUES-03979", "ISSUES-06634"},
    "T12": {"ISSUES-00106", "ISSUES-04011", "ISSUES-01461", "ISSUES-00031", "ISSUES-13411"},
    "T13": {"ISSUES-00311", "ISSUES-17103", "ISSUES-00032", "ISSUES-00847", "ISSUES-10279", "ISSUES-07902", "ISSUES-02400"},
    "T14": {"ISSUES-14287", "ISSUES-14834", "ISSUES-13478"},
    "T15": set(),
}

EXPLANATIONS: dict[str, str] = {
    "T01": "Abu modeliai randa duobių keliuose įrašus (P@5=1.0), tačiau hibridinis į #1 vietą iškelia tiksliausią atitikmenį apie dugną daužančius automobilius.",
    "T02": "Abu modeliai tiksliai randa apšvietimo gedimus ir išsaugo šaltinio atsakymus (P@5=1.0, MRR=1.0).",
    "T03": "Abu modeliai grąžina neeksploatuojamų automobilių pranešimus ir sąžiningai rodo „atsakymo nėra“ (neišgalvoja atsakymo).",
    "T04": "Abiejų modelių #1 yra tikslus atitikmuo su atsakymu; bazinio #2 kelmai ir hibridinio #5 laiptai nėra apie pasvirusį medį (P@5=0.8).",
    "T05": "Abu randa šviesoforo mygtuko gedimus #1–#2 vietose; hibridinis pagerina P@5 nuo 0.4 iki 0.8 (randa dar 2 šviesoforų įrašus).",
    "T06": "Bazinis #5 vietoje pagavo „Iš nuotekų šulinio...“ (P@5=0.2), o hibridiniame frazė „važiuojamojoje dalyje“ užgožė „nuotekų angą“ (5 duobių įrašai, klaidos pavyzdys).",
    "T07": "Perfrazuota užklausa: bazinis randa 1/5 (#2, MRR=0.5), o hibridinis iškart #1 ir #3 vietose randa automobilius ant pėsčiųjų tako (MRR=1.0).",
    "T08": "Perfrazuota užklausa: bazinis visiškai nepataiko (0/5, MRR=0.0), o hibridinis randa šakas ant šaligatvio #1 ir #4 vietose (P@5=0.4, MRR=1.0).",
    "T09": "Perfrazuota užklausa be žodžio „grafičiai“: bazinis randa 0/5, o hibridinis per semantiką #1–#2 vietose randa grafičių įrašus (P@5=0.4, MRR=1.0).",
    "T10": "Perfrazuota užklausa („nedega žibintai“): baziniame #1–#4 yra duobės (P@5=0.2), o hibridiniame visi 5/5 rezultatai yra apšvietimo gedimai (P@5=1.0).",
    "T11": "Užklausa be diakritikų: abu modeliai randa apšvietimo gedimus su „nesviecia“ (P@5=1.0, MRR=1.0).",
    "T12": "Užklausa be diakritikų: hibridinis pagerina P@5 nuo 0.8 iki 1.0 (baziniame #5 buvo elektros skydelis).",
    "T13": "Rašybos klaidos ir be diakritikų („izvezti siuksles“): bazinio #1–#2 klaidingi (duobės, ženklas; MRR=0.333), hibridinis pasiekia P@5=1.0 ir MRR=1.0.",
    "T14": "Trumpas akronimas DGA: abu modeliai #1 vietoje randa „DGA“ ir rodo „atsakymo nėra“ (hibridinis grąžina tik 2 aukšto panašumo įrašus).",
    "T15": "Dviprasmė užklausa be problemos objekto: abu modeliai atitinka bendrus „Kada...“ įrašus tarp kelių skirtingų kategorijų (neatmesta pagal slenkstį).",
    "T16": "Triukšmas (tik skyryba): bazinis neranda žodžių (0 rezultatų), hibridinis iš karto atmeta triukšmo filtre (per mažai raidžių).",
    "T17": "Už srities ribų (picos tešla): bazinis klaidingai grąžina 5 rezultatus (max=0.259), hibridinis atmeta pagal min_similarity (0.328 < 0.42).",
    "T18": "Už srities ribų (orų prognozė): bazinis klaidingai grąžina 5 rezultatus dėl žodžio „temperatūra“, hibridinis atmeta (0.394 < 0.42).",
    "T19": "Nepalaikoma kalba (EN): bazinis neranda atitikmenų, hibridinis atmeta dėl nepalaikomos kalbos (palaikoma tik lt).",
    "T20": "Beprasmė simbolių seka: bazinis neranda atitikmenų, hibridinis atmeta žemiau min_similarity (0.300 < 0.42).",
}


def _summarize_output(res: dict[str, Any]) -> str:
    if not res["results"]:
        reason = res.get("reason") or res.get("status")
        return f"ATMESTA/TUŠČIA ({reason}, max={res['max_similarity']:.3f})"
    top1 = res["results"][0]
    ans_tag = "su ats." if top1["has_answer"] else "atsakymo nėra"
    return (
        f"{len(res['results'])} rez.; #1 [{top1['score']:.3f}] "
        f"{top1['report_description'][:55]} ({ans_tag})"
    )


def _score_in_domain(test_id: str, res: dict[str, Any]) -> dict[str, Any]:
    rel_set = RELEVANT_IDS[test_id]
    hits = [1 if r["id"] in rel_set else 0 for r in res["results"]]
    precision_at_5 = sum(hits) / 5.0
    rr = 0.0
    for rank, hit in enumerate(hits, start=1):
        if hit:
            rr = 1.0 / rank
            break
    passed = (test_id != "T15") and (sum(hits) >= 1)
    return {
        "precision_at_5": round(precision_at_5, 4),
        "reciprocal_rank": round(rr, 4),
        "relevant_in_top5": sum(hits),
        "returned_count": len(res["results"]),
        "passed": passed,
    }


def evaluate_all(write_outputs: bool = True) -> dict[str, Any]:
    engine = RetrievalEngine()
    results_path = PROJECT_ROOT / "results.csv"
    with results_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    eval_records: list[dict[str, Any]] = []
    group_metrics: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"base_p5": [], "hyb_p5": [], "base_rr": [], "hyb_rr": []}
    )

    for row in rows:
        tid = row["test_id"]
        group = row["test_group"]
        query = row["input"]

        base_res = engine.search(query, mode="baseline")
        hyb_res = engine.search(query, mode="hybrid")

        row["baseline_output"] = _summarize_output(base_res)
        row["improved_output"] = _summarize_output(hyb_res)
        row["explanation"] = EXPLANATIONS[tid]

        if group != "unsupported":
            bm = _score_in_domain(tid, base_res)
            hm = _score_in_domain(tid, hyb_res)
            row["baseline_pass"] = "TRUE" if bm["passed"] else "FALSE"
            row["improved_pass"] = "TRUE" if hm["passed"] else "FALSE"
            group_metrics[group]["base_p5"].append(bm["precision_at_5"])
            group_metrics[group]["hyb_p5"].append(hm["precision_at_5"])
            group_metrics[group]["base_rr"].append(bm["reciprocal_rank"])
            group_metrics[group]["hyb_rr"].append(hm["reciprocal_rank"])
            eval_records.append(
                {
                    "test_id": tid,
                    "test_group": group,
                    "input": query,
                    "baseline": bm,
                    "improved": hm,
                }
            )
        else:
            base_rejected = len(base_res["results"]) == 0
            hyb_rejected = len(hyb_res["results"]) == 0
            row["baseline_pass"] = "TRUE" if base_rejected else "FALSE"
            row["improved_pass"] = "TRUE" if hyb_rejected else "FALSE"
            eval_records.append(
                {
                    "test_id": tid,
                    "test_group": group,
                    "input": query,
                    "baseline": {
                        "rejected": base_rejected,
                        "returned_count": len(base_res["results"]),
                        "max_similarity": base_res["max_similarity"],
                        "passed": base_rejected,
                    },
                    "improved": {
                        "rejected": hyb_rejected,
                        "returned_count": len(hyb_res["results"]),
                        "max_similarity": hyb_res["max_similarity"],
                        "reason": hyb_res.get("reason"),
                        "passed": hyb_rejected,
                    },
                }
            )

    in_domain = [r for r in eval_records if r["test_group"] != "unsupported"]
    unsupported = [r for r in eval_records if r["test_group"] == "unsupported"]

    summary = {
        "in_domain_count": len(in_domain),
        "unsupported_count": len(unsupported),
        "baseline": {
            "mean_precision_at_5": round(
                sum(r["baseline"]["precision_at_5"] for r in in_domain) / len(in_domain), 4
            ),
            "mrr_at_5": round(
                sum(r["baseline"]["reciprocal_rank"] for r in in_domain) / len(in_domain), 4
            ),
            "in_domain_pass_count": sum(1 for r in in_domain if r["baseline"]["passed"]),
            "unsupported_rejected_count": sum(
                1 for r in unsupported if r["baseline"]["rejected"]
            ),
            "total_pass_count": sum(1 for r in eval_records if r["baseline"]["passed"]),
        },
        "improved": {
            "mean_precision_at_5": round(
                sum(r["improved"]["precision_at_5"] for r in in_domain) / len(in_domain), 4
            ),
            "mrr_at_5": round(
                sum(r["improved"]["reciprocal_rank"] for r in in_domain) / len(in_domain), 4
            ),
            "in_domain_pass_count": sum(1 for r in in_domain if r["improved"]["passed"]),
            "unsupported_rejected_count": sum(
                1 for r in unsupported if r["improved"]["rejected"]
            ),
            "total_pass_count": sum(1 for r in eval_records if r["improved"]["passed"]),
        },
        "per_group_in_domain": {
            grp: {
                "baseline_p5": round(sum(vals["base_p5"]) / len(vals["base_p5"]), 4),
                "improved_p5": round(sum(vals["hyb_p5"]) / len(vals["hyb_p5"]), 4),
                "baseline_mrr5": round(sum(vals["base_rr"]) / len(vals["base_rr"]), 4),
                "improved_mrr5": round(sum(vals["hyb_rr"]) / len(vals["hyb_rr"]), 4),
            }
            for grp, vals in group_metrics.items()
        },
        "per_query": eval_records,
    }

    if write_outputs:
        fieldnames = [
            "test_id",
            "test_group",
            "input",
            "expected",
            "baseline_output",
            "improved_output",
            "criterion",
            "baseline_pass",
            "improved_pass",
            "explanation",
        ]
        with results_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        eval_path = PROJECT_ROOT / "artifacts" / "retrieval_eval.json"
        eval_path.parent.mkdir(parents=True, exist_ok=True)
        eval_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return summary


def main() -> None:
    summary = evaluate_all(write_outputs=True)
    b = summary["baseline"]
    imp = summary["improved"]
    print(
        f"Baseline  | P@5={b['mean_precision_at_5']:.4f} | MRR@5={b['mrr_at_5']:.4f} "
        f"| In-domain={b['in_domain_pass_count']}/15 | Unsupported rejected={b['unsupported_rejected_count']}/5 "
        f"| Total={b['total_pass_count']}/20"
    )
    print(
        f"Improved  | P@5={imp['mean_precision_at_5']:.4f} | MRR@5={imp['mrr_at_5']:.4f} "
        f"| In-domain={imp['in_domain_pass_count']}/15 | Unsupported rejected={imp['unsupported_rejected_count']}/5 "
        f"| Total={imp['total_pass_count']}/20"
    )
    print("Per-group:", json.dumps(summary["per_group_in_domain"], ensure_ascii=False))


if __name__ == "__main__":
    main()
