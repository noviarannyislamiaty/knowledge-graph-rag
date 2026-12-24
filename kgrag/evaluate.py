"""Metrics: extraction precision/recall/F1 vs gold triples; QA exact match / F1 vs gold answers."""
from __future__ import annotations

import json
from pathlib import Path

from . import DATA_DIR


def prf(pred: set, gold: set) -> dict:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": len(pred - gold), "fn": len(gold - pred)}


def extraction_report(pred: set[tuple], gold: set[tuple]) -> dict:
    rels = sorted({t[1] for t in gold | pred})
    return {"overall": prf(pred, gold),
            "per_relation": {r: prf({t for t in pred if t[1] == r}, {t for t in gold if t[1] == r}) for r in rels},
            "false_positives": sorted(pred - gold), "false_negatives": sorted(gold - pred)}


def answer_scores(pred: list[str], gold: list[str]) -> tuple[float, float]:
    """Set-based exact match and F1 over canonical entity names (order-insensitive)."""
    p, g = {x.lower() for x in pred}, {x.lower() for x in gold}
    em = float(p == g)
    tp = len(p & g)
    if tp == 0:
        return em, 0.0
    prec, rec = tp / len(p), tp / len(g)
    return em, 2 * prec * rec / (prec + rec)


def load_gold_triples(path: Path | str = DATA_DIR / "gold_triples.json") -> set[tuple[str, str, str]]:
    return {tuple(t) for t in json.loads(Path(path).read_text(encoding="utf-8"))["triples"]}


def load_questions(path: Path | str = DATA_DIR / "questions.json") -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["questions"]


def qa_report(questions: list[dict], graph_qa, baseline) -> dict:
    rows = []
    for q in questions:
        ga = graph_qa.ask(q["question"])
        ba = baseline.answer(q["question"], q["answer_type"])
        gem, gf1 = answer_scores(ga.answer, q["answer"])
        bem, bf1 = answer_scores(ba.answer, q["answer"])
        rows.append({"id": q["id"], "hops": q["hops"], "question": q["question"], "gold": q["answer"],
                     "graph_answer": ga.answer, "graph_template": ga.template, "graph_em": gem,
                     "graph_f1": round(gf1, 4), "graph_citations": len(ga.citations),
                     "baseline_answer": ba.answer, "baseline_em": bem, "baseline_f1": round(bf1, 4)})

    def agg(sub):
        n = len(sub) or 1
        return {"n": len(sub),
                "graph_em": round(sum(r["graph_em"] for r in sub) / n, 4),
                "graph_f1": round(sum(r["graph_f1"] for r in sub) / n, 4),
                "baseline_em": round(sum(r["baseline_em"] for r in sub) / n, 4),
                "baseline_f1": round(sum(r["baseline_f1"] for r in sub) / n, 4)}

    return {"overall": agg(rows), "single_hop": agg([r for r in rows if r["hops"] == 1]),
            "multi_hop": agg([r for r in rows if r["hops"] >= 2]), "rows": rows}
