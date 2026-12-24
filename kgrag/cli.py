"""Command line interface: python -m kgrag <command>."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import PACKAGE_ROOT
from .evaluate import extraction_report, load_gold_triples, load_questions, qa_report
from .export import export_all
from .pipeline import build


def _print_answer(ans, show_citations: bool = True) -> None:
    print(f"Q: {ans.question}")
    print(f"[template: {ans.template}]  A: {ans.text}")
    if show_citations and ans.citations:
        print("Citations:")
        for c in ans.citations:
            print(f"  - {c['doc_id']}#{c['sentence_index']}: \"{c['sentence']}\"  ({c['supports']})")


def run_demo(out_dir: Path, docs_dir: Path, use_llm: bool = False) -> dict:
    from .viz import draw_graph, draw_metrics

    p = build(use_llm=use_llm)
    paths = export_all(p.kg, out_dir)
    pred = p.kg.triples()
    ext = extraction_report(pred, load_gold_triples())
    qa = qa_report(load_questions(), p.qa, p.baseline)
    draw_graph(p.kg, docs_dir / "knowledge_graph.png",
               title="Kestrel Logistics (fictional) - extracted knowledge graph")
    outage = p.qa.ask("Which systems would be affected if Cloudmere Hosting goes down, and who owns them?")
    nodes = {"Cloudmere Hosting", *outage.answer} | {o for os_ in outage.details["owners"].values() for o in os_}
    draw_graph(p.kg, docs_dir / "impact_cloudmere_outage.png", highlight=nodes, edge_filter={"DEPENDS_ON", "OWNS"},
               title="Impact subgraph: what breaks if Cloudmere Hosting goes down, and who owns it")
    draw_metrics(qa, ext, docs_dir / "metrics.png")
    results = {"graph_stats": p.kg.stats(), "extraction": {k: v for k, v in ext.items()}, "qa": qa,
               "example_answer": outage.to_dict(), "exports": {k: str(v.relative_to(PACKAGE_ROOT)) if v.is_relative_to(PACKAGE_ROOT) else str(v) for k, v in paths.items()}}
    (out_dir / "results.json").write_text(json.dumps(results, indent=1, default=list), encoding="utf-8")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kgrag", description="Knowledge Graph Builder + GraphRAG Q&A")
    ap.add_argument("--llm", action="store_true", help="use Claude (needs ANTHROPIC_API_KEY) instead of offline rules")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats", help="build the graph and print statistics")
    a = sub.add_parser("ask", help="ask a question")
    a.add_argument("question")
    a.add_argument("--baseline", action="store_true", help="also show the TF-IDF RAG baseline answer")
    a.add_argument("--json", action="store_true")
    e = sub.add_parser("export", help="write Cypher / GraphML / JSON")
    e.add_argument("--out", default=str(PACKAGE_ROOT / "outputs"))
    sub.add_parser("evaluate", help="extraction P/R/F1 and QA EM/F1 vs baseline")
    d = sub.add_parser("demo", help="run everything: exports, metrics, PNGs, results.json")
    d.add_argument("--out", default=str(PACKAGE_ROOT / "outputs"))
    d.add_argument("--docs", default=str(PACKAGE_ROOT / "docs"))
    args = ap.parse_args(argv)

    if args.cmd == "demo":
        r = run_demo(Path(args.out), Path(args.docs), args.llm)
        print(json.dumps({"graph": r["graph_stats"], "extraction": r["extraction"]["overall"],
                          "qa_overall": r["qa"]["overall"], "qa_multi_hop": r["qa"]["multi_hop"]}, indent=1))
        return 0
    p = build(use_llm=args.llm)
    if args.cmd == "stats":
        print(json.dumps(p.kg.stats(), indent=1))
    elif args.cmd == "ask":
        ans = p.qa.ask(args.question)
        if args.json:
            print(json.dumps(ans.to_dict(), indent=1))
        else:
            _print_answer(ans)
        if args.baseline:
            b = p.baseline.answer(args.question)
            print(f"\nBaseline (TF-IDF top-5 sentences, any entity type): {b.answer}")
    elif args.cmd == "export":
        for k, v in export_all(p.kg, args.out).items():
            print(f"{k}: {v}")
    elif args.cmd == "evaluate":
        ext = extraction_report(p.kg.triples(), load_gold_triples())
        qa = qa_report(load_questions(), p.qa, p.baseline)
        print("Extraction:", json.dumps(ext["overall"]))
        for k in ("single_hop", "multi_hop", "overall"):
            print(f"QA {k}:", json.dumps(qa[k]))
        for r in qa["rows"]:
            flag = "OK " if r["graph_em"] else "ERR"
            print(f"  {flag} {r['id']} hops={r['hops']} graphF1={r['graph_f1']:.2f} baseF1={r['baseline_f1']:.2f}  {r['question']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
