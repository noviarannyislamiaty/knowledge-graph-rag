"""Graph visualisations (matplotlib, headless)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .graph import KnowledgeGraph  # noqa: E402

TYPE_COLORS = {"PERSON": "#4C78A8", "TEAM": "#F58518", "SYSTEM": "#54A24B", "VENDOR": "#B279A2", "UNKNOWN": "#9D9D9D"}
REL_COLORS = {"OWNS": "#F58518", "DEPENDS_ON": "#E45756", "WORKS_ON": "#54A24B",
              "REPORTS_TO": "#4C78A8", "MEMBER_OF": "#9D9D9D", "LEADS": "#72B7B2"}


def _dep_height(g: nx.MultiDiGraph, node: str, seen: frozenset = frozenset()) -> int:
    """Longest DEPENDS_ON chain below a node (vendors = 0)."""
    nxt = [v for _, v, k in g.out_edges(node, keys=True) if k == "DEPENDS_ON" and v not in seen]
    return 1 + max((_dep_height(g, v, seen | {node}) for v in nxt), default=-1) if nxt else 0


def _layout(g: nx.MultiDiGraph) -> dict:
    """Layered layout: people | teams | systems (sub-columns by dependency depth) | vendors."""
    cols: dict[float, list[str]] = {}
    for n, d in g.nodes(data=True):
        t = d.get("type", "UNKNOWN")
        if t == "SYSTEM":
            x = 3.3 - 0.55 * min(_dep_height(g, n), 3)
        else:
            x = {"PERSON": 0.0, "TEAM": 0.9, "VENDOR": 3.9}.get(t, 4.3)
        cols.setdefault(x, []).append(n)
    pos = {}
    for x, nodes in cols.items():
        nodes = sorted(nodes)
        for i, n in enumerate(nodes):
            jitter = 0.13 if (x == 0.0 and i % 2) else 0.0
            pos[n] = (x + jitter, 1 - (i + 0.5) / len(nodes))
    return pos


def draw_graph(kg: KnowledgeGraph, path: Path | str, highlight: set[str] | None = None,
               title: str = "Knowledge graph", edge_filter: set[str] | None = None) -> Path:
    g = kg.g
    if highlight is not None:
        g = g.subgraph(highlight).copy()
    pos = _layout(g)
    fig, ax = plt.subplots(figsize=(15, 10), dpi=110)
    for rel, color in REL_COLORS.items():
        if edge_filter and rel not in edge_filter:
            continue
        edges = [(u, v) for u, v, k in g.edges(keys=True) if k == rel]
        nx.draw_networkx_edges(g, pos, edgelist=edges, edge_color=color, ax=ax, width=1.6, alpha=0.75,
                               arrows=True, arrowsize=12, connectionstyle="arc3,rad=0.12",
                               node_size=1400, min_source_margin=8, min_target_margin=12)
    colors = [TYPE_COLORS.get(d.get("type"), "#999") for _, d in g.nodes(data=True)]
    nx.draw_networkx_nodes(g, pos, node_color=colors, node_size=1400, ax=ax, edgecolors="white", linewidths=1.5)
    nx.draw_networkx_labels(g, pos, labels={n: n.replace(" ", "\n", 1) for n in g.nodes}, font_size=7.5, ax=ax)
    handles = [Patch(color=c, label=t.title()) for t, c in TYPE_COLORS.items() if t != "UNKNOWN"]
    handles += [Line2D([0], [0], color=c, lw=2, label=r) for r, c in REL_COLORS.items()
                if not edge_filter or r in edge_filter]
    ax.legend(handles=handles, loc="lower center", ncol=10, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
    ax.set_title(title, fontsize=13)
    ax.axis("off")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def draw_metrics(qa: dict, extraction: dict, path: Path | str) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=110)
    groups = ["single_hop", "multi_hop", "overall"]
    x = range(len(groups))
    w = 0.38
    g_f1 = [qa[k]["graph_f1"] for k in groups]
    b_f1 = [qa[k]["baseline_f1"] for k in groups]
    ax = axes[0]
    ax.bar([i - w / 2 for i in x], g_f1, w, label="GraphRAG (graph traversal)", color="#4C78A8")
    ax.bar([i + w / 2 for i in x], b_f1, w, label="TF-IDF RAG baseline", color="#BAB0AC")
    for i in x:
        ax.text(i - w / 2, g_f1[i] + 0.02, f"{g_f1[i]:.2f}", ha="center", fontsize=9)
        ax.text(i + w / 2, b_f1[i] + 0.02, f"{b_f1[i]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(list(x), [f"{k.replace('_', '-')}\n(n={qa[k]['n']})" for k in groups])
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("Answer F1 (set-based)")
    ax.set_title("Q&A: answer F1")
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    o = extraction["overall"]
    vals = [o["precision"], o["recall"], o["f1"]]
    ax.bar(["Precision", "Recall", "F1"], vals, color="#54A24B")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Triple extraction vs gold (n={o['tp'] + o['fn']})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
