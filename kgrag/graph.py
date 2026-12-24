"""Knowledge graph construction (networkx MultiDiGraph) with per-edge provenance."""
from __future__ import annotations

from collections import deque
from typing import Iterable

import networkx as nx

from .corpus import Sentence
from .entities import EntityResolver
from .extract import Triple


class KnowledgeGraph:
    """Thin wrapper around ``nx.MultiDiGraph``.

    Nodes are canonical entity names with ``type``/``aliases``/``mentions`` attributes.
    Edges are keyed by relation name, so a (subject, relation, object) fact exists once;
    each edge carries a ``provenance`` list of {doc_id, sentence_index, sentence, method}.
    """

    def __init__(self, graph: nx.MultiDiGraph | None = None):
        self.g = graph if graph is not None else nx.MultiDiGraph()

    # ---------------------------------------------------------------- build
    @classmethod
    def build(cls, triples: Iterable[Triple], resolver: EntityResolver,
              sents: Iterable[Sentence] = ()) -> "KnowledgeGraph":
        kg = cls()
        for s in sents:  # register every entity mentioned in the corpus, even without relations
            for m in resolver.find_mentions(s.text):
                kg._add_node(m.entity.name, m.entity.type, m.entity.aliases, s.doc_id)
        for t in triples:
            for name in (t.subject, t.object):
                ent = resolver.entities.get(name)
                kg._add_node(name, ent.type if ent else "UNKNOWN", ent.aliases if ent else (), t.doc_id)
            kg.add_fact(t)
        return kg

    def _add_node(self, name, etype, aliases, doc_id):
        if name not in self.g:
            self.g.add_node(name, type=etype, aliases=list(aliases), mentions=[])
        if doc_id and doc_id not in self.g.nodes[name]["mentions"]:
            self.g.nodes[name]["mentions"].append(doc_id)

    def add_fact(self, t: Triple) -> None:
        prov = {"doc_id": t.doc_id, "sentence_index": t.sentence_index,
                "sentence": t.sentence, "method": t.method}
        if self.g.has_edge(t.subject, t.object, key=t.relation):
            plist = self.g.edges[t.subject, t.object, t.relation]["provenance"]
            if prov not in plist:
                plist.append(prov)
        else:
            self.g.add_edge(t.subject, t.object, key=t.relation, relation=t.relation, provenance=[prov])

    # ---------------------------------------------------------------- queries
    def node_type(self, name: str) -> str | None:
        return self.g.nodes[name]["type"] if name in self.g else None

    def triples(self) -> set[tuple[str, str, str]]:
        return {(u, k, v) for u, v, k in self.g.edges(keys=True)}

    def provenance(self, u: str, rel: str, v: str) -> list[dict]:
        return list(self.g.edges[u, v, rel]["provenance"]) if self.g.has_edge(u, v, key=rel) else []

    def out(self, node: str, rel: str) -> list[str]:
        if node not in self.g:
            return []
        return sorted(v for _, v, k in self.g.out_edges(node, keys=True) if k == rel)

    def inc(self, node: str, rel: str) -> list[str]:
        if node not in self.g:
            return []
        return sorted(u for u, _, k in self.g.in_edges(node, keys=True) if k == rel)

    def traverse(self, start: str, rel: str, reverse: bool = False, max_hops: int = 10):
        """BFS over one relation type. Returns {node: (parent, hops)} excluding the start node.

        reverse=False follows edges start->x (e.g. what start DEPENDS_ON);
        reverse=True follows edges x->start (e.g. what DEPENDS_ON start = impact set).
        """
        seen: dict[str, tuple[str, int]] = {}
        q = deque([(start, 0)])
        while q:
            node, d = q.popleft()
            if d >= max_hops:
                continue
            nbrs = self.inc(node, rel) if reverse else self.out(node, rel)
            for n in nbrs:
                if n != start and n not in seen:
                    seen[n] = (node, d + 1)
                    q.append((n, d + 1))
        return seen

    def stats(self) -> dict:
        rel_counts: dict[str, int] = {}
        for _, _, k in self.g.edges(keys=True):
            rel_counts[k] = rel_counts.get(k, 0) + 1
        type_counts: dict[str, int] = {}
        for _, d in self.g.nodes(data=True):
            type_counts[d["type"]] = type_counts.get(d["type"], 0) + 1
        return {"nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges(),
                "node_types": dict(sorted(type_counts.items())),
                "relations": dict(sorted(rel_counts.items())),
                "provenance_records": sum(len(d["provenance"]) for *_, d in self.g.edges(data=True))}
