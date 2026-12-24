"""GraphRAG-style question answering: question template -> entity linking -> graph traversal
-> answer set + supporting sentences (citations) taken from edge provenance."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .entities import EntityResolver
from .graph import KnowledgeGraph


@dataclass
class Answer:
    question: str
    template: str
    answer: list[str]
    text: str
    entity: str | None = None
    citations: list[dict] = field(default_factory=list)
    path: list[tuple[str, str, str]] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"question": self.question, "template": self.template, "entity": self.entity,
                "answer": self.answer, "text": self.text, "path": [list(p) for p in self.path],
                "citations": self.citations, "details": self.details}


def _join(items: list[str]) -> str:
    if not items:
        return "nothing"
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


class _Trace:
    """Collects the edges used to produce an answer, for citations."""

    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.edges: list[tuple[str, str, str]] = []

    def add(self, u: str, rel: str, v: str) -> None:
        if (u, rel, v) not in self.edges and self.kg.g.has_edge(u, v, key=rel):
            self.edges.append((u, rel, v))

    def add_bfs_path(self, node: str, tree: dict, rel: str, reverse: bool) -> None:
        while node in tree:
            parent, _ = tree[node]
            self.add(*((node, rel, parent) if reverse else (parent, rel, node)))
            node = parent

    def citations(self) -> list[dict]:
        out, seen = [], set()
        for u, rel, v in self.edges:
            for p in self.kg.provenance(u, rel, v)[:1]:  # first supporting sentence per edge
                key = (p["doc_id"], p["sentence_index"])
                if key not in seen:
                    seen.add(key)
                    out.append({"doc_id": p["doc_id"], "sentence_index": p["sentence_index"],
                                "sentence": p["sentence"], "supports": f"{u} -{rel}-> {v}"})
        return out


_DOWN = r"(?:goes|went|is|were|was) (?:down|offline|unavailable)"
TEMPLATES: list[tuple[str, re.Pattern]] = [(name, re.compile(p, re.IGNORECASE)) for name, p in [
    ("leads_of_impacted", rf"who leads the teams? that owns? (?:the )?(?:systems?|services?) (?:that would be )?(?:affected|impacted) if (?P<e>.+?) {_DOWN}"),
    ("teams_impacted", rf"which teams? (?:would|will|could) be (?:affected|impacted) if (?P<e>.+?) {_DOWN}"),
    ("impact", rf"(?:which|what) (?:systems|services) (?:would|will|could) be (?:affected|impacted) if (?P<e>.+?) {_DOWN}"),
    ("impact", rf"what (?:breaks|fails) if (?P<e>.+?) {_DOWN}"),
    ("direct_dependents", r"which (?:systems|services) depend directly on (?P<e>.+?)\s*\??$"),
    ("people_on_dependents", r"who works on (?:the )?(?:systems|services) that depend on (?P<e>.+?)\s*\??$"),
    ("people_on_owned", r"who works on (?:the )?(?:systems|services) owned by (?P<e>.+?)\s*\??$"),
    ("owner_of_worked", r"which teams? owns? the (?:systems|services) that (?P<e>.+?) works? on\s*\??$"),
    ("lead_of_owner", r"who leads the team that owns (?P<e>.+?)\s*\??$"),
    ("vendors", r"which vendors? does (?P<e>.+?) (?:ultimately |transitively )?depend on\s*\??$"),
    ("dependencies", r"what does (?P<e>.+?) (?:ultimately |transitively )?depend on\s*\??$"),
    ("manager_of_manager", r"who does (?P<e>.+?)['\u2019]s manager report to\s*\??$"),
    ("reports_to", r"who does (?P<e>.+?) report to\s*\??$"),
    ("reports_to", r"who is (?P<e>.+?)['\u2019]s manager\s*\??$"),
    ("owner", r"who owns (?P<e>.+?)\s*\??$"),
    ("workers", r"who works on (?P<e>.+?)\s*\??$"),
    ("members", r"who (?:is|are) (?:in|on|members? of) (?P<e>.+?)\s*\??$"),
]]


class GraphQA:
    def __init__(self, kg: KnowledgeGraph, resolver: EntityResolver, writer: Callable | None = None):
        self.kg, self.resolver = kg, resolver
        self.writer = writer  # optional LLM answer writer: (question, facts) -> str

    # ------------------------------------------------------------ linking
    def link(self, surface: str) -> str | None:
        ent = self.resolver.resolve(surface)
        if ent is None:
            ms = self.resolver.find_mentions(surface)
            ent = ms[0].entity if ms else None
        return ent.name if ent is not None and ent.name in self.kg.g else None

    # ------------------------------------------------------------ helpers
    def _impact(self, e: str, tr: _Trace) -> list[str]:
        tree = self.kg.traverse(e, "DEPENDS_ON", reverse=True)
        systems = [n for n in tree if self.kg.node_type(n) == "SYSTEM"]
        for s in systems:
            tr.add_bfs_path(s, tree, "DEPENDS_ON", reverse=True)
        return systems

    def _owners(self, systems: list[str], tr: _Trace) -> dict[str, list[str]]:
        owners = {}
        for s in systems:
            owners[s] = self.kg.inc(s, "OWNS")
            for o in owners[s]:
                tr.add(o, "OWNS", s)
        return owners

    def _start_systems(self, e: str, tr: _Trace) -> list[str]:
        t = self.kg.node_type(e)
        if t == "TEAM":
            out = self.kg.out(e, "OWNS")
            for s in out:
                tr.add(e, "OWNS", s)
            return out
        if t == "PERSON":
            out = self.kg.out(e, "WORKS_ON")
            for s in out:
                tr.add(e, "WORKS_ON", s)
            return out
        return [e]

    def _deps(self, starts: list[str], tr: _Trace) -> list[str]:
        result: list[str] = []
        for s in starts:
            tree = self.kg.traverse(s, "DEPENDS_ON")
            for n in tree:
                tr.add_bfs_path(n, tree, "DEPENDS_ON", reverse=False)
                if n not in result and n not in starts:
                    result.append(n)
        return result

    # ------------------------------------------------------------ main entry
    def ask(self, question: str) -> Answer:
        q = question.strip()
        for name, pat in TEMPLATES:
            m = pat.search(q)
            if not m:
                continue
            e = self.link(m.group("e"))
            if e is None:
                return Answer(q, name, [], f"I could not find '{m.group('e').strip()}' in the knowledge graph.")
            tr = _Trace(self.kg)
            ans, text, details = getattr(self, f"_t_{name}")(e, tr)
            facts = [f"{u} {r} {v}" for u, r, v in tr.edges]
            if self.writer is not None and ans:
                text = self.writer(q, facts, text)
            return Answer(q, name, ans, text, e, tr.citations(), tr.edges, details)
        return self._fallback(q)

    def _fallback(self, q: str) -> Answer:
        """No template matched: return the 1-hop neighbourhood of every linked entity as context."""
        ents = []
        for mnt in self.resolver.find_mentions(q):
            if mnt.entity.name in self.kg.g and mnt.entity.name not in ents:
                ents.append(mnt.entity.name)
        if not ents:
            return Answer(q, "unsupported", [], "No known entity found in the question.")
        tr = _Trace(self.kg)
        for e in ents:
            for u, v, k in list(self.kg.g.out_edges(e, keys=True)) + list(self.kg.g.in_edges(e, keys=True)):
                tr.add(u, k, v)
        facts = [f"{u} {r} {v}" for u, r, v in tr.edges]
        text = "No question template matched. Known facts about " + _join(ents) + ": " + "; ".join(facts) + "."
        if self.writer is not None:
            text = self.writer(q, facts, text)
        return Answer(q, "neighbourhood", [], text, ents[0], tr.citations(), tr.edges)

    # ------------------------------------------------------------ templates
    def _t_impact(self, e, tr):
        systems = self._impact(e, tr)
        owners = self._owners(systems, tr)
        parts = [f"{s} (owner: {_join(owners[s]) if owners[s] else 'unknown'})" for s in systems]
        text = (f"If {e} goes down, {len(systems)} system(s) are affected directly or transitively: "
                + (", ".join(parts) if parts else "none") + ".")
        return systems, text, {"owners": owners}

    def _t_teams_impacted(self, e, tr):
        systems = self._impact(e, tr)
        owners = self._owners(systems, tr)
        teams = []
        for s in systems:
            for o in owners[s]:
                if o not in teams:
                    teams.append(o)
        return teams, f"If {e} goes down, the impacted teams are {_join(teams)} (via {_join(systems)}).", {"systems": systems}

    def _t_leads_of_impacted(self, e, tr):
        teams, _, det = self._t_teams_impacted(e, tr)
        leads = []
        for t in teams:
            for p in self.kg.inc(t, "LEADS"):
                tr.add(p, "LEADS", t)
                if p not in leads:
                    leads.append(p)
        return leads, f"If {e} goes down, notify {_join(leads)} (leads of {_join(teams)}).", det

    def _t_direct_dependents(self, e, tr):
        deps = [s for s in self.kg.inc(e, "DEPENDS_ON")]
        for s in deps:
            tr.add(s, "DEPENDS_ON", e)
        return deps, f"Systems that depend directly on {e}: {_join(deps)}.", {}

    def _t_people_on_dependents(self, e, tr):
        systems = self._impact(e, tr)
        people = []
        for s in systems:
            for p in self.kg.inc(s, "WORKS_ON"):
                tr.add(p, "WORKS_ON", s)
                if p not in people:
                    people.append(p)
        return people, f"{_join(people)} work on systems that depend on {e} ({_join(systems)}).", {"systems": systems}

    def _t_people_on_owned(self, e, tr):
        systems = self._start_systems(e, tr)
        people = []
        for s in systems:
            for p in self.kg.inc(s, "WORKS_ON"):
                tr.add(p, "WORKS_ON", s)
                if p not in people:
                    people.append(p)
        return people, f"{_join(people)} work on systems owned by {e} ({_join(systems)}).", {"systems": systems}

    def _t_owner_of_worked(self, e, tr):
        systems = self._start_systems(e, tr)
        owners = self._owners(systems, tr)
        teams = []
        for s in systems:
            for o in owners[s]:
                if o not in teams:
                    teams.append(o)
        return teams, f"{e} works on {_join(systems)}, owned by {_join(teams)}.", {"systems": systems}

    def _t_lead_of_owner(self, e, tr):
        owners = self._owners([e], tr)[e]
        leads = []
        for t in owners:
            for p in self.kg.inc(t, "LEADS"):
                tr.add(p, "LEADS", t)
                leads.append(p)
        return leads, f"{e} is owned by {_join(owners)}, which is led by {_join(leads)}.", {"owners": owners}

    def _t_vendors(self, e, tr):
        deps = self._deps(self._start_systems(e, tr), tr)
        vendors = [d for d in deps if self.kg.node_type(d) == "VENDOR"]
        return vendors, f"{e} depends (directly or transitively) on these vendors: {_join(vendors)}.", {"all_dependencies": deps}

    def _t_dependencies(self, e, tr):
        deps = self._deps(self._start_systems(e, tr), tr)
        return deps, f"{e} depends (directly or transitively) on {_join(deps)}.", {}

    def _t_manager_of_manager(self, e, tr):
        out = []
        for m in self.kg.out(e, "REPORTS_TO"):
            tr.add(e, "REPORTS_TO", m)
            for mm in self.kg.out(m, "REPORTS_TO"):
                tr.add(m, "REPORTS_TO", mm)
                out.append(mm)
        return out, f"{e}'s manager reports to {_join(out)}.", {}

    def _t_reports_to(self, e, tr):
        out = self.kg.out(e, "REPORTS_TO")
        for m in out:
            tr.add(e, "REPORTS_TO", m)
        return out, f"{e} reports to {_join(out)}.", {}

    def _t_owner(self, e, tr):
        owners = self._owners([e], tr)[e]
        return owners, f"{e} is owned by {_join(owners)}.", {}

    def _t_workers(self, e, tr):
        people = self.kg.inc(e, "WORKS_ON")
        for p in people:
            tr.add(p, "WORKS_ON", e)
        return people, f"{_join(people)} work on {e}.", {}

    def _t_members(self, e, tr):
        people = self.kg.inc(e, "MEMBER_OF")
        for p in people:
            tr.add(p, "MEMBER_OF", e)
        return people, f"Members of {e}: {_join(people)}.", {}
