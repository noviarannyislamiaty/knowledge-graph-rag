"""Optional Anthropic Claude adapter (model ``claude-sonnet-5-5``).

Only used when ANTHROPIC_API_KEY is set and the user passes ``--llm``. It is never
called by the test suite; the parsing/validation helpers below are pure functions
and are unit-tested offline.

* ``extract_triples``: asks Claude for JSON triples per document chunk; output is
  validated against ``RELATION_SCHEMA`` and resolved to canonical entities, so the
  graph keeps the same guarantees (typed edges + provenance) as the rule extractor.
* ``write_answer``: rewrites a template answer as fluent prose grounded ONLY in the
  graph facts that the traversal returned.
"""
from __future__ import annotations

import json
import os
import re

from . import RELATION_SCHEMA
from .corpus import Sentence
from .entities import Entity, EntityResolver
from .extract import Triple

MODEL_ID = "claude-sonnet-5-5"

EXTRACTION_SYSTEM = (
    "You extract a knowledge graph from internal engineering documents. "
    "Entity types: PERSON, TEAM, SYSTEM, VENDOR. Relations (subject -> object): "
    "OWNS (TEAM|PERSON -> SYSTEM), DEPENDS_ON (SYSTEM -> SYSTEM|VENDOR), WORKS_ON (PERSON -> SYSTEM), "
    "REPORTS_TO (PERSON -> PERSON), MEMBER_OF (PERSON -> TEAM), LEADS (PERSON -> TEAM). "
    "Only extract facts that the text states as currently true (skip negated, planned or hypothetical ones). "
    "Resolve pronouns and short names to full names. Return ONLY a JSON array of objects with keys "
    "subject, subject_type, relation, object, object_type, sentence_index."
)


def api_key_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def parse_llm_triples(raw: str, sents: list[Sentence], resolver: EntityResolver) -> list[Triple]:
    """Parse + validate Claude's JSON output. Unknown entities are added to the resolver."""
    m = re.search(r"\[.*\]", raw, re.DOTALL)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    by_index = {s.index: s for s in sents}
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        rel = str(it.get("relation", "")).upper()
        if rel not in RELATION_SCHEMA:
            continue
        names = []
        for role in ("subject", "object"):
            surface = str(it.get(role, "")).strip()
            ent = resolver.resolve(surface)
            if ent is None and surface:
                ent = Entity(surface, str(it.get(f"{role}_type", "UNKNOWN")).upper())
                resolver.add(ent)
            names.append(ent)
        s_ent, o_ent = names
        if s_ent is None or o_ent is None:
            continue
        s_types, o_types = RELATION_SCHEMA[rel]
        if s_ent.type not in s_types or o_ent.type not in o_types:
            continue
        sent = by_index.get(it.get("sentence_index"))
        if sent is None:
            continue
        out.append(Triple(s_ent.name, rel, o_ent.name, sent.doc_id, sent.index, sent.text, "llm"))
    return out


class ClaudeAdapter:
    def __init__(self, model: str = MODEL_ID, client=None):
        if client is None:
            if not api_key_available():
                raise RuntimeError("ANTHROPIC_API_KEY is not set; use the offline (rules) mode instead.")
            import anthropic  # imported lazily: optional dependency

            client = anthropic.Anthropic()
        self.client = client
        self.model = model

    def _complete(self, system: str, user: str, max_tokens: int = 8000) -> str:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # server-side retry on another model if a request is declined
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        if resp.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    def extract_triples(self, sents: list[Sentence], resolver: EntityResolver) -> list[Triple]:
        out: list[Triple] = []
        docs: dict[str, list[Sentence]] = {}
        for s in sents:
            docs.setdefault(s.doc_id, []).append(s)
        for doc_sents in docs.values():
            numbered = "\n".join(f"[{s.index}] {s.text}" for s in doc_sents)
            raw = self._complete(EXTRACTION_SYSTEM, f"Known entities: {sorted(resolver.entities)}\n\n{numbered}")
            out.extend(parse_llm_triples(raw, doc_sents, resolver))
        return out

    def write_answer(self, question: str, facts: list[str], draft: str) -> str:
        system = ("Answer the question in 1-3 sentences using ONLY the listed graph facts. "
                  "If the facts are insufficient, say so. Do not invent systems, people or vendors.")
        user = f"Question: {question}\nGraph facts:\n- " + "\n- ".join(facts) + f"\nDraft answer: {draft}"
        text = self._complete(system, user, max_tokens=1024).strip()
        return text or draft
