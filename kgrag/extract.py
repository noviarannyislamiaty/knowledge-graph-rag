"""Deterministic (offline) relation extraction.

Pipeline per sentence:
  1. gazetteer NER + entity resolution (``EntityResolver.find_mentions``)
  2. trigger-phrase detection (active / passive verb phrases -> relation + direction)
  3. argument attachment: nearest coordinated group of mentions on each side of
     the trigger (handles "A, B and C"), with a fallback to the sentence subject
     for chained clauses ("X leads T and reports to Y")
  4. negation filter ("no longer depends on") and type-constraint filter
     from ``RELATION_SCHEMA``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import RELATION_SCHEMA
from .corpus import Sentence
from .entities import EntityResolver, Mention

# (phrase regex, relation, direction) ; direction "fwd": left->right, "rev": right->left
TRIGGERS: list[tuple[str, str, str]] = [
    (r"(?:is|are) owned by", "OWNS", "rev"),
    (r"(?:is|are) maintained by", "OWNS", "rev"),
    (r"(?:is|are) (?:led|headed) by", "LEADS", "rev"),
    (r"(?:is|are) managed by", "REPORTS_TO", "fwd"),
    (r"(?:(?:is|are) )?used by", "DEPENDS_ON", "rev"),
    (r"owns|maintains|(?:is|are) responsible for", "OWNS", "fwd"),
    (r"leads|heads", "LEADS", "fwd"),
    (r"depends on|depend on|relies on|rely on|uses|calls|runs on|(?:is|are) hosted on", "DEPENDS_ON", "fwd"),
    (r"works on|work on|contributes to", "WORKS_ON", "fwd"),
    (r"reports to|report to", "REPORTS_TO", "fwd"),
    (r"manages", "REPORTS_TO", "rev"),
    (r"(?:is a member|are members) of", "MEMBER_OF", "fwd"),
]
_TRIGGER_RE = re.compile(
    "|".join(f"(?P<t{i}>\\b(?:{p})\\b)" for i, (p, _, _) in enumerate(TRIGGERS)), re.IGNORECASE
)
_NEGATION_RE = re.compile(r"\b(not|no longer|never|n't|cannot)\b\s*(\w+\s*){0,1}$", re.IGNORECASE)
_CONNECTOR_RE = re.compile(r"^[\s,\u2014-]*(?:(?:and|or|as well as|both|the)[\s,]*)*$", re.IGNORECASE)
_CLAUSE_BREAK_RE = re.compile(r"[;.:]|\b(while|but|whereas|so|because)\b", re.IGNORECASE)
MAX_GAP_WORDS = 5


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str
    doc_id: str = ""
    sentence_index: int = -1
    sentence: str = ""
    method: str = "rules"

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.subject, self.relation, self.object)


@dataclass(frozen=True)
class _Trig:
    start: int
    end: int
    relation: str
    direction: str


def find_triggers(text: str) -> list[_Trig]:
    out = []
    for m in _TRIGGER_RE.finditer(text):
        idx = int(m.lastgroup[1:])
        _, rel, direction = TRIGGERS[idx]
        out.append(_Trig(m.start(), m.end(), rel, direction))
    return out


def _gap_ok(gap: str, max_words: int = MAX_GAP_WORDS) -> bool:
    if _CLAUSE_BREAK_RE.search(gap):
        return False
    return len(re.findall(r"[\w-]+", gap)) <= max_words


def _left_group(text: str, ms: list[Mention], trig_start: int) -> list[Mention]:
    if not ms:
        return []
    last = ms[-1]
    if not _gap_ok(text[last.end:trig_start]):
        return []
    group = [last]
    for prev in reversed(ms[:-1]):
        if _CONNECTOR_RE.match(text[prev.end:group[0].start]):
            group.insert(0, prev)
        else:
            break
    return group


def _right_group(text: str, ms: list[Mention], trig_end: int) -> list[Mention]:
    if not ms:
        return []
    first = ms[0]
    if not _gap_ok(text[trig_end:first.start], max_words=3):
        return []
    group = [first]
    for nxt in ms[1:]:
        if _CONNECTOR_RE.match(text[group[-1].end:nxt.start]):
            group.append(nxt)
        else:
            break
    return group


def _sentence_subject(text: str, ms: list[Mention], before: int) -> list[Mention]:
    """First coordinated mention group of the sentence (clause subject), if it starts the sentence."""
    early = [m for m in ms if m.end <= before]
    if not early or len(re.findall(r"[\w-]+", text[: early[0].start])) > 2:
        return []
    group = [early[0]]
    for nxt in early[1:]:
        if _CONNECTOR_RE.match(text[group[-1].end:nxt.start]):
            group.append(nxt)
        else:
            break
    return group


def _typed_pairs(subjects, objects, relation):
    s_types, o_types = RELATION_SCHEMA[relation]
    return [
        (s.entity.name, o.entity.name)
        for s in subjects
        for o in objects
        if s.entity.type in s_types and o.entity.type in o_types and s.entity.name != o.entity.name
    ]


def extract_from_sentence(sent: Sentence, resolver: EntityResolver) -> list[Triple]:
    text = sent.text
    mentions = resolver.find_mentions(text)
    trigs = find_triggers(text)
    triples: list[Triple] = []
    for i, t in enumerate(trigs):
        if _NEGATION_RE.search(text[max(0, t.start - 25):t.start]):
            continue
        lb = trigs[i - 1].end if i > 0 else 0
        rb = trigs[i + 1].start if i + 1 < len(trigs) else len(text)
        left_ms = [m for m in mentions if m.start >= lb and m.end <= t.start]
        right_ms = [m for m in mentions if m.start >= t.end and m.end <= rb]
        right = _right_group(text, right_ms, t.end)
        if not right:
            continue
        for left in (_left_group(text, left_ms, t.start), _sentence_subject(text, mentions, t.start)):
            if not left:
                continue
            subj, obj = (left, right) if t.direction == "fwd" else (right, left)
            pairs = _typed_pairs(subj, obj, t.relation)
            if pairs:
                triples.extend(
                    Triple(s, t.relation, o, sent.doc_id, sent.index, text, "rules") for s, o in pairs
                )
                break
    return triples


def extract_triples(sents: list[Sentence], resolver: EntityResolver) -> list[Triple]:
    out: list[Triple] = []
    for s in sents:
        out.extend(extract_from_sentence(s, resolver))
    return out
