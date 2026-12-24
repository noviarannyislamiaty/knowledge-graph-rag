"""Load the local synthetic corpus and split it into sentences."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import CORPUS_DIR

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass(frozen=True)
class Sentence:
    doc_id: str
    index: int
    text: str


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


def split_sentences(text: str) -> list[str]:
    """Split on line breaks and sentence punctuation; drop markdown headings markers."""
    out: list[str] = []
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if not line:
            continue
        out.extend(s.strip() for s in _SENT_SPLIT.split(line) if s.strip())
    return out


def load_corpus(corpus_dir: Path | str = CORPUS_DIR) -> list[Document]:
    docs = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        first = text.strip().splitlines()[0].lstrip("#").strip() if text.strip() else path.stem
        docs.append(Document(doc_id=path.stem, title=first, text=text))
    return docs


def sentences(docs: list[Document]) -> list[Sentence]:
    return [Sentence(d.doc_id, i, s) for d in docs for i, s in enumerate(split_sentences(d.text))]
