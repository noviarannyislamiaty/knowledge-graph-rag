"""Plain vector-RAG baseline: TF-IDF sentence retrieval + extractive reader.

The reader is deliberately generous: it is told the expected answer *type* (oracle),
then returns every entity of that type found in the top-k retrieved sentences,
excluding entities named in the question. No graph, no multi-hop reasoning.
"""
from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .corpus import Sentence
from .entities import EntityResolver


@dataclass
class BaselineAnswer:
    answer: list[str]
    retrieved: list[Sentence]


class TfidfRAG:
    def __init__(self, sents: list[Sentence], resolver: EntityResolver, k: int = 5):
        self.sents, self.resolver, self.k = sents, resolver, k
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.matrix = self.vec.fit_transform([s.text for s in sents])

    def retrieve(self, question: str, k: int | None = None) -> list[Sentence]:
        scores = linear_kernel(self.vec.transform([question]), self.matrix).ravel()
        order = scores.argsort()[::-1][: k or self.k]
        return [self.sents[i] for i in order if scores[i] > 0]

    def answer(self, question: str, answer_type: str = "ANY", k: int | None = None) -> BaselineAnswer:
        q_ents = {m.entity.name for m in self.resolver.find_mentions(question)}
        hits = self.retrieve(question, k)
        out: list[str] = []
        for s in hits:
            for m in self.resolver.find_mentions(s.text):
                e = m.entity
                if e.name in q_ents or e.name in out:
                    continue
                if answer_type == "ANY" or e.type == answer_type:
                    out.append(e.name)
        return BaselineAnswer(out, hits)
