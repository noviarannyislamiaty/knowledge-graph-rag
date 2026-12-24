"""One-call pipeline: corpus -> extraction -> graph -> QA engine + baseline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import CORPUS_DIR, DATA_DIR
from .baseline import TfidfRAG
from .corpus import Sentence, load_corpus, sentences
from .entities import EntityResolver
from .extract import Triple, extract_triples
from .graph import KnowledgeGraph
from .qa import GraphQA


@dataclass
class Pipeline:
    resolver: EntityResolver
    sentences: list[Sentence]
    triples: list[Triple]
    kg: KnowledgeGraph
    qa: GraphQA
    baseline: TfidfRAG


def build(corpus_dir: Path | str = CORPUS_DIR, entities_path: Path | str = DATA_DIR / "entities.json",
          use_llm: bool = False) -> Pipeline:
    resolver = EntityResolver.from_json(entities_path)
    sents = sentences(load_corpus(corpus_dir))
    writer = None
    if use_llm:
        from .llm import ClaudeAdapter
        llm = ClaudeAdapter()
        triples = llm.extract_triples(sents, resolver)
        writer = llm.write_answer
    else:
        triples = extract_triples(sents, resolver)
    kg = KnowledgeGraph.build(triples, resolver, sents)
    return Pipeline(resolver, sents, triples, kg, GraphQA(kg, resolver, writer), TfidfRAG(sents, resolver))
