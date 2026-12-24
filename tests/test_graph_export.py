import json

import networkx as nx

from kgrag.export import _cypher_str, export_all, from_json, to_cypher, to_json
from kgrag.extract import Triple
from kgrag.graph import KnowledgeGraph


def test_every_edge_has_provenance(pipeline):
    for _, _, d in pipeline.kg.g.edges(data=True):
        assert d["provenance"], "edge without provenance"
        for p in d["provenance"]:
            assert p["doc_id"].startswith("doc") and p["sentence"] and p["sentence_index"] >= 0


def test_duplicate_facts_merge_into_one_edge_with_multiple_sources(pipeline):
    prov = pipeline.kg.provenance("Beacon Gateway", "DEPENDS_ON", "Garnet Auth")
    assert len({p["doc_id"] for p in prov}) >= 2  # architecture doc + security review


def test_graph_is_typed_and_counts(pipeline):
    s = pipeline.kg.stats()
    assert s["node_types"]["SYSTEM"] == 10 and s["node_types"]["VENDOR"] == 6
    assert s["edges"] == len(pipeline.kg.triples())


def test_traverse_reverse_dependents(resolver):
    kg = KnowledgeGraph.build([Triple("Atlas Billing", "DEPENDS_ON", "Cobalt Ledger", "d", 0, "s"),
                               Triple("Cobalt Ledger", "DEPENDS_ON", "Cloudmere Hosting", "d", 1, "s")], resolver)
    tree = kg.traverse("Cloudmere Hosting", "DEPENDS_ON", reverse=True)
    assert tree == {"Cobalt Ledger": ("Cloudmere Hosting", 1), "Atlas Billing": ("Cobalt Ledger", 2)}


def test_cypher_export_is_merge_based_and_escaped(pipeline):
    cy = to_cypher(pipeline.kg)
    assert "CREATE CONSTRAINT" in cy
    assert cy.count("MERGE (n:Entity") == pipeline.kg.g.number_of_nodes()
    assert cy.count("MERGE (a)-[r:") == pipeline.kg.g.number_of_edges()
    assert "[r:DEPENDS_ON]" in cy and "r.sources = ['doc" in cy
    assert _cypher_str("O'Brien \\ x") == "'O\\'Brien \\\\ x'"  # quotes/backslashes escaped


def test_json_round_trip_and_graphml(pipeline, tmp_path):
    kg2 = from_json(json.loads(json.dumps(to_json(pipeline.kg))))
    assert kg2.triples() == pipeline.kg.triples()
    paths = export_all(pipeline.kg, tmp_path)
    g = nx.read_graphml(paths["graphml"])
    assert g.number_of_edges() == pipeline.kg.g.number_of_edges()
    edge = next(iter(g.edges(data=True)))
    assert json.loads(edge[2]["provenance"])[0]["doc_id"]
