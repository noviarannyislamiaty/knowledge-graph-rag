import json

import pytest
from fastapi.testclient import TestClient

from kgrag import cli
from kgrag.api import app
from kgrag.corpus import Sentence
from kgrag.llm import ClaudeAdapter, api_key_available, parse_llm_triples

client = TestClient(app)


def test_api_health_and_stats():
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/stats").json()["nodes"] > 30


def test_api_ask_with_baseline():
    r = client.post("/ask", json={"question": "Which systems would be affected if Quarrytel SMS goes down?",
                                  "include_baseline": True})
    assert r.status_code == 200
    body = r.json()
    assert set(body["answer"]) == {"Drift Notifications", "Harbor Scheduler"}
    assert body["citations"] and "baseline" in body


def test_api_validation_and_entity_lookup():
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.get("/entities/atlas").json()["name"] == "Atlas Billing"
    assert client.get("/entities/unknown-thing").status_code == 404


def test_llm_adapter_requires_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert not api_key_available()
    with pytest.raises(RuntimeError):
        ClaudeAdapter()


def test_parse_llm_output_validates_and_resolves(resolver):
    sents = [Sentence("doc99", 0, "The ledger runs on Cloudmere."), Sentence("doc99", 1, "x")]
    raw = "Here you go:\n" + json.dumps([
        {"subject": "cobalt", "relation": "depends_on", "object": "Cloudmere", "sentence_index": 0},
        {"subject": "Cloudmere Hosting", "relation": "OWNS", "object": "Cobalt Ledger", "sentence_index": 0},
        {"subject": "Cobalt Ledger", "relation": "LIKES", "object": "Atlas", "sentence_index": 0},
        {"subject": "Atlas", "relation": "DEPENDS_ON", "object": "Cobalt", "sentence_index": 7},
    ])
    got = parse_llm_triples(raw, sents, resolver)
    assert [(t.key, t.method, t.doc_id) for t in got] == [
        (("Cobalt Ledger", "DEPENDS_ON", "Cloudmere Hosting"), "llm", "doc99")]
    assert parse_llm_triples("not json", sents, resolver) == []


def test_llm_adapter_with_fake_client(resolver):
    class _Block:
        type = "text"
        text = '[{"subject": "Atlas", "relation": "DEPENDS_ON", "object": "Vendrix", "sentence_index": 0}]'

    class _Resp:
        stop_reason = "end_turn"
        content = [_Block()]

    class _Msgs:
        def create(self, **kw):
            assert kw["model"] == "claude-sonnet-5-5"
            return _Resp()

    class _Fake:
        class beta:  # noqa: N801
            messages = _Msgs()

    llm = ClaudeAdapter(client=_Fake())
    got = llm.extract_triples([Sentence("d", 0, "Atlas depends on Vendrix.")], resolver)
    assert got[0].key == ("Atlas Billing", "DEPENDS_ON", "Vendrix Payments")


def test_cli_ask_and_evaluate(capsys):
    assert cli.main(["ask", "Who does Tomas Reyes report to?"]) == 0
    out = capsys.readouterr().out
    assert "Farah Siddiqui" in out and "Citations:" in out
    assert cli.main(["evaluate"]) == 0
    assert "multi_hop" in capsys.readouterr().out


def test_cli_demo_writes_artifacts(tmp_path):
    out, docs = tmp_path / "out", tmp_path / "docs"
    r = cli.run_demo(out, docs)
    for f in ["graph.cypher", "graph.graphml", "graph.json", "results.json"]:
        assert (out / f).exists()
    for f in ["knowledge_graph.png", "impact_cloudmere_outage.png", "metrics.png"]:
        assert (docs / f).stat().st_size > 10_000
    assert r["qa"]["overall"]["n"] == 24
