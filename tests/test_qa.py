from kgrag.evaluate import answer_scores, load_gold_triples, load_questions, qa_report
from kgrag.extract import Triple
from kgrag.graph import KnowledgeGraph
from kgrag.qa import GraphQA


def test_vendor_outage_answers_systems_and_owners(pipeline):
    a = pipeline.qa.ask("Which systems would be affected if Cloudmere Hosting goes down, and who owns them?")
    assert a.template == "impact"
    assert set(a.answer) >= {"Cobalt Ledger", "Atlas Billing", "Harbor Scheduler", "Ember Search"}
    assert "Drift Notifications" not in a.answer
    assert a.details["owners"]["Harbor Scheduler"] == ["Logistics Team"]
    assert "Payments Team" in a.text


def test_citations_point_to_real_sentences(pipeline):
    a = pipeline.qa.ask("Who leads the team that owns Iris Analytics?")
    assert a.answer == ["Lucia Ferraro"]
    docs = {c["doc_id"] for c in a.citations}
    assert "doc09_data_platform" in docs and "doc01_org_chart" in docs
    assert all(c["sentence"] for c in a.citations)
    assert ("Lucia Ferraro", "LEADS", "Data Team") in a.path


def test_alias_and_lowercase_in_question(pipeline):
    a = pipeline.qa.ask("who owns garnet?")
    assert a.answer == ["Identity Team"]


def test_two_hop_management_chain(pipeline):
    a = pipeline.qa.ask("Who does Jonah Whitfield's manager report to?")
    assert a.answer == ["Rhea Castellanos"] and len(a.path) == 2


def test_team_level_vendor_question(pipeline):
    a = pipeline.qa.ask("Which vendors does the Platform Team depend on?")
    assert set(a.answer) == {"Lumafence Identity", "Cloudmere Hosting", "Postwick Mail", "Quarrytel SMS"}


def test_unknown_entity_and_fallback(pipeline):
    assert pipeline.qa.ask("Who owns Zebra Portal?").answer == []
    fb = pipeline.qa.ask("Tell me about Waymark Geodata")
    assert fb.template == "neighbourhood" and fb.citations


def test_answer_scores_set_semantics():
    assert answer_scores(["A", "B"], ["b", "a"]) == (1.0, 1.0)
    em, f1 = answer_scores(["A"], ["A", "B"])
    assert em == 0.0 and abs(f1 - 2 / 3) < 1e-9
    assert answer_scores([], ["A"]) == (0.0, 0.0)


def test_gold_answers_consistent_with_gold_graph(resolver):
    """Hand-written gold answers must be reproducible from the gold triples (label sanity check)."""
    kg = KnowledgeGraph.build([Triple(*t, doc_id="gold") for t in load_gold_triples()], resolver)
    qa = GraphQA(kg, resolver)
    for q in load_questions():
        assert answer_scores(qa.ask(q["question"]).answer, q["answer"])[0] == 1.0, q["id"]


def test_graph_beats_tfidf_baseline_on_multi_hop(pipeline):
    rep = qa_report(load_questions(), pipeline.qa, pipeline.baseline)
    assert rep["multi_hop"]["graph_f1"] >= 0.9
    assert rep["multi_hop"]["graph_f1"] - rep["multi_hop"]["baseline_f1"] >= 0.3
    assert rep["overall"]["n"] == 24


def test_baseline_retrieves_relevant_sentence(pipeline):
    hits = pipeline.baseline.retrieve("Who owns Garnet Auth?")
    assert any("Garnet Auth" in s.text for s in hits)
    assert pipeline.baseline.answer("Who owns Garnet Auth?", "TEAM").answer[0] == "Identity Team"
