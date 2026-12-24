from kgrag.corpus import Sentence, split_sentences
from kgrag.entities import EntityResolver, normalize
from kgrag.evaluate import extraction_report, load_gold_triples
from kgrag.extract import extract_from_sentence, find_triggers


def _ex(resolver, text):
    return {t.key for t in extract_from_sentence(Sentence("t", 0, text), resolver)}


def test_split_sentences_strips_headings_and_splits():
    out = split_sentences("# Title\nA is here. B is there.\n\nC — D")
    assert out == ["Title", "A is here.", "B is there.", "C — D"]


def test_normalize_handles_case_articles_possessive():
    assert normalize("The Payments Team's") == "payments team"
    assert normalize("  GARNET   auth ") == "garnet auth"


def test_resolver_aliases_and_case(resolver):
    assert resolver.resolve("atlas").name == "Atlas Billing"
    assert resolver.resolve("the PAYMENTS squad").name == "Payments Team"
    assert resolver.resolve("Jonah").name == "Jonah Whitfield"
    assert resolver.resolve("Nonexistent Corp") is None


def test_mentions_prefer_longest_match_and_possessive(resolver):
    ms = resolver.find_mentions("Jonah Whitfield's manager uses Vendrix Payments, not the payments team.")
    assert [m.entity.name for m in ms] == ["Jonah Whitfield", "Vendrix Payments", "Payments Team"]


def test_active_relation(resolver):
    assert _ex(resolver, "Atlas Billing depends on Vendrix Payments for card processing.") == {
        ("Atlas Billing", "DEPENDS_ON", "Vendrix Payments")}


def test_passive_relation_is_reversed(resolver):
    assert _ex(resolver, "Garnet Auth is maintained by the Identity Team.") == {
        ("Identity Team", "OWNS", "Garnet Auth")}
    assert _ex(resolver, "The Identity Team is led by Dalia Haddad.") == {
        ("Dalia Haddad", "LEADS", "Identity Team")}


def test_coordinated_objects_and_subjects(resolver):
    got = _ex(resolver, "Harbor Scheduler depends on Juniper Inventory, Drift Notifications and Waymark Geodata.")
    assert len(got) == 3
    got = _ex(resolver, "Leon Brandt and Tomas Reyes report to Farah Siddiqui.")
    assert got == {("Leon Brandt", "REPORTS_TO", "Farah Siddiqui"), ("Tomas Reyes", "REPORTS_TO", "Farah Siddiqui")}


def test_chained_clause_uses_sentence_subject(resolver):
    got = _ex(resolver, "Amara Okafor leads the Payments Team and reports to Rhea Castellanos.")
    assert got == {("Amara Okafor", "LEADS", "Payments Team"), ("Amara Okafor", "REPORTS_TO", "Rhea Castellanos")}


def test_negation_is_skipped(resolver):
    assert _ex(resolver, "Atlas Billing no longer depends on Quarrytel SMS since the 2025 migration.") == set()


def test_type_constraints_filter_invalid_pairs(resolver):
    # a TEAM cannot DEPEND_ON / REPORT_TO anything in the schema
    assert _ex(resolver, "The Data Team depends on the Platform Team for tooling.") == set()


def test_alias_lower_case_in_sentence(resolver):
    assert _ex(resolver, "Ines and Emeka are members of the payments team.") == {
        ("Ines Duarte", "MEMBER_OF", "Payments Team"), ("Emeka Nwosu", "MEMBER_OF", "Payments Team")}


def test_clause_break_stops_argument_attachment(resolver):
    got = _ex(resolver, "Emeka Nwosu works on Atlas Billing, while Ines Duarte works on Cobalt Ledger.")
    assert got == {("Emeka Nwosu", "WORKS_ON", "Atlas Billing"), ("Ines Duarte", "WORKS_ON", "Cobalt Ledger")}


def test_trigger_detection_longest_phrase():
    trig = find_triggers("Cloudmere Hosting: compute, used by Cobalt Ledger.")
    assert [(t.relation, t.direction) for t in trig] == [("DEPENDS_ON", "rev")]


def test_extraction_quality_vs_gold(pipeline):
    rep = extraction_report(pipeline.kg.triples(), load_gold_triples())
    o = rep["overall"]
    assert o["precision"] >= 0.95 and o["recall"] >= 0.9
    # the known hard cases (no trigger verb) are reported as misses, not hidden
    assert ("Tomas Reyes", "WORKS_ON", "Juniper Inventory") in rep["false_negatives"]
