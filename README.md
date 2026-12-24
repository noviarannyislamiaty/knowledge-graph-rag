# Knowledge Graph Builder + GraphRAG Q&A

Turns scattered internal engineering documents into a typed knowledge graph
(people, teams, systems, vendors). It then answers multi-hop questions such as
*"Which systems would be affected if Cloudmere Hosting goes down, and who owns them?"*
Every answer cites the source sentences it was built from.

> **Portfolio demo with fictional data.** The client "Kestrel Logistics (fictional)", its people, teams,
> systems and vendors are invented. The 20 documents in `data/corpus/` were written for this project.
> Nothing is scraped or downloaded.

---

## 1. Client problem

Kestrel Logistics (fictional) has 15 people in engineering, 5 teams, 10 internal systems and 6 external vendors.
The knowledge is spread across team charters, runbooks, design notes, incident reviews, a vendor register
and an org chart. When a vendor has an outage, the on-call lead needs answers like these within minutes:

* Which systems break, directly *or transitively*?
* Which teams own them, and who leads those teams?
* Who works on the affected systems?

A plain "chat with your docs" RAG bot retrieves the few sentences most similar to the question.
These questions need **chains of facts from different documents**. For example, the vendor register says
Cobalt Ledger runs on Cloudmere Hosting, an incident review says Atlas Billing calls Cobalt Ledger,
and a team charter says the Payments Team owns Atlas Billing. Similarity search rarely puts all three
links in the same top-k.

## 2. Solution

1. **Entity extraction and resolution.** A gazetteer-based recogniser handles aliases, case and possessives
   (`atlas`, `Atlas`, `Atlas Billing's` all map to `Atlas Billing`; `payments squad` maps to `Payments Team`).
2. **Relation extraction (offline and deterministic).** Trigger phrases cover active and passive voice
   (`owns`, `is maintained by`, `used by`, `relies on`, ...). Arguments attach to coordinated lists
   ("A, B and C"), chained clauses fall back to the sentence subject ("X leads T and reports to Y"),
   negated facts are dropped ("no longer depends on"), and type constraints come from a schema.
3. **Graph with provenance.** A `networkx.MultiDiGraph` holds one edge per (subject, relation, object).
   Each edge keeps a `provenance` list of `{doc_id, sentence_index, sentence, method}`, so the same fact
   found in two documents has two sources.
4. **Exports:** a Neo4j **Cypher** script (idempotent `MERGE` statements), **GraphML** and node-link **JSON**.
   Neo4j itself is not required and is not run here.
5. **GraphRAG Q&A.** Question templates are matched, the entity in the question is linked, and the graph is
   traversed (BFS over `DEPENDS_ON` in reverse for impact, then `OWNS`, `LEADS`, `WORKS_ON`, `REPORTS_TO`).
   The answer comes back as an entity set, a templated sentence, the edge path and **citations** (the source
   sentence of every edge used). Questions that match no template get the 1-hop neighbourhood of the
   linked entities as context.
6. **Evaluation:** triple precision/recall against a hand-labelled gold set, and answer exact match/F1 against
   a **TF-IDF RAG baseline** on 24 labelled questions (6 single-hop, 18 multi-hop).
7. **Optional Claude mode (`--llm`).** `kgrag/llm.py` is an adapter for the Anthropic Claude API
   (model `claude-sonnet-5-5`). It does LLM triple extraction, with output validated against the same
   schema and resolver, and writes the final answer as prose grounded only in the graph facts.
   It runs only when `ANTHROPIC_API_KEY` is set **and** you pass `--llm`.

## 3. Architecture

```
 data/corpus/*.md (20 fictional docs)        data/entities.json (gazetteer + aliases)
            |                                              |
            v                                              v
   corpus.py  split into sentences  ---->  entities.py  EntityResolver (alias/case/possessive)
            |                                              |
            +--------------------+-------------------------+
                                 v
          extract.py  rules: triggers + argument attachment + negation + type schema
          (or llm.py  Claude JSON extraction -> same validation)   [optional, --llm]
                                 |
                                 v  Triple(subject, relation, object, doc_id, sentence_index, sentence)
          graph.py  KnowledgeGraph = networkx.MultiDiGraph, edge key = relation,
                    edge attr provenance=[{doc_id, sentence_index, sentence, method}, ...]
             |                 |                         |
             v                 v                         v
   export.py            qa.py  GraphQA                viz.py  PNGs (docs/)
   graph.cypher         template match -> entity link
   graph.graphml        -> BFS traversal -> answer set
   graph.json           + path + citations (+ optional Claude prose)
                               |
            +------------------+-------------------+
            v                  v                   v
        cli.py            api.py (FastAPI)     evaluate.py  vs  baseline.py
   python -m kgrag ...    POST /ask            extraction P/R/F1     TF-IDF top-k sentences
                          GET /stats,          QA EM / F1            + type-filtered reader
                          /entities/{name}
```

## 4. How to run

```bash
python3 -m pip install -r requirements.txt     # networkx, scikit-learn, matplotlib, fastapi, ...
python3 -m pytest -q                           # 38 tests, fully offline

python3 -m kgrag demo                          # exports + metrics + PNGs + outputs/results.json
python3 -m kgrag stats
python3 -m kgrag ask "Which systems would be affected if Cloudmere Hosting goes down, and who owns them?"
python3 -m kgrag ask "Who does Jonah Whitfield's manager report to?" --baseline
python3 -m kgrag evaluate                      # per-question table, graph vs baseline
python3 -m kgrag export --out outputs

uvicorn kgrag.api:app --reload                 # then:
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "Which vendors does the Platform Team depend on?", "include_baseline": true}'
```

Optional Claude mode (not exercised by the tests; needs `pip install anthropic` and a key):

```bash
export ANTHROPIC_API_KEY=...        # or: ant auth login
python3 -m kgrag --llm demo
```

To load the graph into Neo4j, paste `outputs/graph.cypher` into Neo4j Browser or run
`cypher-shell -f outputs/graph.cypher`.

### Supported question templates

| Template | Example |
|---|---|
| impact (+ owners) | Which systems would be affected if *Quarrytel SMS* goes down? |
| teams_impacted | Which teams would be impacted if *Lumafence Identity* goes down? |
| leads_of_impacted | Who leads the teams that own systems affected if *X* goes down? |
| direct_dependents | Which systems depend directly on *Garnet Auth*? |
| dependencies / vendors | What does *Harbor Scheduler* depend on? Which vendors does *the Platform Team* depend on? |
| owner / lead_of_owner | Who owns *Cobalt Ledger*? Who leads the team that owns *Iris Analytics*? |
| people_on_owned / people_on_dependents | Who works on systems owned by *X* / that depend on *X*? |
| owner_of_worked | Which team owns the systems that *Hana Kobayashi* works on? |
| reports_to / manager_of_manager | Who does *Tomas Reyes* report to? Who does *X*'s manager report to? |
| fallback | anything else that names a known entity returns its 1-hop facts with citations |

## 5. Measured results (offline mode, from `python3 -m kgrag demo`)

All numbers come from `outputs/results.json` produced by the demo run in this folder.

**Graph:** 37 nodes (15 people, 6 teams, 10 systems, 6 vendors), 62 typed edges, 76 provenance records
(some facts are stated in several documents).

**Triple extraction vs 64 hand-labelled gold triples**

| | Precision | Recall | F1 | TP / FP / FN |
|---|---|---|---|---|
| Overall | **0.984** | **0.953** | **0.968** | 61 / 1 / 3 |
| DEPENDS_ON | 0.944 | 1.000 | 0.971 | 17 / 1 / 0 |
| WORKS_ON | 1.000 | 0.800 | 0.889 | 8 / 0 / 2 |
| MEMBER_OF | 1.000 | 0.875 | 0.933 | 7 / 0 / 1 |
| OWNS, LEADS, REPORTS_TO | 1.000 | 1.000 | 1.000 | 29 / 0 / 0 |

The errors are visible on purpose. The false positive comes from a hedged roadmap sentence
("Ember Search *may* depend on Iris Analytics"). The three misses use phrasings with no trigger verb
("is the main developer of", "still writes most of the ... code", "sits in the Identity Team").

**Question answering, 24 labelled questions (set-based exact match / F1 over entity names)**

| Subset | GraphRAG EM | GraphRAG F1 | TF-IDF RAG EM | TF-IDF RAG F1 |
|---|---|---|---|---|
| Single-hop (n=6) | 0.833 | 0.944 | 0.667 | 0.861 |
| Multi-hop (n=18) | **0.944** | **0.981** | 0.111 | 0.374 |
| Overall (n=24) | **0.917** | **0.972** | 0.250 | 0.496 |

The two GraphRAG errors both trace back to extraction errors:

* q23 includes Ember Search because of the hedged false positive.
* q24 misses Tomas Reyes because of a recall miss.

So the graph is only as good as its extraction. Every wrong answer can be traced to a specific edge and
sentence through its citations.

![knowledge graph](docs/knowledge_graph.png)
![impact subgraph](docs/impact_cloudmere_outage.png)
![metrics](docs/metrics.png)

## 6. What is tested / not tested (honest notes)

**Tested (38 pytest tests, offline, about 2 s):**

* sentence splitting and alias, case and possessive resolution
* active/passive triggers, coordination, chained clauses, negation, type constraints and clause breaks
* extraction quality thresholds against the gold set
* provenance on every edge and merging of multi-source facts
* BFS traversal; Cypher, GraphML and JSON exports and the JSON round trip
* every question template, citations, the unknown-entity case and the fallback
* a label sanity check: the gold answers are reproduced exactly from the gold triples
* graph vs baseline margin on multi-hop questions
* FastAPI endpoints (`/ask`, `/stats`, `/entities`, validation)
* CLI commands and demo artefacts
* LLM output parsing and validation, plus the adapter with a **fake** client

**Not tested / limitations:**

* **The real Claude API is never called.** No API key was used. The `--llm` path has only been tested with
  a fake client, so its extraction quality is unmeasured.
* The rule extractor and the corpus were written by the same author. The ~97% extraction F1 is therefore
  optimistic and would drop on real, messier documents. Expect to tune the trigger lists or use the LLM mode.
* NER is **closed-world**: only gazetteer entities are recognised in rules mode. There is no pronoun
  coreference ("It is hosted on ..." is skipped).
* QA understands only the question templates listed above. It is not a general natural-language parser.
* The TF-IDF baseline gets the **oracle answer type** and an extractive reader. That makes it a generous
  baseline but not an LLM RAG system. The question set is small (24) and was written by the author.
* Neo4j was not run. The Cypher script is generated and checked structurally only. The API was tested with
  FastAPI's TestClient, not deployed.

## Project layout

```
kgrag/        corpus, entities, extract, graph, export, qa, baseline, evaluate, viz, llm, pipeline, cli, api
data/         corpus/ (20 fictional docs), entities.json, gold_triples.json, questions.json
docs/         knowledge_graph.png, impact_cloudmere_outage.png, metrics.png
outputs/      graph.cypher, graph.graphml, graph.json, results.json
tests/        38 pytest tests
```
