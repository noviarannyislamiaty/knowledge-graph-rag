"""Knowledge Graph Builder + GraphRAG Q&A (portfolio demo, fictional data)."""
from pathlib import Path

__version__ = "1.0.0"

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PACKAGE_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"

ENTITY_TYPES = ("PERSON", "TEAM", "SYSTEM", "VENDOR")

# relation -> (allowed subject types, allowed object types)
RELATION_SCHEMA = {
    "OWNS": ({"TEAM", "PERSON"}, {"SYSTEM"}),
    "DEPENDS_ON": ({"SYSTEM"}, {"SYSTEM", "VENDOR"}),
    "WORKS_ON": ({"PERSON"}, {"SYSTEM"}),
    "REPORTS_TO": ({"PERSON"}, {"PERSON"}),
    "MEMBER_OF": ({"PERSON"}, {"TEAM"}),
    "LEADS": ({"PERSON"}, {"TEAM"}),
}
