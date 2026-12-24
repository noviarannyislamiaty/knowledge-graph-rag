"""Gazetteer-based entity recognition + entity resolution (aliases, case, possessives)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import DATA_DIR


@dataclass(frozen=True)
class Entity:
    name: str  # canonical name, also the node id
    type: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Mention:
    start: int
    end: int
    surface: str
    entity: Entity


def normalize(text: str) -> str:
    """Lower-case, drop possessive 's, leading articles and squash whitespace."""
    t = text.strip().lower()
    t = re.sub(r"['\u2019]s\b", "", t)
    t = re.sub(r"^(the|a|an)\s+", "", t)
    t = re.sub(r"[^\w\s-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


class EntityResolver:
    """Maps any surface form (canonical name, alias, different case) to one canonical entity."""

    def __init__(self, entities: list[Entity]):
        self.entities = {e.name: e for e in entities}
        self._lookup: dict[str, Entity] = {}
        for e in entities:
            for form in (e.name, *e.aliases):
                key = normalize(form)
                if key in self._lookup and self._lookup[key].name != e.name:
                    raise ValueError(f"ambiguous alias {form!r}: {self._lookup[key].name} / {e.name}")
                self._lookup[key] = e
        forms = sorted(self._lookup, key=len, reverse=True)
        self._pattern = re.compile(
            r"\b(" + "|".join(re.escape(f).replace(r"\ ", r"\s+") for f in forms) + r")\b",
            re.IGNORECASE,
        )

    @classmethod
    def from_json(cls, path: Path | str = DATA_DIR / "entities.json") -> "EntityResolver":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Entity(e["name"], e["type"], tuple(e.get("aliases", ()))) for e in raw["entities"]])

    def resolve(self, surface: str) -> Entity | None:
        return self._lookup.get(normalize(surface))

    def add(self, entity: Entity) -> None:
        """Register a new entity (used by the LLM extractor for open-world mentions)."""
        if entity.name in self.entities:
            return
        self.__init__([*self.entities.values(), entity])

    def find_mentions(self, text: str) -> list[Mention]:
        out = []
        for m in self._pattern.finditer(text):
            ent = self._lookup.get(normalize(m.group(0)))
            if ent is not None:
                out.append(Mention(m.start(), m.end(), m.group(0), ent))
        return out
