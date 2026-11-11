"""Minimal Human Phenotype Ontology reader (OBO format) with ancestor closure."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

PHENOTYPE_ROOT = "HP:0000118"
_HP_ID = re.compile(r"HP:\d{7}")


class HPO:
    """Term names, is_a parents and identifier aliases (alt_id / replaced_by)."""

    def __init__(
        self,
        names: dict[str, str],
        parents: dict[str, list[str]],
        alias: dict[str, str],
        version: str = "",
    ) -> None:
        self.names = names
        self.parents = parents
        self.alias = alias
        self.version = version
        self._anc: dict[str, frozenset[str]] = {}
        self._children: dict[str, list[str]] | None = None

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_obo(cls, path: str | Path) -> HPO:
        names: dict[str, str] = {}
        parents: dict[str, list[str]] = {}
        alias: dict[str, str] = {}
        version = ""
        stanza: dict[str, list[str]] | None = None
        stanza_is_term = False

        def flush() -> None:
            if not stanza or not stanza_is_term or "id" not in stanza:
                return
            term_id = stanza["id"][0]
            if "is_obsolete" in stanza:
                for target in stanza.get("replaced_by", []):
                    alias.setdefault(term_id, target)
                return
            names[term_id] = stanza.get("name", [""])[0]
            parents[term_id] = [m.group(0) for v in stanza.get("is_a", []) if (m := _HP_ID.match(v))]
            for alt in stanza.get("alt_id", []):
                alias[alt] = term_id

        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if line.startswith("["):
                    flush()
                    stanza = {}
                    stanza_is_term = line == "[Term]"
                    continue
                if stanza is None:
                    if line.startswith("data-version:"):
                        version = line.split(":", 1)[1].strip()
                    continue
                if not line or ":" not in line:
                    continue
                key, value = line.split(":", 1)
                stanza.setdefault(key.strip(), []).append(value.strip())
        flush()
        if PHENOTYPE_ROOT not in names:
            raise ValueError(f"{path}: {PHENOTYPE_ROOT} not found - is this an hp.obo file?")
        # replaced_by targets that are themselves aliases: resolve one more hop
        for old, new in list(alias.items()):
            if new not in names and new in alias:
                alias[old] = alias[new]
        return cls(names, parents, alias, version)

    def to_json(self, path: str | Path) -> None:
        payload = {"version": self.version, "names": self.names, "parents": self.parents, "alias": self.alias}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    @classmethod
    def from_json(cls, path: str | Path) -> HPO:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        return cls(payload["names"], payload["parents"], payload["alias"], payload.get("version", ""))

    # ------------------------------------------------------------------ queries
    def resolve(self, term_id: str) -> str | None:
        """Current primary identifier for a (possibly merged or obsolete) term, or None if unknown."""
        term_id = term_id.strip()
        if term_id in self.names:
            return term_id
        target = self.alias.get(term_id)
        return target if target in self.names else None

    def label(self, term_id: str) -> str:
        return self.names.get(term_id, term_id)

    def ancestors(self, term_id: str) -> frozenset[str]:
        """All is_a ancestors of a term, including the term itself."""
        cached = self._anc.get(term_id)
        if cached is not None:
            return cached
        seen: set[str] = set()
        stack = [term_id]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(self.parents.get(cur, ()))
        result = frozenset(seen)
        self._anc[term_id] = result
        return result

    def children(self) -> dict[str, list[str]]:
        if self._children is None:
            kids: dict[str, list[str]] = {}
            for child, pars in self.parents.items():
                for par in pars:
                    kids.setdefault(par, []).append(child)
            self._children = kids
        return self._children

    def descendants(self, term_id: str) -> set[str]:
        """All descendants of a term, including the term itself."""
        kids = self.children()
        seen: set[str] = set()
        stack = [term_id]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(kids.get(cur, ()))
        return seen

    def is_under(self, term_id: str, root: str) -> bool:
        return root in self.ancestors(term_id)

    def most_specific(self, terms: Iterable[str]) -> list[str]:
        """Drop every term that is an ancestor of another term in the set (order preserved)."""
        uniq = list(dict.fromkeys(terms))
        keep = []
        for term in uniq:
            if not any(other != term and term in self.ancestors(other) for other in uniq):
                keep.append(term)
        return keep
