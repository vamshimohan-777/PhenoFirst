"""Phenotype likelihood engine: HPO term set -> log-likelihood of every disorder.

For an observed term q and a disorder d the likelihood ratio is

    LR_d(q) = max( alpha,  max over ancestors a of q (q included, root excluded) of  U[d, a] / bg[a] )

where U[d, a] is the highest annotated frequency in d of a or any descendant of a, and bg[a] is the
mean of U[., a] over all disorders. This gives full credit for an exact or more specific annotation,
the annotated ancestor's ratio when the patient term is more specific than the annotation, graded
partial credit through the closest shared ancestor otherwise, and the floor alpha when the disorder
explains nothing in that branch of the ontology. The disorder log-likelihood is tau * sum(log LR),
tau < 1 tempering the non-independence of HPO terms. The construction follows the likelihood-ratio
approach of LIRICAL (Robinson et al., Am J Hum Genet 2020) in simplified form.

Ascertained mode (a child referred to a developmental clinic). The referral reason is handled by the
clinic prior (see engine.py), so here:
  * the ascertainment root and its ancestors carry no information and are skipped;
  * a term below the root is scored *among developmental disorders*: frequencies are conditional on
    the disorder having a neurodevelopmental phenotype (U[d, a] / U[d, root]), the background is the
    mean over disorders that have one, and a disorder without any is neutral (LR = 1) rather than
    penalised a second time.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from .kb import KnowledgeBase


class PhenotypeModel:
    def __init__(self, kb: KnowledgeBase, pheno_cfg: dict[str, Any], asc_cfg: dict[str, Any] | None = None) -> None:
        self.kb = kb
        self.alpha = float(pheno_cfg["unmatched_lr"])
        self.excluded_floor = float(pheno_cfg.get("excluded_lr_floor", self.alpha))
        self.tau = float(pheno_cfg["evidence_temperature"])
        self.use_excluded = bool(pheno_cfg.get("use_excluded_terms", True))
        self.root = pheno_cfg.get("root_term", "HP:0000118")
        self.U = kb.U.tocsc()
        self.U_rows = kb.U.tocsr()
        with np.errstate(divide="ignore"):
            self.inv_bg = np.where(kb.bg > 0, 1.0 / kb.bg, 0.0)
        self.n_diseases = kb.U.shape[0]
        self._excluded_roots = {self.root, "HP:0000001"}

        # ---- ascertainment (developmental clinic)
        asc_cfg = asc_cfg or {}
        self.asc_root: str | None = None
        self.asc_freq = np.zeros(self.n_diseases)  # P(neurodevelopmental abnormality | disorder)
        self._asc_above: frozenset[str] = frozenset()
        self._asc_pos: dict[str, int] = {}
        self._asc_terms: list[str] = []
        if asc_cfg.get("enabled", False):
            root = kb.hpo.resolve(str(asc_cfg["root_term"]))
            if root is None or root not in kb.term_index:
                raise ValueError(f"ascertainment.root_term {asc_cfg['root_term']!r} is not a phenotype term in this HPO release")
            self.asc_root = root
            self._asc_above = kb.hpo.ancestors(root)
            self.asc_freq = np.asarray(self.U[:, kb.term_index[root]].todense()).ravel().astype(float)
            below = sorted(t for t in kb.hpo.descendants(root) if t != root and t in kb.term_index)
            cols = np.asarray([kb.term_index[t] for t in below], dtype=int)
            has = self.asc_freq > 0
            with np.errstate(divide="ignore"):
                inv_a = np.where(has, 1.0 / np.where(has, self.asc_freq, 1.0), 0.0)
            cond = (sp.diags(inv_a) @ self.U[:, cols]).tocsc()  # frequency given a developmental phenotype
            bg_cond = np.asarray(cond.sum(axis=0)).ravel() / max(int(has.sum()), 1)
            with np.errstate(divide="ignore"):
                self._inv_bg_cond = np.where(bg_cond > 0, 1.0 / np.where(bg_cond > 0, bg_cond, 1.0), 0.0)
            self._U_cond = cond
            self._U_cond_rows = cond.tocsr()
            self._asc_terms = below
            self._asc_pos = {t: i for i, t in enumerate(below)}

    @property
    def ascertainment_enabled(self) -> bool:
        return self.asc_root is not None

    # ------------------------------------------------------------------ term handling
    def clean_terms(self, terms: list[str]) -> tuple[list[str], list[dict[str, str]]]:
        """Resolve identifiers, keep phenotype terms only. Returns (usable terms, dropped with reasons)."""
        usable: list[str] = []
        dropped: list[dict[str, str]] = []
        for raw in terms:
            term = self.kb.hpo.resolve(str(raw))
            if term is None:
                dropped.append({"term": str(raw), "reason": "not an HPO identifier in this HPO release"})
            elif term not in self.kb.term_index or term in self._excluded_roots:
                dropped.append({"term": str(raw), "reason": "not a phenotypic abnormality term"})
            elif term not in usable:
                usable.append(term)
        return usable, dropped

    def is_developmental(self, terms: list[str]) -> bool:
        """True if any term is the ascertainment root or below it."""
        if self.asc_root is None:
            return False
        return any(t == self.asc_root or t in self._asc_pos for t in terms)

    def _ancestor_columns(self, term: str) -> np.ndarray:
        cols = [
            self.kb.term_index[a]
            for a in self.kb.hpo.ancestors(term)
            if a in self.kb.term_index and a not in self._excluded_roots
        ]
        cols = [c for c in cols if self.inv_bg[c] > 0]
        return np.asarray(sorted(cols), dtype=int)

    def _conditional_positions(self, term: str) -> np.ndarray:
        pos = [self._asc_pos[a] for a in self.kb.hpo.ancestors(term) if a in self._asc_pos]
        pos = [i for i in pos if self._inv_bg_cond[i] > 0]
        return np.asarray(sorted(pos), dtype=int)

    def _mode(self, term: str, ascertained: bool) -> str:
        if ascertained and self.asc_root is not None:
            if term in self._asc_above:
                return "skip"
            if term in self._asc_pos:
                return "conditional"
        return "plain"

    # ------------------------------------------------------------------ likelihood ratios
    def raw_ratio(self, term: str, ascertained: bool = False) -> np.ndarray:
        """Best frequency / background ratio over the term's ancestors, per disorder (no floor applied)."""
        mode = self._mode(term, ascertained)
        if mode == "skip":
            return np.ones(self.n_diseases)
        if mode == "conditional":
            pos = self._conditional_positions(term)
            if pos.size == 0:
                return np.ones(self.n_diseases)
            sub = self._U_cond[:, pos].multiply(self._inv_bg_cond[pos]).tocsr()
            ratio = np.asarray(sub.max(axis=1).todense()).ravel().astype(float)
            ratio[self.asc_freq <= 0] = 1.0
            return ratio
        cols = self._ancestor_columns(term)
        if cols.size == 0:
            return np.zeros(self.n_diseases)
        sub = self.U[:, cols].multiply(self.inv_bg[cols]).tocsr()
        return np.asarray(sub.max(axis=1).todense()).ravel().astype(float)

    def raw_excluded_ratio(self, term: str) -> np.ndarray:
        """LR of 'feature looked for and absent', per disorder (no floor applied)."""
        j = self.kb.term_index[term]
        p_present = np.asarray(self.U[:, j].todense()).ravel().astype(float)
        bg = min(float(self.kb.bg[j]), 0.99)
        return (1.0 - p_present) / (1.0 - bg)

    def raw_ratio_stacks(
        self, observed: list[str], excluded: list[str] | None = None, ascertained: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Unfloored ratios, term (rows) x disorder (columns): (observed features, excluded features)."""
        empty = np.zeros((0, self.n_diseases))
        obs = [self.raw_ratio(t, ascertained) for t in self.kb.hpo.most_specific(observed)]
        exc = [self.raw_excluded_ratio(t) for t in excluded] if self.use_excluded and excluded else []
        return (np.vstack(obs) if obs else empty), (np.vstack(exc) if exc else empty)

    def raw_ratio_stack(self, observed: list[str], excluded: list[str] | None = None, ascertained: bool = False) -> np.ndarray:
        """Unfloored ratios for every evidence term (rows) x disorder (columns), observed then excluded."""
        return np.vstack(self.raw_ratio_stacks(observed, excluded, ascertained))

    def log_likelihood(
        self,
        observed: list[str],
        excluded: list[str] | None = None,
        alpha: float | None = None,
        tau: float | None = None,
        ascertained: bool = False,
        excluded_floor: float | None = None,
    ) -> np.ndarray:
        """Tempered log-likelihood of each disorder for cleaned term lists.

        Observed features are floored at alpha (a feature the disorder does not explain); features
        recorded as absent are floored separately (a feature the disorder usually has).
        """
        alpha = self.alpha if alpha is None else alpha
        tau = self.tau if tau is None else tau
        excluded_floor = self.excluded_floor if excluded_floor is None else excluded_floor
        obs, exc = self.raw_ratio_stacks(observed, excluded, ascertained)
        total = np.log(np.maximum(obs, alpha)).sum(axis=0) + np.log(np.maximum(exc, excluded_floor)).sum(axis=0)
        return tau * total

    # ------------------------------------------------------------------ explanation
    def explain(self, disease_idx: int, observed: list[str], ascertained: bool = False) -> list[dict[str, Any]]:
        """Per-term evidence for one disorder: which annotated ancestor matched and its LR."""
        out = []
        for term in self.kb.hpo.most_specific(observed):
            mode = self._mode(term, ascertained)
            lr, matched, note, status = self.alpha, "", "not explained by this disorder", "unexplained"
            if mode == "skip":
                lr, note, status = 1.0, "reason for referral (in the clinic prior)", "neutral"
            elif mode == "conditional":
                pos = self._conditional_positions(term)
                if self.asc_freq[disease_idx] <= 0 or pos.size == 0:
                    lr, note, status = 1.0, "disorder has no developmental phenotype (in the clinic prior)", "neutral"
                else:
                    ratios = np.asarray(self._U_cond_rows[disease_idx, pos].todense()).ravel() * self._inv_bg_cond[pos]
                    best = int(np.argmax(ratios))
                    if ratios[best] > self.alpha:
                        lr, matched, status = float(ratios[best]), self._asc_terms[int(pos[best])], "matched"
            else:
                cols = self._ancestor_columns(term)
                if cols.size:
                    ratios = np.asarray(self.U_rows[disease_idx, cols].todense()).ravel() * self.inv_bg[cols]
                    best = int(np.argmax(ratios))
                    if ratios[best] > self.alpha:
                        lr, matched, status = float(ratios[best]), self.kb.term_ids[int(cols[best])], "matched"
            out.append(
                {
                    "term": term,
                    "label": self.kb.hpo.label(term),
                    "matched_term": matched,
                    "matched_label": self.kb.hpo.label(matched) if matched else note,
                    "likelihood_ratio": round(lr, 4),
                    "status": status,
                }
            )
        return out
