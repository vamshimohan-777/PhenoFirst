"""Retrospective evaluation on cases with a known molecular diagnosis.

Each case supplies HPO terms (the only thing the model sees), the diagnosed disorder and gene, and the
causal variant(s). The evaluation asks: would the pathway PhenoFirst recommends from the phenotype
alone have contained a test able to detect that variant, how much would it have cost to get there, and
how does that compare with fixed strategies under the same budget.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import optimize, sources
from .coverage import Test
from .engine import Patient, PhenoFirstEngine
from .kb import VCLASS_CODE

STRATEGY = "phenofirst"


def split_of(case_id: str) -> str:
    """Deterministic half/half split of real cases: 'tune' (likelihood tuning) or 'holdout' (reporting)."""
    return "tune" if int(hashlib.sha1(case_id.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "holdout"


def load_cases(zip_path: Path) -> list[dict[str, Any]]:
    cases = list(sources.iter_phenopackets(zip_path))
    seen: set[str] = set()
    unique = []
    for case in cases:
        key = f"{case['cohort']}/{case['case_id']}"
        if key not in seen:
            seen.add(key)
            case["case_key"] = key
            case["split"] = split_of(key)
            unique.append(case)
    return unique


class CaseEvaluator:
    def __init__(self, engine: PhenoFirstEngine) -> None:
        self.engine = engine
        kb = engine.kb
        self.kb = kb
        self.n_diseases = len(kb.diseases)
        genes = sorted({g for g in kb.units["gene"] if g})
        self.gene_code = {g: i for i, g in enumerate(genes)}
        self.unit_gene_code = np.asarray([self.gene_code.get(g, -1) for g in kb.units["gene"]], dtype=int)
        self.ddg2p_genes = set(kb.units.loc[kb.units["in_ddg2p"], "gene"])
        cfg = engine.cfg["validation"]
        self.dd_terms: set[str] = set()
        for root in cfg["dd_root_terms"]:
            self.dd_terms |= kb.hpo.descendants(root)
        self.small_max = float(engine.cfg["clinvar"]["small_variant_max_bp"])
        self._structural = np.isin(engine.coverage.atom_class, [VCLASS_CODE["cnv"], VCLASS_CODE["aneuploidy"]])
        self._atoms_of_unit: dict[int, np.ndarray] = {}
        self._sens_cache: dict[str, np.ndarray] = {}
        self._scope_cache: dict[str, np.ndarray] = {}
        self._units_of_disease: dict[int, list[tuple[int, str, str]]] = {}
        for u, (d, g, k) in enumerate(zip(kb.units["disease_idx"], kb.units["gene"], kb.units["kind"])):
            self._units_of_disease.setdefault(int(d), []).append((u, g, k))
        # knowledge-base-wide size distribution of structural atoms: fallback for units without one
        w = engine.coverage.atom_share * engine.unit_prior[engine.coverage.atom_unit]
        self._global_structural = np.where(self._structural, w, 0.0)

    # ------------------------------------------------------------------ truth
    def truth(self, case: dict[str, Any]) -> dict[str, Any]:
        kb = self.kb
        disease_idx = kb.member_to_disease.get(case["disease_id"])
        gene = case.get("gene") or ""
        unit_idx = None
        if disease_idx is not None:
            rows = self._units_of_disease.get(int(disease_idx), [])
            exact = [u for u, g, _ in rows if gene and g == gene]
            chrom = [u for u, _, k in rows if k == "chromosomal"]
            unit_idx = exact[0] if exact else (chrom[0] if chrom else None)
        kinds = sorted({v["kind"] for v in case["variants"]})
        if not kinds or "unknown" in kinds:
            vclass = "unknown"
        elif any(v["mito"] for v in case["variants"]):
            vclass = "mtdna"
        elif "structural" in kinds or any(v["kind"] == "sequence" and v["size_bp"] >= self.small_max for v in case["variants"]):
            vclass = "cnv_or_chromosomal"
        elif "sv_other" in kinds:
            vclass = "sv_other"
        else:
            vclass = "snv_indel"
        return {"disease_idx": disease_idx, "gene": gene, "unit_idx": unit_idx, "variant_class": vclass}

    # ------------------------------------------------------------------ ranking (phenotype engine only)
    def rank(self, case: dict[str, Any], truth: dict[str, Any], developmental: bool | None = None) -> dict[str, Any]:
        """Rank of the true disorder and gene. A case is scored with the clinic prior only if it is a
        developmental presentation (decided from its own terms unless 'developmental' is given)."""
        patient = Patient.from_case(case)
        patient.developmental_referral = self.is_dd_case(case) if developmental is None else developmental
        post = self.engine.posterior(patient)
        prob = post.unit_prob
        out: dict[str, Any] = {"n_terms": len(post.observed), "n_excluded": len(post.excluded)}
        d = truth["disease_idx"]
        if d is not None:
            dis = np.bincount(self.engine.unit_disease, weights=prob, minlength=self.n_diseases)
            out["disease_rank"] = int(1 + (dis > dis[d]).sum())
            out["disease_prob"] = float(dis[d])
        code = self.gene_code.get(truth["gene"], -1)
        if code >= 0:
            has_gene = self.unit_gene_code >= 0
            gene_p = np.bincount(self.unit_gene_code[has_gene], weights=prob[has_gene], minlength=len(self.gene_code))
            out["gene_rank"] = int(1 + (gene_p > gene_p[code]).sum())
            out["gene_prob"] = float(gene_p[code])
        out["_posterior"] = post
        return out

    # ------------------------------------------------------------------ what each test would really find
    def _class_sens(self, test: Test) -> np.ndarray:
        if test.id not in self._sens_cache:
            self._sens_cache[test.id] = self.engine.coverage.class_sensitivity(test)
        return self._sens_cache[test.id]

    def _structural_sens(self, test: Test, unit_idx: int | None) -> float:
        """Expected sensitivity for a structural variant of unreported size, from the unit's size spectrum."""
        cov = self.engine.coverage
        sens = self._class_sens(test)
        if unit_idx is not None:
            if unit_idx not in self._atoms_of_unit:
                self._atoms_of_unit[unit_idx] = np.flatnonzero((cov.atom_unit == unit_idx) & self._structural)
            atoms = self._atoms_of_unit[unit_idx]
            share = cov.atom_share[atoms]
            if share.sum() > 0:
                return float((share * sens[atoms]).sum() / share.sum())
        total = self._global_structural.sum()
        return float((self._global_structural * sens).sum() / total) if total > 0 else 0.0

    def true_detection(self, case: dict[str, Any], truth: dict[str, Any]) -> np.ndarray | None:
        """P(test detects this case's actual causal variant(s)) for every menu test; None if not assessable."""
        menu = self.engine.menu
        assert menu is not None
        if truth["variant_class"] == "unknown":
            return None
        cov = self.engine.coverage
        unit_idx, gene = truth["unit_idx"], truth["gene"]
        variants = {(v["kind"], v["size_bp"], v["direction"], v["mito"]) for v in case["variants"]}
        out = np.zeros(len(menu.tests))
        for i, test in enumerate(menu.tests):
            if unit_idx is not None:
                if test.id not in self._scope_cache:
                    self._scope_cache[test.id] = cov.unit_scope(test)
                in_scope = bool(self._scope_cache[test.id][unit_idx])
            elif test.scope_type == "genome":
                in_scope = True
            elif test.scope_type == "g2p_dd":
                in_scope = gene in self.ddg2p_genes
            else:
                in_scope = bool(gene) and gene in test.genes
            if not in_scope:
                continue
            p = 1.0
            for kind, size, _direction, mito in variants:
                if mito:
                    s = test.detects.get("mtdna", 0.0)
                elif kind == "sequence" and size < self.small_max:
                    s = test.detects.get("snv_indel", 0.0)
                elif kind == "sequence":
                    s = test.cnv_sensitivity if test.cnv_min_size is not None and size >= test.cnv_min_size else 0.0
                elif kind == "structural":
                    s = self._structural_sens(test, unit_idx)
                else:
                    s = test.detects.get("sv_other", 0.0)
                p *= max(s, test.any_mechanism)
            out[i] = p * (self.engine.proband_factor if test.analysis == "proband_only" else 1.0)
        return out

    # ------------------------------------------------------------------ pathways
    @staticmethod
    def _outcome(order: list[int], det_true: np.ndarray, costs: np.ndarray) -> tuple[float, float, float]:
        """(P(diagnosed), expected spend, worst-case spend) of an ordered pathway for one real case."""
        alive, spend = 1.0, 0.0
        for t in order:
            spend += costs[t] * alive
            alive *= 1.0 - det_true[t]
        return 1.0 - alive, spend, float(sum(costs[t] for t in order))

    def pathways(
        self,
        case: dict[str, Any],
        truth: dict[str, Any],
        post: Any,
        budgets: list[float],
        det_true: np.ndarray | None = None,
    ) -> list[dict[str, Any]]:
        """Outcome of every strategy at every budget for one case. det_true may be supplied directly
        (per menu test, probability of detecting the causal lesion); otherwise it is derived from the
        case's recorded variants."""
        engine = self.engine
        assert engine.menu is not None
        if det_true is None:
            det_true = self.true_detection(case, truth)
        if det_true is None:
            return []
        mass = engine.atom_mass(post)
        tables, candidates, _mass, _p = engine.tables_for(mass)
        min_step = float(engine.cfg["optimiser"]["min_step_yield"])
        baselines = engine.baseline_orders(candidates)
        costs = engine.menu.costs
        rows = []
        for budget in budgets:
            plans = {STRATEGY: optimize.best_pathway(tables, budget, min_step).order}
            for name, pref in baselines.items():
                plans[name] = optimize.fixed_order_pathway(pref, tables, budget).order
            for name, order in plans.items():
                menu_order = [candidates[t] for t in order]
                reached, spend, worst = self._outcome(menu_order, det_true, costs)
                rows.append(
                    {
                        "case_key": case["case_key"],
                        "budget": budget,
                        "strategy": name,
                        "pathway": ">".join(engine.menu.tests[i].id for i in menu_order),
                        "n_tests": len(menu_order),
                        "p_diagnosed": reached,
                        "expected_spend": spend,
                        "worst_case_spend": worst,
                    }
                )
        return rows

    def is_dd_case(self, case: dict[str, Any]) -> bool:
        return any(self.kb.hpo.resolve(t) in self.dd_terms for t in case["observed"])


# =========================================================================== summaries
def rank_summary(df: pd.DataFrame, column: str) -> dict[str, Any]:
    ranks = df[column].dropna()
    if ranks.empty:
        return {"n": 0}
    return {
        "n": int(len(ranks)),
        "top1": float((ranks <= 1).mean()),
        "top5": float((ranks <= 5).mean()),
        "top10": float((ranks <= 10).mean()),
        "top50": float((ranks <= 50).mean()),
        "median_rank": float(ranks.median()),
        "mean_reciprocal_rank": float((1.0 / ranks).mean()),
    }


def pathway_summary(rows: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Per budget and strategy: diagnostic rate, mean spend and cost per diagnosis with bootstrap 95% CIs.

    The bootstrap resamples real cases with replacement; it measures sampling uncertainty over the case
    collection, not model uncertainty.
    """
    rng = np.random.default_rng(seed)
    out = []
    for (budget, strategy), g in rows.groupby(["budget", "strategy"], sort=True):
        dx = g["p_diagnosed"].to_numpy()
        spend = g["expected_spend"].to_numpy()
        n = len(g)
        idx = rng.integers(0, n, size=(n_boot, n)) if n_boot > 0 else np.zeros((0, n), dtype=int)
        b_dx, b_spend = dx[idx].mean(axis=1), spend[idx].mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            b_cpd = np.where(b_dx > 0, b_spend / b_dx, np.nan)

        def ci(values: np.ndarray) -> tuple[float, float]:
            values = values[np.isfinite(values)]
            if values.size == 0:
                return float("nan"), float("nan")
            lo, hi = np.percentile(values, [2.5, 97.5])
            return float(lo), float(hi)

        out.append(
            {
                "budget": budget,
                "strategy": strategy,
                "n_cases": n,
                "diagnostic_rate": float(dx.mean()),
                "diagnostic_rate_ci95": ci(b_dx),
                "mean_spend": float(spend.mean()),
                "mean_spend_ci95": ci(b_spend),
                "cost_per_diagnosis": float(spend.sum() / dx.sum()) if dx.sum() > 0 else None,
                "cost_per_diagnosis_ci95": ci(b_cpd),
                "mean_tests_ordered": float(g["n_tests"].mean()),
            }
        )
    return pd.DataFrame(out)
