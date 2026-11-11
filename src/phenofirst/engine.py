"""PhenoFirst engine: patient phenotype -> posterior over aetiologies -> per-test yield -> pathway."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import config, optimize, sources
from .coverage import CoverageModel, Test, TestMenu
from .kb import VCLASSES, KnowledgeBase
from .phenotype import PhenotypeModel

log = logging.getLogger(__name__)

CAVEATS = [
    "PhenoFirst recommends a testing strategy. It does not make or exclude a diagnosis.",
    "Yields are model estimates built from HPO, Orphanet, ClinVar, ClinGen and Gene2Phenotype and inherit "
    "every gap and bias in those resources, including their over-representation of European-ancestry cohorts.",
    "Absolute yields are scaled to published population figures; they have not been validated prospectively.",
    "Costs are the prices entered in the centre's own test menu.",
]


class CalibrationError(RuntimeError):
    pass


# =========================================================================== patient
@dataclass
class Patient:
    patient_id: str
    hpo_terms: list[str]
    excluded_hpo_terms: list[str] = field(default_factory=list)
    sex: str | None = None
    age_months: float | None = None
    consanguinity: str | float | None = None
    affected_sibling: bool = False
    affected_parent: bool = False
    prior_tests: list[str] = field(default_factory=list)
    budget: float | None = None
    # None = follow config (ascertainment.enabled); False = not a developmental referral, use the general prior
    developmental_referral: bool | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any], default_id: str = "patient") -> Patient:
        fam = raw.get("family_history") or {}
        return cls(
            patient_id=str(raw.get("patient_id") or default_id),
            hpo_terms=[str(t) for t in raw.get("hpo_terms") or []],
            excluded_hpo_terms=[str(t) for t in raw.get("excluded_hpo_terms") or []],
            sex=(str(raw["sex"]).lower() if raw.get("sex") else None),
            age_months=(float(raw["age_months"]) if raw.get("age_months") is not None else None),
            consanguinity=fam.get("consanguinity"),
            affected_sibling=bool(fam.get("affected_sibling", False)),
            affected_parent=bool(fam.get("affected_parent", False)),
            prior_tests=[str(t) for t in raw.get("prior_tests") or []],
            budget=(float(raw["budget"]) if raw.get("budget") is not None else None),
            developmental_referral=(
                bool(raw["developmental_referral"]) if raw.get("developmental_referral") is not None else None
            ),
        )

    @classmethod
    def from_case(cls, case: dict[str, Any]) -> Patient:
        """From a parsed phenopacket (see sources.parse_phenopacket)."""
        return cls(
            patient_id=case["case_id"],
            hpo_terms=list(case["observed"]),
            excluded_hpo_terms=list(case["excluded"]),
            sex=case.get("sex"),
            age_months=case.get("age_months"),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> Patient:
        path = Path(path)
        if path.suffix.lower() in {".yaml", ".yml"}:
            return cls.from_dict(config.load_yaml(path), path.stem)
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        if "phenotypicFeatures" in raw:
            case = sources.parse_phenopacket(raw, str(path))
            if case is None:
                features = raw.get("phenotypicFeatures") or []
                observed = [f["type"]["id"] for f in features if not f.get("excluded") and (f.get("type") or {}).get("id")]
                if not observed:
                    raise ValueError(f"{path}: phenopacket has no observed phenotypic features")
                excluded = [f["type"]["id"] for f in features if f.get("excluded") and (f.get("type") or {}).get("id")]
                return cls(patient_id=str(raw.get("id", path.stem)), hpo_terms=observed, excluded_hpo_terms=excluded)
            return cls.from_case(case)
        return cls.from_dict(raw, path.stem)


# =========================================================================== engine
@dataclass
class Posterior:
    unit_prob: np.ndarray  # P(unit | phenotype, family history), sums to 1 over all units
    observed: list[str]
    excluded: list[str]
    dropped: list[dict[str, str]]
    ascertained: bool = False  # clinic prior and conditional scoring of developmental terms were used


def load_calibration(path: Path | None = None) -> dict[str, Any]:
    path = path or config.CALIBRATION_PATH
    if not path.exists():
        raise CalibrationError(
            f"No calibration at {path}\n  -> run: python scripts/04_calibrate_yields.py\n"
            "     (absolute yields are meaningless until the scale is fixed against published figures)"
        )
    return config.read_json(path)


def effective_model_config(cfg: dict[str, Any] | None = None, use_tuned: bool = True) -> dict[str, Any]:
    """Model config with the data-tuned likelihood parameters applied when they exist."""
    cfg = json.loads(json.dumps(cfg or config.load_model_config()))
    cfg["phenotype"]["parameter_source"] = "config/model.yaml defaults (untuned)"
    if use_tuned and config.TUNED_PATH.exists():
        tuned = config.read_json(config.TUNED_PATH)
        cfg["phenotype"]["unmatched_lr"] = tuned["unmatched_lr"]
        cfg["phenotype"]["evidence_temperature"] = tuned["evidence_temperature"]
        if "excluded_lr_floor" in tuned:
            cfg["phenotype"]["excluded_lr_floor"] = tuned["excluded_lr_floor"]
        cfg["phenotype"]["parameter_source"] = f"tuned on real cases ({config.TUNED_PATH.name})"
    return cfg


class PhenoFirstEngine:
    def __init__(
        self,
        kb: KnowledgeBase,
        cfg: dict[str, Any],
        menu: TestMenu | None = None,
        p_explained: float = 1.0,
        proband_factor: float = 1.0,
    ) -> None:
        self.kb = kb
        self.cfg = cfg
        self.menu = menu
        self.p_explained = float(p_explained)
        self.proband_factor = float(proband_factor)
        self.pheno = PhenotypeModel(kb, cfg["phenotype"], cfg.get("ascertainment"))
        self.coverage = CoverageModel(kb)
        units = kb.units
        self.unit_disease = units["disease_idx"].to_numpy(dtype=int)
        self.unit_prior = units["prior_per_100k"].to_numpy(dtype=float)
        self.unit_validity = units["validity_weight"].to_numpy(dtype=float)
        self.unit_adult = units["adult_onset_only"].to_numpy(dtype=bool)
        self.unit_modes = [tuple(m for m in s.split("|") if m) or ("UNKNOWN",) for s in units["inheritance"]]
        self.unit_gene = units["gene"].to_numpy(dtype=object)
        # clinic prior factor: P(neurodevelopmental presentation | unit), floored for disorders without one
        floor = float((cfg.get("ascertainment") or {}).get("incidental_probability", 0.02))
        self.unit_asc = np.maximum(self.pheno.asc_freq[self.unit_disease], floor)
        self.det = self.coverage.detection_matrix(menu.tests, self.proband_factor) if menu else None

    # ------------------------------------------------------------------ posterior
    def _family_log_multiplier(self, patient: Patient) -> np.ndarray:
        fam = self.cfg["family_history"]
        out = np.zeros(len(self.unit_prior))
        f_coeff = self._inbreeding(patient.consanguinity)
        allele_freq = np.sqrt(np.clip(self.unit_prior / 1e5, 1e-12, 0.25))  # q for a recessive unit: prevalence = q^2
        if not (f_coeff > 0 or patient.affected_sibling or patient.affected_parent):
            return out
        sib, par = fam["sibling_recurrence"], fam["parent_affected"]
        for i, modes in enumerate(self.unit_modes):
            factors = []
            for mode in modes:
                value = 1.0
                if f_coeff > 0 and mode == "AR":
                    value *= 1.0 + f_coeff * (1.0 - allele_freq[i]) / allele_freq[i]
                if patient.affected_sibling:
                    value *= float(sib.get(mode, sib["UNKNOWN"]))
                if patient.affected_parent:
                    value *= 2.0 * allele_freq[i] if mode == "AR" else float(par.get(mode, par["UNKNOWN"]))
                factors.append(value)
            out[i] = np.log(max(float(np.mean(factors)), 1e-300))
        return out

    def _inbreeding(self, value: str | float | None) -> float:
        if value is None or value is False:
            return 0.0
        if isinstance(value, int | float) and not isinstance(value, bool):
            if not 0.0 <= float(value) <= 0.25:
                raise ValueError("consanguinity as a number must be an inbreeding coefficient between 0 and 0.25")
            return float(value)
        table = self.cfg["family_history"]["inbreeding_coefficients"]
        key = str(value).strip().lower()
        if key not in table:
            raise ValueError(f"Unknown consanguinity '{value}'; use one of {sorted(table)} or a coefficient")
        return float(table[key])

    def posterior(self, patient: Patient) -> Posterior:
        observed, dropped = self.pheno.clean_terms(patient.hpo_terms)
        excluded, dropped_ex = self.pheno.clean_terms(patient.excluded_hpo_terms)
        if not observed:
            raise ValueError(f"{patient.patient_id}: no usable HPO terms ({dropped})")
        ascertained = self.pheno.ascertainment_enabled and patient.developmental_referral is not False
        loglik = self.pheno.log_likelihood(observed, excluded, ascertained=ascertained)
        logw = np.log(self.unit_prior) + loglik[self.unit_disease] + self._family_log_multiplier(patient)
        if ascertained:
            logw = logw + np.log(self.unit_asc)
        pcfg = self.cfg["prior"]
        age = patient.age_months
        paediatric = (age is None and pcfg.get("assume_paediatric_when_age_missing", True)) or (
            age is not None and age < float(pcfg["paediatric_age_limit_months"])
        )
        if paediatric:
            mult = float(pcfg["adult_onset_multiplier"])
            logw = np.where(self.unit_adult, logw + (np.log(mult) if mult > 0 else -np.inf), logw)
        logw -= logw.max()
        prob = np.exp(logw)
        prob /= prob.sum()
        return Posterior(prob, observed, excluded, dropped + dropped_ex, ascertained)

    def reference_posterior(self, exclude_disease_ids: list[str] | None = None) -> Posterior:
        """The average child of the reference population, with no individual phenotype.

        With ascertainment enabled this is the clinic prior: prevalence x P(neurodevelopmental
        presentation | disorder), childhood-onset disorders only. Listed disorders are removed
        (conditions recognised clinically before referral, which published cohorts of unexplained
        delay do not contain).
        """
        weight = self.unit_prior.copy()
        if self.pheno.ascertainment_enabled:
            weight = weight * self.unit_asc
        weight[self.unit_adult] *= float(self.cfg["prior"]["adult_onset_multiplier"])
        missing = []
        for disease_id in exclude_disease_ids or []:
            idx = self.kb.member_to_disease.get(disease_id)
            if idx is None:
                missing.append(disease_id)
            else:
                weight[self.unit_disease == idx] = 0.0
        if missing:
            raise ValueError(f"reference population excludes disorders that are not in the knowledge base: {missing}")
        if weight.sum() <= 0:
            raise ValueError("reference population is empty")
        return Posterior(weight / weight.sum(), [], [], [], self.pheno.ascertainment_enabled)

    def atom_mass(self, post: Posterior) -> np.ndarray:
        """Probability that the child's condition is this atom AND would be reported as a diagnosis."""
        cov = self.coverage
        unit_mass = self.p_explained * post.unit_prob * self.unit_validity
        return unit_mass[cov.atom_unit] * cov.atom_share

    # ------------------------------------------------------------------ optimisation
    def _constraints(self, tests: list[Test]) -> tuple[list[list[int]], list[list[int]]]:
        pos = {t.id: i for i, t in enumerate(tests)}
        requires = [[pos[r] for r in t.requires if r in pos] for t in tests]
        excludes: list[set[int]] = [set() for _ in tests]
        for i, t in enumerate(tests):
            for e in t.excludes:
                if e in pos:
                    excludes[i].add(pos[e])
                    excludes[pos[e]].add(i)
        return requires, [sorted(e) for e in excludes]

    def tables_for(self, mass: np.ndarray, prior_tests: list[str] | None = None) -> tuple[optimize.SubsetTables, list[int], np.ndarray, float]:
        """Exact subset tables for the tests still to be done.

        Returns (tables, menu positions of the candidate tests, atom mass conditioned on the negative
        prior tests, probability that the prior tests would all have been negative).
        """
        if self.menu is None or self.det is None:
            raise RuntimeError("engine was created without a test menu")
        done = [self.menu.index(t) for t in (prior_tests or [])]
        p_negative = 1.0
        if done:
            missed = np.prod(1.0 - self.det[done], axis=0)
            p_negative = 1.0 - float((mass * (1.0 - missed)).sum())
            mass = mass * missed / max(p_negative, 1e-12)
        candidates = [i for i in range(len(self.menu.tests)) if i not in done]
        if not candidates:
            raise ValueError("every available test is already listed under prior_tests; nothing left to recommend")
        # a test whose prerequisite was already done is free of that constraint
        tests = [self.menu.tests[i] for i in candidates]
        requires, excludes = self._constraints(tests)
        det_g, mass_g = optimize.group_atoms(self.det[candidates], mass)
        tables = optimize.build_tables(
            det_g, mass_g, self.menu.costs[candidates], requires, excludes, int(self.cfg["optimiser"]["max_exact_tests"])
        )
        return tables, candidates, mass, p_negative

    def baseline_orders(self, candidates: list[int]) -> dict[str, list[int]]:
        """Fixed strategies as preference orders over candidate positions (see config/model.yaml).

        Within a named category the dearest test comes first (a trio exome before a proband exome), so
        that a guideline strategy uses the most comprehensive version it can afford; the pathway builder
        skips whatever does not fit the budget. Tests outside the named categories follow by rising cost.
        """
        assert self.menu is not None
        tests = [self.menu.tests[i] for i in candidates]
        by_cost = sorted(range(len(tests)), key=lambda i: (float(tests[i].cost or 0.0), tests[i].id))
        out = {}
        for name, categories in (self.cfg.get("baselines") or {}).items():
            if categories and not any(t.category == categories[0] for t in tests):
                continue  # e.g. "microarray first" on a menu with no microarray: not applicable
            head: list[int] = []
            for cat in categories:
                head += [i for i in reversed(by_cost) if tests[i].category == cat and i not in head]
            out[name] = head + [i for i in by_cost if i not in head]
        return out

    # ------------------------------------------------------------------ reporting helpers
    def unit_label(self, unit_idx: int) -> dict[str, Any]:
        row = self.kb.units.iloc[unit_idx]
        return {
            "disease_id": row["disease_id"],
            "disease": row["disease_name"],
            "gene": row["gene"] or None,
            "kind": row["kind"],
            "inheritance": row["inheritance"],
            "validity": row["validity_class"],
        }

    def differential(self, post: Posterior, top: int) -> list[dict[str, Any]]:
        order = np.argsort(-post.unit_prob)[:top]
        out = []
        for u in order:
            entry = self.unit_label(int(u))
            entry["probability_given_known_disorder"] = round(float(post.unit_prob[u]), 5)
            entry["evidence"] = self.pheno.explain(int(self.unit_disease[u]), post.observed, post.ascertained)
            out.append(entry)
        return out

    def step_conditions(self, mass: np.ndarray, order_menu_idx: list[int], top: int) -> list[list[dict[str, Any]]]:
        """For each step, the conditions it is most likely to reveal (and so rule out if negative)."""
        assert self.det is not None
        cov = self.coverage
        n_units = len(self.unit_prior)
        remaining = mass.copy()
        out = []
        for t in order_menu_idx:
            reach = max(1.0 - float((mass - remaining).sum()), 1e-12)
            found = remaining * self.det[t]
            per_unit = np.bincount(cov.atom_unit, weights=found, minlength=n_units)
            unit_before = np.bincount(cov.atom_unit, weights=remaining, minlength=n_units)
            conditions = []
            for u in np.argsort(-per_unit)[:top]:
                if per_unit[u] <= 0:
                    break
                atoms = np.flatnonzero(cov.atom_unit == u)
                by_class: dict[str, float] = {}
                for a in atoms:
                    if found[a] > 0:
                        name = VCLASSES[cov.atom_class[a]]
                        by_class[name] = by_class.get(name, 0.0) + float(found[a])
                entry = self.unit_label(int(u))
                entry.update(
                    {
                        "p_condition_at_this_step": round(float(unit_before[u] / reach), 5),
                        "p_detected_by_this_test": round(float(per_unit[u] / reach), 5),
                        "fraction_of_condition_detectable": round(float(per_unit[u] / max(unit_before[u], 1e-300)), 3),
                        "mechanisms": {k: round(v / per_unit[u], 3) for k, v in sorted(by_class.items(), key=lambda kv: -kv[1])},
                    }
                )
                conditions.append(entry)
            out.append(conditions)
            remaining = remaining * (1.0 - self.det[t])
        return out

    def standalone_yields(self, mass: np.ndarray, candidates: list[int], top_genes: int = 5) -> list[dict[str, Any]]:
        """Expected yield of each test on its own, decomposed into contributing genes / disorders."""
        assert self.menu is not None and self.det is not None
        cov = self.coverage
        out = []
        for i in candidates:
            test = self.menu.tests[i]
            found = mass * self.det[i]
            total = float(found.sum())
            per_unit = np.bincount(cov.atom_unit, weights=found, minlength=len(self.unit_prior))
            contributors = []
            for u in np.argsort(-per_unit)[:top_genes]:
                if per_unit[u] <= 0:
                    break
                label = self.unit_label(int(u))
                contributors.append({"gene": label["gene"], "disease": label["disease"], "yield": round(float(per_unit[u]), 5)})
            out.append(
                {
                    "test_id": test.id,
                    "name": test.name,
                    "cost": float(test.cost) if test.cost is not None else None,
                    "expected_yield": round(total, 5),
                    "cost_per_diagnosis": round(float(test.cost) / total, 2) if test.cost is not None and total > 1e-9 else None,
                    "top_contributors": contributors,
                }
            )
        return sorted(out, key=lambda r: -r["expected_yield"])

    def _pathway_dict(self, pathway: optimize.Pathway, candidates: list[int], mass: np.ndarray, detail: bool) -> dict[str, Any]:
        assert self.menu is not None
        menu_order = [candidates[t] for t in pathway.order]
        conditions = (
            self.step_conditions(mass, menu_order, int(self.cfg["optimiser"]["top_conditions_per_step"])) if detail else None
        )
        steps = []
        for k, step in enumerate(pathway.steps):
            test = self.menu.tests[candidates[step.test]]
            entry: dict[str, Any] = {
                "step": k + 1,
                "test_id": test.id,
                "name": test.name,
                "cost": step.cost,
                "p_reach_this_step": round(step.p_reach, 5),
                "yield_at_this_step": round(step.step_yield, 5),
                "yield_if_reached": round(step.step_yield / step.p_reach, 5) if step.p_reach > 1e-12 else 0.0,
                "cumulative_yield": round(step.cumulative_yield, 5),
                "expected_cumulative_cost": round(step.expected_cumulative_cost, 2),
            }
            if conditions is not None:
                entry["conditions_discriminated"] = conditions[k]
            steps.append(entry)
        return {
            "tests": [self.menu.tests[i].id for i in menu_order],
            "expected_yield": round(pathway.expected_yield, 5),
            "expected_cost": round(pathway.expected_cost, 2),
            "worst_case_cost": round(pathway.worst_case_cost, 2),
            "expected_cost_per_diagnosis": round(pathway.cost_per_diagnosis, 2) if pathway.cost_per_diagnosis else None,
            "steps": steps,
        }

    # ------------------------------------------------------------------ main entry point
    def recommend(self, patient: Patient, budget: float | None = None) -> dict[str, Any]:
        if self.menu is None:
            raise RuntimeError("engine was created without a test menu")
        budget = budget if budget is not None else patient.budget
        if budget is None or budget <= 0:
            raise ValueError("a positive budget is required (patient file 'budget' or --budget)")
        post = self.posterior(patient)
        mass0 = self.atom_mass(post)
        tables, candidates, mass, p_negative = self.tables_for(mass0, patient.prior_tests)
        ocfg = self.cfg["optimiser"]
        best = optimize.best_pathway(tables, budget, float(ocfg["min_step_yield"]))

        baselines = {}
        for name, order in self.baseline_orders(candidates).items():
            baselines[name] = self._pathway_dict(optimize.fixed_order_pathway(order, tables, budget), candidates, mass, False)

        frontier = []
        for point in optimize.frontier(tables, "worst_case"):
            order = tables.order(int(point["subset"]))
            frontier.append(
                {
                    "tests": [self.menu.tests[candidates[t]].id for t in order],
                    "worst_case_cost": round(float(point["worst_case_cost"]), 2),
                    "expected_cost": round(float(point["expected_cost"]), 2),
                    "expected_yield": round(float(point["yield"]), 5),
                    "within_budget": bool(point["worst_case_cost"] <= budget + 1e-9),
                }
            )

        context = self._context(patient, post, budget, p_negative)
        return {
            **context,
            "recommended_pathway": self._pathway_dict(best, candidates, mass, True),
            "standalone_tests": self.standalone_yields(mass, candidates),
            "differential": self.differential(post, int(ocfg["top_differential"])),
            "baselines": baselines,
            "budget_frontier": frontier,
            "caveats": CAVEATS,
        }

    def expected_yields(self, patient: Patient) -> dict[str, Any]:
        """Phenotype-conditioned expected yield of every defined test, with no prices and no optimisation."""
        if self.menu is None or self.det is None:
            raise RuntimeError("engine was created without test definitions")
        post = self.posterior(patient)
        mass = self.atom_mass(post)
        p_negative = 1.0
        done = [self.menu.index(t) for t in patient.prior_tests]
        if done:
            missed = np.prod(1.0 - self.det[done], axis=0)
            p_negative = 1.0 - float((mass * (1.0 - missed)).sum())
            mass = mass * missed / max(p_negative, 1e-12)
        candidates = [i for i in range(len(self.menu.tests)) if i not in done]
        return {
            **self._context(patient, post, None, p_negative),
            "unpriced": True,
            "standalone_tests": self.standalone_yields(mass, candidates),
            "differential": self.differential(post, int(self.cfg["optimiser"]["top_differential"])),
            "caveats": [
                "No prices were used: this lists the expected yield of each test on its own. It is not a pathway "
                "and says nothing about which test is worth its cost.",
                *CAVEATS[:3],
            ],
        }

    def _context(self, patient: Patient, post: Posterior, budget: float | None, p_negative: float) -> dict[str, Any]:
        assert self.menu is not None
        hpo = self.kb.hpo
        return {
            "patient_id": patient.patient_id,
            "inputs": {
                "observed_terms": [{"id": t, "label": hpo.label(t)} for t in post.observed],
                "excluded_terms": [{"id": t, "label": hpo.label(t)} for t in post.excluded],
                "ignored_terms": post.dropped,
                "sex": patient.sex,
                "age_months": patient.age_months,
                "consanguinity": patient.consanguinity,
                "affected_sibling": patient.affected_sibling,
                "affected_parent": patient.affected_parent,
                "developmental_referral": post.ascertained,
                "prior_negative_tests": patient.prior_tests,
                "budget": budget,
                "currency": self.menu.currency,
            },
            "model": {
                "p_explained": self.p_explained,
                "proband_only_factor": self.proband_factor,
                "unmatched_lr": self.pheno.alpha,
                "excluded_lr_floor": self.pheno.excluded_floor,
                "evidence_temperature": self.pheno.tau,
                "likelihood_parameters": self.cfg["phenotype"].get("parameter_source", ""),
                "knowledge_base": self.kb.meta.get("versions", {}),
                "knowledge_base_built_at": self.kb.meta.get("built_at"),
                "menu": self.menu.path,
                "centre": self.menu.centre,
                "p_prior_tests_all_negative": round(p_negative, 5),
            },
        }
