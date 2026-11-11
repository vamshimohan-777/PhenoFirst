"""Test menu and coverage model: which aetiology atoms each assay can detect.

Detection of atom a (unit u, variant class c, size s) by test t is

    Det[t, a] = scope(t, u) * sensitivity(t, c, s) * interpretation(t)

scope      - does the assay's genomic reach include the unit's gene or locus
sensitivity- the assay's analytical reach for that variant class and size
interpretation - 1 for trio analysis, the calibrated proband-only factor otherwise
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .kb import VCLASS_CODE, KnowledgeBase

CATEGORIES = {"karyotype", "cma", "exome", "genome", "panel", "targeted", "biochemical", "other"}
ANALYSES = {"trio", "proband_only", "not_applicable"}
SCOPES = {"genome", "genes", "g2p_dd"}
_SCALAR_CLASSES = ("snv_indel", "aneuploidy", "repeat_expansion", "upd_imprinting", "mtdna", "sv_other")


class MenuError(ValueError):
    pass


@dataclass
class Test:
    id: str
    name: str
    category: str = "other"
    cost: float | None = None
    scope_type: str = "genome"
    genes: frozenset[str] = frozenset()
    cytobands: tuple[str, ...] = ()
    detects: dict[str, float] = field(default_factory=dict)
    cnv_min_size: float | None = None
    cnv_sensitivity: float = 0.0
    any_mechanism: float = 0.0
    analysis: str = "not_applicable"
    requires: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, raw: dict[str, Any], base_dir: Path, problems: list[str]) -> Test:
        tid = str(raw.get("id", "")).strip()
        where = f"test '{tid or '?'}'"
        if not tid:
            problems.append("a test has no id")
        scope = raw.get("scope") or {"type": "genome"}
        scope_type = scope.get("type", "genome")
        if scope_type not in SCOPES:
            problems.append(f"{where}: scope.type must be one of {sorted(SCOPES)}")
        genes = {str(g).strip() for g in scope.get("genes") or [] if str(g).strip()}
        if scope.get("genes_file"):
            path = Path(scope["genes_file"])
            path = path if path.is_absolute() else base_dir / path
            if not path.exists():
                problems.append(f"{where}: gene list file not found: {path}")
            else:
                with open(path, encoding="utf-8") as fh:
                    genes |= {ln.split()[0] for ln in fh if ln.strip() and not ln.startswith("#")}
        cytobands = tuple(str(b).strip() for b in scope.get("cytobands") or [] if str(b).strip())
        if scope_type == "genes" and not genes and not cytobands:
            problems.append(f"{where}: scope type 'genes' needs at least one gene or cytoband")

        detects_raw = raw.get("detects") or {}
        detects: dict[str, float] = {}
        cnv_min, cnv_sens, any_mech = None, 0.0, 0.0
        for key, value in detects_raw.items():
            if key == "cnv":
                if not isinstance(value, dict) or "min_size_bp" not in value:
                    problems.append(f"{where}: detects.cnv must be a mapping with min_size_bp and sensitivity")
                    continue
                cnv_min, cnv_sens = float(value["min_size_bp"]), float(value.get("sensitivity", 1.0))
            elif key == "any_mechanism":
                any_mech = float(value)
            elif key in _SCALAR_CLASSES:
                detects[key] = float(value)
            else:
                problems.append(f"{where}: unknown variant class '{key}' in detects")
        for label, value in [*detects.items(), ("cnv", cnv_sens), ("any_mechanism", any_mech)]:
            if not 0.0 <= value <= 1.0:
                problems.append(f"{where}: detects.{label} must be between 0 and 1")
        if not detects and cnv_min is None and any_mech <= 0:
            problems.append(f"{where}: detects nothing")

        category = str(raw.get("category", "other"))
        if category not in CATEGORIES:
            problems.append(f"{where}: category must be one of {sorted(CATEGORIES)}")
        analysis = str(raw.get("analysis", "not_applicable"))
        if analysis not in ANALYSES:
            problems.append(f"{where}: analysis must be one of {sorted(ANALYSES)}")
        cost = raw.get("cost")
        return cls(
            id=tid,
            name=str(raw.get("name", tid)),
            category=category,
            cost=float(cost) if isinstance(cost, int | float) and not isinstance(cost, bool) else None,
            scope_type=scope_type,
            genes=frozenset(genes),
            cytobands=cytobands,
            detects=detects,
            cnv_min_size=cnv_min,
            cnv_sensitivity=cnv_sens,
            any_mechanism=any_mech,
            analysis=analysis,
            requires=tuple(raw.get("requires") or ()),
            excludes=tuple(raw.get("excludes") or ()),
        )


@dataclass
class TestMenu:
    tests: list[Test]
    currency: str = ""
    centre: dict[str, Any] = field(default_factory=dict)
    path: str = ""

    @property
    def ids(self) -> list[str]:
        return [t.id for t in self.tests]

    @property
    def costs(self) -> np.ndarray:
        return np.asarray([float(t.cost or 0.0) for t in self.tests])

    def index(self, test_id: str) -> int:
        try:
            return self.ids.index(test_id)
        except ValueError:
            raise MenuError(f"Test '{test_id}' is not an available test in {self.path or 'the menu'}") from None

    @classmethod
    def load(cls, path: str | Path | None = None) -> TestMenu:
        """Load the centre's menu. Only available tests are kept; every one must carry a real price."""
        path = Path(path or config.DEFAULT_MENU_PATH)
        if not path.exists():
            raise MenuError(
                f"Test menu not found: {path}\n"
                "  -> copy config/test_menu.template.yaml to config/test_menu.yaml and enter your centre's "
                "real tests and prices."
            )
        raw = config.load_yaml(path)
        problems: list[str] = []
        tests = []
        for entry in raw.get("tests") or []:
            if not entry.get("available", False):
                continue
            test = Test.from_dict(entry, config.ROOT, problems)
            if test.cost is None:
                problems.append(f"test '{test.id}': available but has no price (cost: null)")
            elif test.cost <= 0:
                problems.append(f"test '{test.id}': cost must be greater than 0")
            tests.append(test)
        if not tests:
            problems.append("no test is marked available: true")
        ids = [t.id for t in tests]
        for dup in sorted({i for i in ids if ids.count(i) > 1}):
            problems.append(f"duplicate test id '{dup}'")
        if not raw.get("currency"):
            problems.append("currency is not set")
        if problems:
            raise MenuError(
                f"{path} cannot be used:\n" + "\n".join(f"  - {p}" for p in problems)
                + "\nPhenoFirst does not run on missing or invented prices."
            )  # fmt: skip
        known = set(ids)
        for t in tests:  # constraints that point at unavailable tests simply do not apply
            t.requires = tuple(r for r in t.requires if r in known)
            t.excludes = tuple(e for e in t.excludes if e in known)
        return cls(tests=tests, currency=str(raw.get("currency")), centre=raw.get("centre") or {}, path=str(path))


def load_test_definitions(path: str | Path) -> tuple[TestMenu, list[str]]:
    """Assay definitions without prices: every fully specified test in a menu file, available or not.

    For the yield-only output. Prices, 'available' flags and ordering constraints are ignored, so the
    result must never be used for pathway optimisation. Returns the menu and the tests left out
    (with the reason), e.g. a gene panel whose gene list file does not exist yet.
    """
    path = Path(path)
    if not path.exists():
        raise MenuError(f"Test definition file not found: {path}")
    raw = config.load_yaml(path)
    tests, skipped = [], []
    for entry in raw.get("tests") or []:
        problems: list[str] = []
        test = Test.from_dict(entry, config.ROOT, problems)
        if problems:
            skipped.append("; ".join(problems))
            continue
        test.cost, test.requires, test.excludes = None, (), ()
        tests.append(test)
    if not tests:
        raise MenuError(f"{path}: no fully specified test definition")
    return TestMenu(tests=tests, currency="", centre=raw.get("centre") or {}, path=str(path)), skipped


def reference_tests(definitions: dict[str, Any]) -> list[Test]:
    """Assay definitions without prices (used for calibration against published yields)."""
    problems: list[str] = []
    tests = [Test.from_dict({"id": k, "name": k, "category": "other", **v}, config.ROOT, problems) for k, v in definitions.items()]
    if problems:
        raise MenuError("reference assays are invalid:\n" + "\n".join(f"  - {p}" for p in problems))
    return tests


class CoverageModel:
    """Pre-computed atom arrays and the detection matrix of a set of tests."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb
        atoms, units = kb.atoms, kb.units
        self.atom_unit = atoms["unit_idx"].to_numpy(dtype=int)
        self.atom_class = atoms["vclass"].map(VCLASS_CODE).to_numpy(dtype=int)
        self.atom_share = atoms["share"].to_numpy(dtype=float)
        bins = atoms["size_bin"].to_numpy(dtype=int)
        self.atom_bin = bins
        self.atom_min_size = np.where(bins >= 0, kb.cnv_edges[np.clip(bins, 0, None)], 0.0)
        self.atom_methyl = atoms["tags"].str.contains("methyl").to_numpy(dtype=bool)
        self.unit_gene = units["gene"].to_numpy(dtype=object)
        self.unit_markers = [frozenset(g for g in s.split(";") if g) for s in units["marker_genes"]]
        self.unit_bands = [tuple(b for b in s.split(";") if b) for s in units["bands"]]
        self.unit_in_ddg2p = units["in_ddg2p"].to_numpy(dtype=bool)

    def unit_scope(self, test: Test) -> np.ndarray:
        n = len(self.unit_gene)
        if test.scope_type == "genome":
            return np.ones(n, dtype=bool)
        if test.scope_type == "g2p_dd":
            return self.unit_in_ddg2p.copy()
        mask = np.zeros(n, dtype=bool)
        if test.genes:
            mask |= np.fromiter((bool(m & test.genes) for m in self.unit_markers), dtype=bool, count=n)
        if test.cytobands:
            mask |= np.fromiter(
                # the unit's locus must lie within the targeted band ('22q11' is within '22q11' and '22q', not vice versa)
                (any(b.startswith(c) for b in bands for c in test.cytobands) for bands in self.unit_bands),
                dtype=bool,
                count=n,
            )
        return mask

    def class_sensitivity(self, test: Test) -> np.ndarray:
        sens = np.zeros(len(self.atom_class))
        for name, value in test.detects.items():
            sens[self.atom_class == VCLASS_CODE[name]] = value
        if test.cnv_min_size is not None:
            is_cnv = self.atom_class == VCLASS_CODE["cnv"]
            sens[is_cnv & (self.atom_min_size >= test.cnv_min_size)] = test.cnv_sensitivity
        methyl = test.detects.get("upd_imprinting", 0.0)
        if methyl > 0:
            sens[self.atom_methyl] = np.maximum(sens[self.atom_methyl], methyl)
        if test.any_mechanism > 0:
            detectable = self.atom_class != VCLASS_CODE["undetectable"]
            sens[detectable] = np.maximum(sens[detectable], test.any_mechanism)
        return sens

    def detection_row(self, test: Test, proband_factor: float) -> np.ndarray:
        factor = proband_factor if test.analysis == "proband_only" else 1.0
        return self.class_sensitivity(test) * self.unit_scope(test)[self.atom_unit] * factor

    def detection_matrix(self, tests: list[Test], proband_factor: float) -> np.ndarray:
        if not tests:
            return np.zeros((0, len(self.atom_class)))
        return np.vstack([self.detection_row(t, proband_factor) for t in tests])
