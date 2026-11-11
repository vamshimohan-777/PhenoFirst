"""Step 4 - put the yield estimates on an absolute scale using published figures.

    python scripts/04_calibrate_yields.py

The model has two scale parameters that no open dataset can supply:

    p_explained          probability that a child in the reference population has a reportable disorder
                         in the knowledge base (everything else: unknown genes, non-genetic causes)
    proband_only_factor  fraction of sequence-level diagnoses still made without parental samples

They are solved in closed form from the targets with role fit_* in config/literature_yields.yaml.
Targets with role holdout are NOT fitted; the model's prediction is compared with the published range
and reported - this is the external validation of the yield estimator.

The reference population is the clinic prior (the average child referred for a developmental problem,
no individual phenotype), minus the disorders listed as recognised before referral. The script prints
what that population is made of, so a failed holdout can be traced to its cause.
Result: data/processed/calibration.json
"""

from __future__ import annotations

import argparse
import datetime as dt

import _common
import numpy as np
from phenofirst import config
from phenofirst.coverage import reference_tests
from phenofirst.engine import Patient, PhenoFirstEngine, effective_model_config
from phenofirst.kb import KnowledgeBase


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_common_args(parser)
    parser.add_argument("--targets", type=_common.Path, default=config.CONFIG_DIR / "literature_yields.yaml")
    args = parser.parse_args()
    config.setup_logging(args.verbose)
    try:
        kb = KnowledgeBase.load(args.kb_dir)
    except FileNotFoundError as exc:
        _common.fail(str(exc))
    lit = config.load_yaml(args.targets)
    cfg = effective_model_config()
    engine = PhenoFirstEngine(kb, cfg)  # p_explained = 1, proband factor = 1: raw detectable fractions

    assays = reference_tests(lit["reference_assays"])
    assay_pos = {t.id: i for i, t in enumerate(assays)}
    det = engine.coverage.detection_matrix(assays, proband_factor=1.0)

    ref = lit["reference_population"]
    mode = ref.get("mode", "clinic_prior")
    excluded = [str(e["id"]) for e in ref.get("exclude_disorders") or []]
    try:
        if mode == "clinic_prior":
            unit_prob = engine.reference_posterior(excluded).unit_prob
        elif mode == "queries":
            posts = [engine.posterior(Patient(patient_id="reference", hpo_terms=list(q))).unit_prob for q in ref["queries"]]
            unit_prob = np.mean(posts, axis=0)
        else:
            raise ValueError(f"reference_population.mode must be clinic_prior or queries, not {mode!r}")
    except (ValueError, KeyError) as exc:
        _common.fail(f"{args.targets}: {exc}")

    cov = engine.coverage
    atom_mass = (unit_prob * engine.unit_validity)[cov.atom_unit] * cov.atom_share
    raw = det @ atom_mass  # raw[i]: share of the reference population the assay could diagnose if p_explained were 1

    # ---------------------------------------------------------------- what the reference population is made of
    units = kb.units
    composition = {}
    for kind in ("monogenic", "chromosomal", "no_test_target"):
        mask = (units["kind"] == kind).to_numpy()
        composition[kind] = {
            "share": round(float(unit_prob[mask].sum()), 4),
            "reportable_share": round(float((unit_prob * engine.unit_validity)[mask].sum()), 4),
        }
    unit_det = np.vstack([np.bincount(cov.atom_unit, weights=atom_mass * det[i], minlength=len(units)) for i in range(len(assays))])
    top_units = []
    for u in np.argsort(-unit_prob)[:25]:
        row = units.iloc[int(u)]
        top_units.append(
            {
                "disease_id": row["disease_id"],
                "disease": row["disease_name"],
                "gene": row["gene"] or None,
                "kind": row["kind"],
                "share": round(float(unit_prob[u]), 4),
                "prior_per_100k": float(row["prior_per_100k"]),
                "p_developmental": round(float(engine.unit_asc[u]), 3),
                "detectable_by": {t.id: round(float(unit_det[i, u] / unit_prob[u]), 2) for i, t in enumerate(assays) if unit_det[i, u] > 0},
            }
        )

    # ---------------------------------------------------------------- solve the two scale parameters
    targets = [t for t in lit["targets"] if t.get("enabled", True)]
    for t in targets:
        for key in ("assay", "baseline_assay"):
            if key in t and t[key] not in assay_pos:
                _common.fail(f"{args.targets}: target '{t['id']}' refers to unknown assay '{t[key]}'")
    fit_p = [t for t in targets if t["role"] == "fit_p_explained"]
    fit_trio = [t for t in targets if t["role"] == "fit_trio_increment"]
    if len(fit_p) != 1 or len(fit_trio) > 1:
        _common.fail(f"{args.targets}: need exactly one fit_p_explained target and at most one fit_trio_increment target")

    def mid(t: dict) -> float:
        return float(np.mean(t["range"]))

    def s(assay_id: str) -> float:
        value = float(raw[assay_pos[assay_id]])
        if value <= 0:
            _common.fail(f"reference assay '{assay_id}' detects nothing in the knowledge base - cannot calibrate")
        return value

    y, a_fit = mid(fit_p[0]), fit_p[0]["assay"]
    fit_is_proband = assays[assay_pos[a_fit]].analysis == "proband_only"
    if fit_trio:
        delta, a_trio, a_base = mid(fit_trio[0]), fit_trio[0]["assay"], fit_trio[0]["baseline_assay"]
        if fit_is_proband:  # y = p*f*s_fit ; delta = p*s_trio - p*f*s_base
            p_explained = (delta + y * s(a_base) / s(a_fit)) / s(a_trio)
            proband = y / (p_explained * s(a_fit))
        else:  # y = p*s_fit ; delta = p*s_trio - p*f*s_base
            p_explained = y / s(a_fit)
            proband = (p_explained * s(a_trio) - delta) / (p_explained * s(a_base))
    else:
        p_explained, proband = y / s(a_fit), 1.0

    notes = []
    if p_explained > 1.0:
        notes.append(
            f"fitted p_explained = {p_explained:.3f} exceeds 1: the knowledge base cannot account for the published "
            "yield under the reference assay definition; clipped to 1.0. Review the reference population and priors."
        )
        p_explained = 1.0
    if not 0.0 < proband <= 1.0:
        notes.append(f"fitted proband_only_factor = {proband:.3f} is outside (0, 1]; clipped. Review the targets.")
        proband = float(np.clip(proband, 0.05, 1.0))

    def predicted(assay_id: str) -> float:
        factor = proband if assays[assay_pos[assay_id]].analysis == "proband_only" else 1.0
        return p_explained * factor * float(raw[assay_pos[assay_id]])

    rows = []
    for t in targets:
        value = predicted(t["assay"]) - (predicted(t["baseline_assay"]) if "baseline_assay" in t else 0.0)
        lo, hi = (float(x) for x in t["range"])
        rows.append(
            {
                "id": t["id"],
                "role": t["role"],
                "published_range": [lo, hi],
                "model": round(value, 4),
                "within_range": bool(lo <= value <= hi),
                "source": t.get("source", ""),
                "verified_against_primary_source": bool(t.get("verified_against_primary_source", False)),
            }
        )

    result = {
        "p_explained": round(float(p_explained), 6),
        "proband_only_factor": round(float(proband), 6),
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "reference_population": {
            "mode": mode,
            "excluded_disorders": ref.get("exclude_disorders") or [],
            "queries": ref.get("queries") if mode == "queries" else None,
            "composition_by_unit_kind": composition,
            "largest_units": top_units,
        },
        "raw_detectable_fraction": {t.id: round(float(raw[i]), 6) for i, t in enumerate(assays)},
        "targets": rows,
        "notes": notes,
        "likelihood_parameters": cfg["phenotype"]["parameter_source"],
        "knowledge_base": kb.meta.get("versions", {}),
    }
    config.write_json(config.CALIBRATION_PATH, result)

    print(f"\nReference population: {mode}" + (f", excluding {', '.join(excluded)}" if excluded else ""))
    print(f"  {'unit kind':16s} {'share':>8s} {'reportable':>11s}")
    for kind, c in composition.items():
        print(f"  {kind:16s} {c['share']:>8.1%} {c['reportable_share']:>11.1%}")
    print("  raw detectable share: " + ", ".join(f"{t.id} {raw[i]:.1%}" for i, t in enumerate(assays)))
    print("\n  largest contributors (share of the reference population):")
    for r in top_units[:15]:
        label = f"{r['gene']} - {r['disease']}" if r["gene"] else r["disease"]
        found = ", ".join(f"{k} {v:.0%}" for k, v in r["detectable_by"].items() if v >= 0.005) or "no reference assay"
        print(f"    {r['share']:>6.1%}  {label[:52]:52s} {r['kind']:14s} [{found}]")

    print(f"\np_explained = {p_explained:.3f}    proband_only_factor = {proband:.3f}")
    print(f"\n{'target':24s} {'role':20s} {'published':>15s} {'model':>8s}  in range")
    for r in rows:
        published = f"{r['published_range'][0]:.2f}-{r['published_range'][1]:.2f}"
        print(f"{r['id']:24s} {r['role']:20s} {published:>15s} {r['model']:>8.3f}  {'yes' if r['within_range'] else 'NO'}")
    for note in notes:
        print(f"\nNOTE: {note}")
    unverified = [r["id"] for r in rows if not r["verified_against_primary_source"]]
    if unverified:
        print(f"\nNOTE: targets not yet verified against their primary source: {', '.join(unverified)}")
    print("\nfit_* rows match by construction; only 'holdout' rows test the model.")
    print(f"Saved {config.CALIBRATION_PATH}\nNext: python scripts/05_validate_real_cases.py --budgets <amounts>")


if __name__ == "__main__":
    main()
