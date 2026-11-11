"""Step 6 - recommend a testing pathway for one child.

    python scripts/06_recommend.py --patient patients/P001.yaml --budget 25000
    python scripts/06_recommend.py --patient some_phenopacket.json --budget 25000
    python scripts/06_recommend.py --case-key "ANKRD11/PMID_36446582_Alves_2019" --budget 25000

--patient   a YAML file following config/patient.template.yaml, or a GA4GH phenopacket JSON
--case-key  a real published case from the downloaded Phenopacket Store ("cohort/id" as listed in
            results/validation/cases.csv); only its phenotype is used
--budget    the most that can be spent on this child, in the menu currency (overrides the patient file)

Needs the knowledge base (step 2), the calibration (step 4) and config/test_menu.yaml with real prices.
Writes <out-dir>/<patient_id>.json and .md and prints the pathway.
"""

from __future__ import annotations

import argparse
import re

import _common
from phenofirst import config
from phenofirst.coverage import load_test_definitions
from phenofirst.engine import Patient
from phenofirst.evaluate import load_cases
from phenofirst.optimize import OptimiserError
from phenofirst.report import recommendation_markdown, yields_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_common_args(parser)
    _common.add_menu_args(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--patient", type=_common.Path)
    source.add_argument("--case-key")
    parser.add_argument("--cases", type=_common.Path, default=config.RAW_DIR / "phenopacket_store" / "all_phenopackets.zip")
    parser.add_argument("--budget", type=float, default=None)
    parser.add_argument(
        "--yields-only",
        action="store_true",
        help="no prices, no pathway: only the expected yield of each defined test for this phenotype "
        "(uses config/test_menu.yaml if it exists, otherwise the test definitions in the template)",
    )
    parser.add_argument("--out-dir", type=_common.Path, default=config.RESULTS_DIR / "recommendations")
    args = parser.parse_args()
    config.setup_logging(args.verbose)

    try:
        if args.yields_only:
            definitions = args.menu if args.menu.exists() else config.CONFIG_DIR / "test_menu.template.yaml"
            menu, left_out = load_test_definitions(definitions)
            engine = _common.load_engine(args.kb_dir, None, menu=menu)
        else:
            left_out = []
            engine = _common.load_engine(args.kb_dir, args.menu)
        if args.patient:
            patient = Patient.from_file(config.require_file(args.patient, "check the --patient path"))
        else:
            config.require_file(args.cases, "run: python scripts/01_download_data.py --only phenopacket_store")
            match = [c for c in load_cases(args.cases) if c["case_key"] == args.case_key]
            if not match:
                raise ValueError(f"case '{args.case_key}' not found in {args.cases}")
            patient = Patient.from_case(match[0])
            patient.patient_id = match[0]["case_key"]
        rec = engine.expected_yields(patient) if args.yields_only else engine.recommend(patient, args.budget)
    except (*_common.USER_ERRORS, OptimiserError) as exc:
        _common.fail(str(exc))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", rec["patient_id"])
    if args.yields_only:
        config.write_json(args.out_dir / f"{stem}.yields.json", rec)
        (args.out_dir / f"{stem}.yields.md").write_text(yields_markdown(rec), encoding="utf-8")
        print(f"\nPatient {rec['patient_id']} - expected yield of each test on its own (no prices used, not a pathway)")
        print("  features: " + "; ".join(t["label"] for t in rec["inputs"]["observed_terms"])[:240])
        for t in rec["standalone_tests"]:
            top = ", ".join(f"{c['gene'] or c['disease'][:28]} {c['yield']:.1%}" for c in t["top_contributors"][:3])
            print(f"  {t['name'][:52]:52s} {t['expected_yield']:6.1%}   {top}")
        print("  top of the differential:")
        for d in rec["differential"][:5]:
            label = f"{d['gene']} - {d['disease']}" if d.get("gene") else d["disease"]
            print(f"    {d['probability_given_known_disorder']:6.1%}  {label[:80]}")
        for note in left_out:
            print(f"  left out (definition incomplete): {note}")
        print(f"\nThis is not a diagnosis and not a pathway. Report: {args.out_dir / (stem + '.yields.md')}")
        return
    config.write_json(args.out_dir / f"{stem}.json", rec)
    (args.out_dir / f"{stem}.md").write_text(recommendation_markdown(rec), encoding="utf-8")

    cur = rec["inputs"]["currency"]
    path = rec["recommended_pathway"]
    print(f"\nPatient {rec['patient_id']} - budget {rec['inputs']['budget']:,.0f} {cur}")
    if not path["steps"]:
        print("No available test both fits the budget and adds a meaningful chance of diagnosis.")
    for s in path["steps"]:
        print(
            f"  {s['step']}. {s['name']:45s} {s['cost']:>10,.0f} {cur}   "
            f"reached {s['p_reach_this_step']:6.1%}   diagnoses here {s['yield_at_this_step']:6.1%}   cumulative {s['cumulative_yield']:6.1%}"
        )
        for c in (s.get("conditions_discriminated") or [])[:3]:
            label = f"{c['gene']} - {c['disease']}" if c.get("gene") else c["disease"]
            print(f"       {label[:70]:70s} {c['p_detected_by_this_test']:6.1%}")
    cpd = path["expected_cost_per_diagnosis"]
    print(
        f"Expected yield {path['expected_yield']:.1%}; expected spend {path['expected_cost']:,.0f} {cur} "
        f"(at most {path['worst_case_cost']:,.0f}); cost per diagnosis {f'{cpd:,.0f} {cur}' if cpd else '-'}"
    )
    for name, b in rec["baselines"].items():
        print(f"  vs {name:18s} yield {b['expected_yield']:6.1%}  expected spend {b['expected_cost']:>10,.0f}  [{' > '.join(b['tests']) or 'nothing affordable'}]")
    print(f"\nThis is a testing strategy, not a diagnosis. Full report: {args.out_dir / (stem + '.md')}")


if __name__ == "__main__":
    main()
