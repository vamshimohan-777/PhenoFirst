"""Step 7 - share one testing budget across several children.

    python scripts/07_allocate_cohort.py --patients-dir patients --total-budget 150000
    python scripts/07_allocate_cohort.py --patients-dir patients --total-budget 150000 --cost-basis expected

Answers "which of my patients should get the expensive test this month". Every patient file in the
folder (YAML per config/patient.template.yaml, or phenopacket JSON) gets its own set of efficient
pathways; one pathway per child is then chosen to maximise the total expected number of diagnoses
within the shared budget.

--cost-basis worst_case  (default) budget every chosen pathway in full, as if all tests were negative:
                         the total can never be exceeded.
--cost-basis expected    budget the expected spend (testing stops at the first diagnosis): funds more
                         children, but the realised total can exceed the budget.
--per-child-cap          optional ceiling on any single child's pathway.

Writes <out-dir>/allocation.csv and allocation.md.
"""

from __future__ import annotations

import argparse

import _common
import pandas as pd
from phenofirst import config, optimize
from phenofirst.engine import Patient
from phenofirst.evaluate import load_cases
from phenofirst.report import table_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_common_args(parser)
    _common.add_menu_args(parser)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--patients-dir", type=_common.Path, help="folder of patient YAML / phenopacket JSON files")
    group.add_argument(
        "--case-keys",
        help="comma-separated real published cases from the Phenopacket Store ('cohort/id'); only phenotypes are used",
    )
    parser.add_argument("--cases", type=_common.Path, default=config.RAW_DIR / "phenopacket_store" / "all_phenopackets.zip")
    parser.add_argument("--total-budget", type=float, required=True)
    parser.add_argument("--cost-basis", choices=["worst_case", "expected"], default="worst_case")
    parser.add_argument("--per-child-cap", type=float, default=None)
    parser.add_argument("--out-dir", type=_common.Path, default=config.RESULTS_DIR / "allocation")
    args = parser.parse_args()
    config.setup_logging(args.verbose)

    try:
        if args.patients_dir:
            files = sorted(p for p in args.patients_dir.glob("*") if p.suffix.lower() in {".yaml", ".yml", ".json"})
            if not files:
                raise ValueError(f"no patient files (*.yaml, *.json) in {args.patients_dir}")
            patients = [Patient.from_file(path) for path in files]
        else:
            wanted = [k.strip() for k in args.case_keys.split(",") if k.strip()]
            by_key = {c["case_key"]: c for c in load_cases(config.require_file(args.cases, "run step 01 first"))}
            missing = [k for k in wanted if k not in by_key]
            if missing:
                raise ValueError(f"case(s) not found in {args.cases}: {missing}")
            patients = []
            for key in wanted:
                patient = Patient.from_case(by_key[key])
                patient.patient_id = key
                patients.append(patient)
        engine = _common.load_engine(args.kb_dir, args.menu)
        menu = engine.menu
        assert menu is not None
        frontiers, context = [], []
        for patient in patients:
            post = engine.posterior(patient)
            tables, candidates, _mass, _p = engine.tables_for(engine.atom_mass(post), patient.prior_tests)
            cap = min(x for x in (args.per_child_cap, patient.budget, float("inf")) if x is not None)
            frontiers.append(optimize.frontier(tables, args.cost_basis, None if cap == float("inf") else cap))
            context.append((patient, tables, candidates))
    except (*_common.USER_ERRORS, optimize.OptimiserError) as exc:
        _common.fail(str(exc))

    chosen = optimize.allocate_budget(frontiers, args.total_budget)
    rows = []
    for (patient, tables, candidates), points, pick in zip(context, frontiers, chosen):
        point = points[pick]
        order = tables.order(int(point["subset"]))
        rows.append(
            {
                "patient_id": patient.patient_id,
                "pathway": " > ".join(menu.tests[candidates[t]].id for t in order) or "no testing this round",
                "expected_yield": round(float(point["yield"]), 4),
                "budgeted_cost": round(float(point["cost"]), 2),
                "worst_case_cost": round(float(point["worst_case_cost"]), 2),
                "expected_cost": round(float(point["expected_cost"]), 2),
                "best_possible_yield": round(float(points[-1]["yield"]), 4),
            }
        )
    table = pd.DataFrame(rows).sort_values("expected_yield", ascending=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_dir / "allocation.csv", index=False)
    total_cost, total_yield = table["budgeted_cost"].sum(), table["expected_yield"].sum()
    md = [
        "# PhenoFirst budget allocation",
        "",
        f"{len(table)} children; shared budget {args.total_budget:,.0f} {menu.currency}; cost basis: {args.cost_basis}.",
        f"Budgeted {total_cost:,.0f} {menu.currency}; expected diagnoses {total_yield:.2f}.",
        "",
        table_markdown(
            table.to_dict(orient="records"),
            [("patient_id", "Child"), ("pathway", "Pathway"), ("expected_yield", "Expected yield"), ("budgeted_cost", "Budgeted"), ("worst_case_cost", "If all negative"), ("best_possible_yield", "Yield with unlimited funds")],
        ),
        "This allocates a testing budget. It does not make or exclude a diagnosis for any child.",
    ]
    (args.out_dir / "allocation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(table.to_string(index=False))
    print(f"\nBudgeted {total_cost:,.0f} of {args.total_budget:,.0f} {menu.currency}; expected diagnoses {total_yield:.2f}. Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
