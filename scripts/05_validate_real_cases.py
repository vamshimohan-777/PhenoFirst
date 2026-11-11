"""Step 5 - retrospective validation on real published cases with a known molecular diagnosis.

    python scripts/05_validate_real_cases.py --budgets 8000,20000,45000
    python scripts/05_validate_real_cases.py --ranking-only            # no menu needed

Cases: the 'holdout' half of the Phenopacket Store (never used for tuning). The model sees only each
case's HPO terms. A case with a neurodevelopmental feature is scored as a developmental-clinic patient
(clinic prior); any other case is scored with the general prior. Reported, for all cases and for the
developmental subset:

  1. Phenotype engine: rank of the true disorder and gene.
  2. Pathways (needs the centre's menu and one or more per-child budgets, in the menu currency):
     would the recommended pathway have contained a test able to detect the actual causal variant, at
     what expected spend - against exome-first, microarray-first and cheapest-first under the same budget.
  3. Equity strata: the same metrics split by how richly the true disorder is annotated in HPO and by
     the geographic scope of its Orphanet prevalence evidence.

Outputs in results/validation/: cases.csv, pathways.csv, summary.json, summary.md

Read the limits in the summary: these are published, solved cases (yield is conditional on a diagnosis
existing), many were themselves sources for HPO annotations, and they carry no ancestry labels.
"""

from __future__ import annotations

import argparse

import _common
import pandas as pd
from phenofirst import config
from phenofirst.evaluate import CaseEvaluator, load_cases, pathway_summary, rank_summary
from phenofirst.report import table_markdown
from tqdm import tqdm

LIMITS = [
    "All cases are published, molecularly solved cases: rates are conditional on a diagnosis existing and "
    "say nothing about absolute yield in an unselected clinic.",
    "Many of these case reports were also sources for the HPO disease annotations, so phenotype matching "
    "is optimistic relative to a new patient.",
    "Published cases are described more completely than a first consultation allows.",
    "Detection of each case's variant uses the assay capabilities entered in the test menu.",
    "The cases carry no ancestry labels; the equity strata use annotation depth and the geography of "
    "prevalence evidence as proxies. An ancestry-stratified audit needs ancestry-labelled cases.",
    "Prospective validity cannot be established retrospectively; that needs a trial.",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_common_args(parser)
    _common.add_menu_args(parser)
    parser.add_argument("--cases", type=_common.Path, default=config.RAW_DIR / "phenopacket_store" / "all_phenopackets.zip")
    parser.add_argument("--budgets", default="", help="comma-separated per-child budgets in the menu currency (your real figures)")
    parser.add_argument("--ranking-only", action="store_true", help="phenotype-engine metrics only; no menu, budget or calibration")
    parser.add_argument("--split", choices=["holdout", "tune", "all"], default="holdout")
    parser.add_argument("--max-cases", type=int, default=0, help="evaluate at most this many cases (0 = all)")
    parser.add_argument("--out-dir", type=_common.Path, default=config.RESULTS_DIR / "validation")
    args = parser.parse_args()
    config.setup_logging(args.verbose)

    budgets = sorted({float(b) for b in args.budgets.split(",") if b.strip()})
    if not args.ranking_only and not budgets:
        _common.fail("give --budgets (real per-child budgets in the menu currency) or use --ranking-only")
    try:
        config.require_file(args.cases, "run: python scripts/01_download_data.py --only phenopacket_store")
        engine = _common.load_engine(args.kb_dir, None if args.ranking_only else args.menu, need_calibration=not args.ranking_only)
    except _common.USER_ERRORS as exc:
        _common.fail(str(exc))
    # published cases span all ages: do not assume a child when the age is not recorded
    engine.cfg["prior"]["assume_paediatric_when_age_missing"] = False
    evaluator = CaseEvaluator(engine)
    kb = engine.kb

    cases = sorted(load_cases(args.cases), key=lambda c: c["case_key"])
    if args.split != "all":
        cases = [c for c in cases if c["split"] == args.split]
    if args.max_cases and len(cases) > args.max_cases:
        step = len(cases) / args.max_cases
        cases = [cases[int(i * step)] for i in range(args.max_cases)]

    case_rows, path_rows = [], []
    for case in tqdm(cases, desc="cases", unit="case"):
        truth = evaluator.truth(case)
        row = {
            "case_key": case["case_key"],
            "cohort": case["cohort"],
            "disease_id": case["disease_id"],
            "disease_label": case["disease_label"],
            "gene": truth["gene"],
            "variant_class": truth["variant_class"],
            "age_months": case["age_months"],
            "developmental": evaluator.is_dd_case(case),
            "disease_in_kb": truth["disease_idx"] is not None,
            "unit_in_kb": truth["unit_idx"] is not None,
        }
        if truth["disease_idx"] is not None:
            d = kb.diseases.iloc[truth["disease_idx"]]
            row["n_annotations"] = int(d["n_annotations"])
            row["prevalence_evidence"] = _prevalence_stratum(d["prevalence_source"])
        try:
            ranked = evaluator.rank(case, truth)
        except ValueError:
            row["usable"] = False
            case_rows.append(row)
            continue
        post = ranked.pop("_posterior")
        row.update(ranked)
        row["usable"] = True
        case_rows.append(row)
        if not args.ranking_only:
            path_rows.extend(evaluator.pathways(case, truth, post, budgets))

    cases_df = pd.DataFrame(case_rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_df.to_csv(args.out_dir / "cases.csv", index=False)
    usable = cases_df[cases_df["usable"]].copy()
    if usable.empty:
        _common.fail("no usable cases")
    known = usable.dropna(subset=["n_annotations"]) if "n_annotations" in usable else usable.iloc[0:0]
    if not known.empty:
        usable.loc[known.index, "annotation_depth"] = pd.qcut(
            known["n_annotations"].rank(method="first"), 3, labels=["sparse third", "middle third", "rich third"]
        ).astype(str)

    strata = {"all cases": usable, "developmental subset": usable[usable["developmental"]]}
    summary: dict = {
        "split": args.split,
        "n_cases_read": len(cases_df),
        "n_usable": int(len(usable)),
        "n_disease_not_in_kb": int((~usable["disease_in_kb"]).sum()),
        "likelihood_parameters": engine.cfg["phenotype"]["parameter_source"],
        "knowledge_base": kb.meta.get("versions", {}),
        "ranking": {},
        "limits": LIMITS,
    }
    md = ["# PhenoFirst retrospective validation on real published cases", ""]
    md += [f"Split: **{args.split}**; {len(usable)} usable cases; likelihood parameters: {summary['likelihood_parameters']}.", ""]
    md += ["## Phenotype engine: rank of the true diagnosis", ""]
    rank_rows = []
    for name, df in strata.items():
        for column, label in (("disease_rank", "disorder"), ("gene_rank", "gene")):
            if column in df:
                stats = rank_summary(df, column)
                summary["ranking"][f"{name} / {label}"] = stats
                rank_rows.append({"cases": name, "target": label, **stats})
    for column, label in (("variant_class", "variant class"), ("annotation_depth", "HPO annotation depth"), ("prevalence_evidence", "prevalence evidence")):
        if column not in usable or "gene_rank" not in usable:
            continue
        for value, df in usable.groupby(column):
            stats = rank_summary(df, "gene_rank")
            summary["ranking"][f"{label}={value} / gene"] = stats
            rank_rows.append({"cases": f"{label}: {value}", "target": "gene", **stats})
    md.append(
        table_markdown(
            rank_rows,
            [("cases", "Cases"), ("target", "Target"), ("n", "n"), ("top1", "Top-1"), ("top5", "Top-5"), ("top10", "Top-10"), ("top50", "Top-50"), ("median_rank", "Median rank"), ("mean_reciprocal_rank", "MRR")],
        )
    )

    if path_rows:
        paths = pd.DataFrame(path_rows).merge(
            usable[["case_key", "developmental", "variant_class"] + [c for c in ("annotation_depth", "prevalence_evidence") if c in usable]],
            on="case_key",
        )
        paths.to_csv(args.out_dir / "pathways.csv", index=False)
        vcfg = engine.cfg["validation"]
        n_boot, seed = int(vcfg["bootstrap_replicates"]), int(vcfg["seed"])
        columns = [
            ("budget", f"Budget ({engine.menu.currency})"), ("strategy", "Strategy"), ("n_cases", "n"),
            ("diagnostic_rate", "Diagnosis reachable"), ("diagnostic_rate_ci95", "95% CI"),
            ("mean_spend", "Mean spend"), ("cost_per_diagnosis", "Cost per diagnosis"),
            ("cost_per_diagnosis_ci95", "95% CI"), ("mean_tests_ordered", "Tests ordered"),
        ]  # fmt: skip
        summary["pathways"] = {}
        groups = {"all cases": paths, "developmental subset": paths[paths["developmental"]]}
        for column, label in (("variant_class", "variant class"), ("annotation_depth", "HPO annotation depth"), ("prevalence_evidence", "prevalence evidence")):
            if column in paths:
                for value, df in paths[paths["developmental"]].groupby(column):
                    groups[f"developmental subset, {label}: {value}"] = df
        md += ["", "## Pathways under a budget", "", f"Menu: {engine.menu.path} ({engine.menu.centre}).", ""]
        for name, df in groups.items():
            if df.empty:
                continue
            table = pathway_summary(df, n_boot, seed)
            summary["pathways"][name] = table.to_dict(orient="records")
            md += [f"### {name}", "", table_markdown(table.to_dict(orient="records"), columns)]
    md += ["", "## Limits", ""] + [f"- {x}" for x in LIMITS]

    config.write_json(args.out_dir / "summary.json", summary)
    (args.out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n{len(usable)} cases evaluated. Results: {args.out_dir}")
    for key, stats in summary["ranking"].items():
        if stats.get("n") and key.startswith(("all cases", "developmental subset")):
            print(f"  {key:38s} n={stats['n']:5d}  top1={stats['top1']:.1%}  top10={stats['top10']:.1%}  median rank={stats['median_rank']:.0f}")
    if path_rows:
        table = pd.DataFrame(summary["pathways"].get("developmental subset") or summary["pathways"]["all cases"])
        print("\nDevelopmental subset - diagnosis reachable / mean spend, by budget and strategy:")
        for r in table.itertuples(index=False):
            print(f"  budget {r.budget:>10,.0f}  {r.strategy:18s} {r.diagnostic_rate:6.1%}   {r.mean_spend:>10,.0f}")


def _prevalence_stratum(source: str) -> str:
    """'orphanet:<type class>:<geography>' -> geography stratum of the prevalence evidence behind the prior."""
    if source == "default:regional_records_only":
        return "founder-population records only (default prior)"
    if not source.startswith("orphanet:"):
        return "none (default prior)"
    geo = source.split(":")[-1]
    if geo == "share_of_umbrella_disorder":
        return "inherited from umbrella disorder"
    if geo == "Worldwide":
        return "worldwide"
    if geo.startswith(("single country", "several countries")):
        return geo.split(" (")[0]
    return f"{geo} only"


if __name__ == "__main__":
    main()
