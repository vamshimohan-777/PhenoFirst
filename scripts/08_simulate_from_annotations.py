"""OPTIONAL, not part of the default pipeline - the annotation-derived simulation in the validation plan.

    python scripts/08_simulate_from_annotations.py --n 2000 --budgets 8000,20000,45000

This is the one script that produces simulated records, and only when you run it. It builds no stand-in
datasets: each simulated child is drawn from the real knowledge base - a developmental disorder sampled
by its Orphanet-based prior, its HPO features sampled by their annotated frequencies, and its causal
variant class sampled from the disorder's real spectrum - then degraded the way a first consultation
degrades a phenotype (a limited number of features, some recorded less specifically, some unrelated).
It then checks whether the pathway recommended from the phenotype would have reached that diagnosis,
against the same fixed strategies and budgets as scripts/05_validate_real_cases.py.

Because the simulated children come from the same annotations the model reasons with, this measures
robustness to incomplete and noisy phenotyping, NOT real-world accuracy. Everything it writes goes to
results/simulation/ and is labelled SIMULATED. The real-case results in results/validation/ are the
primary evidence.
"""

from __future__ import annotations

import argparse

import _common
import numpy as np
import pandas as pd
from phenofirst import config
from phenofirst.evaluate import CaseEvaluator, pathway_summary, rank_summary
from phenofirst.report import table_markdown
from tqdm import tqdm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_common_args(parser)
    _common.add_menu_args(parser)
    parser.add_argument("--n", type=int, required=True, help="number of simulated children")
    parser.add_argument("--budgets", required=True, help="comma-separated per-child budgets in the menu currency")
    parser.add_argument("--max-terms", type=int, default=8, help="features recorded per child")
    parser.add_argument("--p-imprecise", type=float, default=0.25, help="chance a feature is recorded one level less specifically")
    parser.add_argument("--noise-terms", type=int, default=1, help="unrelated features added per child")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out-dir", type=_common.Path, default=config.RESULTS_DIR / "simulation")
    args = parser.parse_args()
    config.setup_logging(args.verbose)
    budgets = sorted({float(b) for b in args.budgets.split(",") if b.strip()})
    try:
        engine = _common.load_engine(args.kb_dir, args.menu)
    except _common.USER_ERRORS as exc:
        _common.fail(str(exc))
    kb, cov = engine.kb, engine.coverage
    evaluator = CaseEvaluator(engine)
    rng = np.random.default_rng(args.seed)
    root = engine.cfg["phenotype"]["root_term"]

    # eligible: testable, reportable, childhood-onset disorders annotated with a neurodevelopmental feature
    dd_cols = [kb.term_index[t] for t in engine.cfg["validation"]["dd_root_terms"] if t in kb.term_index]
    is_dd = np.asarray(kb.U[:, dd_cols].sum(axis=1)).ravel() > 0
    units = kb.units
    eligible = (
        units["kind"].isin(["monogenic", "chromosomal"]).to_numpy()
        & (units["validity_weight"].to_numpy() > 0)
        & ~units["adult_onset_only"].to_numpy()
        & is_dd[units["disease_idx"].to_numpy()]
    )
    has_atoms = np.zeros(len(units), dtype=bool)
    has_atoms[np.unique(cov.atom_unit)] = True
    eligible &= has_atoms
    idx = np.flatnonzero(eligible)
    if idx.size == 0:
        _common.fail("no eligible units to simulate from")
    weights = engine.unit_prior[idx] / engine.unit_prior[idx].sum()

    annotations = {int(d): (g["term"].to_numpy(), g["freq"].to_numpy()) for d, g in kb.annotations.groupby("disease_idx")}
    noise_pool = np.flatnonzero((kb.bg > 0) & (kb.bg <= 0.2))
    noise_p = kb.bg[noise_pool] / kb.bg[noise_pool].sum()
    atoms_of: dict[int, np.ndarray] = {}

    case_rows, path_rows = [], []
    for i in tqdm(range(args.n), desc="SIMULATED children", unit="child"):
        u = int(rng.choice(idx, p=weights))
        d = int(units["disease_idx"].iat[u])
        terms, freqs = annotations[d]
        present = terms[rng.random(len(terms)) < freqs]
        if present.size == 0:
            present = terms[[int(np.argmax(freqs))]]
        if present.size > args.max_terms:
            present = rng.choice(present, size=args.max_terms, replace=False)
        observed = []
        for term in present:
            parents = [p for p in kb.hpo.parents.get(term, []) if p in kb.term_index and p != root]
            observed.append(str(rng.choice(parents)) if parents and rng.random() < args.p_imprecise else str(term))
        for j in rng.choice(noise_pool, size=args.noise_terms, p=noise_p):
            observed.append(kb.term_ids[int(j)])
        if u not in atoms_of:
            atoms_of[u] = np.flatnonzero(cov.atom_unit == u)
        atoms = atoms_of[u]
        atom = int(rng.choice(atoms, p=cov.atom_share[atoms] / cov.atom_share[atoms].sum()))

        case = {
            "case_key": f"SIMULATED_{i:06d}",
            "case_id": f"SIMULATED_{i:06d}",
            "observed": list(dict.fromkeys(observed)),
            "excluded": [],
            "sex": None,
            "age_months": None,
            "disease_id": units["disease_id"].iat[u],
            "gene": units["gene"].iat[u],
            "variants": [],
        }
        truth = {"disease_idx": d, "gene": case["gene"], "unit_idx": u, "variant_class": "simulated"}
        ranked = evaluator.rank(case, truth, developmental=True)  # simulated as developmental-clinic children
        post = ranked.pop("_posterior")
        case_rows.append({"case_key": case["case_key"], "SIMULATED": True, "disease_id": case["disease_id"], "gene": case["gene"], **ranked})
        assert engine.det is not None
        path_rows.extend(evaluator.pathways(case, truth, post, budgets, det_true=engine.det[:, atom]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_df, paths = pd.DataFrame(case_rows), pd.DataFrame(path_rows)
    paths["SIMULATED"] = True
    cases_df.to_csv(args.out_dir / "SIMULATED_cases.csv", index=False)
    paths.to_csv(args.out_dir / "SIMULATED_pathways.csv", index=False)
    vcfg = engine.cfg["validation"]
    table = pathway_summary(paths, int(vcfg["bootstrap_replicates"]), int(vcfg["seed"]))
    summary = {
        "SIMULATED": True,
        "what_this_is": "Children simulated from the knowledge base's own annotations; a robustness check, not accuracy.",
        "settings": {k: getattr(args, k) for k in ("n", "max_terms", "p_imprecise", "noise_terms", "seed")},
        "ranking": {"disorder": rank_summary(cases_df, "disease_rank"), "gene": rank_summary(cases_df, "gene_rank")},
        "pathways": table.to_dict(orient="records"),
    }
    config.write_json(args.out_dir / "SIMULATED_summary.json", summary)
    assert engine.menu is not None
    md = [
        "# SIMULATED children - robustness check (not real patients, not accuracy)",
        "",
        f"{args.n} children simulated from HPO annotations: up to {args.max_terms} features, "
        f"{args.p_imprecise:.0%} recorded less specifically, {args.noise_terms} unrelated feature(s) added.",
        "",
        table_markdown(
            table.to_dict(orient="records"),
            [("budget", f"Budget ({engine.menu.currency})"), ("strategy", "Strategy"), ("n_cases", "n"), ("diagnostic_rate", "Diagnosis reachable"), ("diagnostic_rate_ci95", "95% CI"), ("mean_spend", "Mean spend"), ("cost_per_diagnosis", "Cost per diagnosis")],
        ),
    ]
    (args.out_dir / "SIMULATED_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSIMULATED results (robustness check only) written to {args.out_dir}")
    print(table[["budget", "strategy", "diagnostic_rate", "mean_spend", "cost_per_diagnosis"]].to_string(index=False))


if __name__ == "__main__":
    main()
