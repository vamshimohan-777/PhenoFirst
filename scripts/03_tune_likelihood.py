"""Step 3 - tune the phenotype-likelihood parameters on real, molecularly diagnosed cases.

    python scripts/03_tune_likelihood.py
    python scripts/03_tune_likelihood.py --subset all          # also non-developmental cases
    python scripts/03_tune_likelihood.py --max-cases 1500      # faster

Uses the 'tune' half of the Phenopacket Store cases (a fixed hash split; the other half is kept
untouched for scripts/05_validate_real_cases.py). By default only developmental presentations are used
- the population the tool is for - and they are scored exactly as a clinic patient would be (clinic
prior, developmental terms scored among developmental disorders). For every combination of

    unmatched_lr          floor on the likelihood ratio of an observed feature the disorder does not explain
    excluded_lr_floor     floor on the likelihood ratio of a feature recorded as absent that the disorder has
    evidence_temperature  exponent tempering the product of per-term likelihood ratios

it computes the posterior probability of each case's true disorder and keeps the combination with the
highest mean log posterior. Result: data/processed/tuned_likelihood.json (picked up automatically).
"""

from __future__ import annotations

import argparse

import _common
import numpy as np
from phenofirst import config
from phenofirst.engine import PhenoFirstEngine
from phenofirst.evaluate import load_cases
from phenofirst.kb import KnowledgeBase
from scipy.special import logsumexp
from tqdm import tqdm


def _floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_common_args(parser)
    parser.add_argument("--cases", type=_common.Path, default=config.RAW_DIR / "phenopacket_store" / "all_phenopackets.zip")
    parser.add_argument("--subset", choices=["developmental", "all"], default="developmental")
    parser.add_argument("--alphas", default="0.02,0.05,0.1,0.2,0.4,0.6,0.8,1.0", help="unmatched_lr grid")
    parser.add_argument("--excluded-floors", default="0.05,0.2,0.4,0.6,0.8,1.0", help="excluded_lr_floor grid")
    parser.add_argument("--taus", default="0.25,0.35,0.5,0.7,0.85,1.0,1.25,1.5", help="evidence_temperature grid")
    parser.add_argument("--max-cases", type=int, default=0, help="use at most this many tuning cases (0 = all)")
    args = parser.parse_args()
    config.setup_logging(args.verbose)
    try:
        config.require_file(args.cases, "run: python scripts/01_download_data.py --only phenopacket_store")
        kb = KnowledgeBase.load(args.kb_dir)
    except FileNotFoundError as exc:
        _common.fail(str(exc))

    cfg = config.load_model_config()
    engine = PhenoFirstEngine(kb, cfg)
    pheno = engine.pheno
    alphas, floors, taus = _floats(args.alphas), _floats(args.excluded_floors), _floats(args.taus)
    if max(alphas) > 1.0 or max(floors) > 1.0:
        _common.fail("--alphas and --excluded-floors must not exceed 1 (1 = that kind of evidence carries no penalty)")

    cases = sorted((c for c in load_cases(args.cases) if c["split"] == "tune"), key=lambda c: c["case_key"])

    # disorder-level priors (no age filter: published cases span all ages)
    n_dis = len(kb.diseases)
    log_prior = np.log(np.bincount(engine.unit_disease, weights=engine.unit_prior, minlength=n_dis))
    asc = np.ones(n_dis)
    asc[engine.unit_disease] = engine.unit_asc  # identical for all units of a disorder
    log_prior_clinic = log_prior + np.log(asc)

    prepared = []
    skipped_disease = skipped_terms = skipped_subset = 0
    for case in cases:
        d = kb.member_to_disease.get(case["disease_id"])
        observed, _ = pheno.clean_terms(case["observed"])
        excluded, _ = pheno.clean_terms(case["excluded"])
        developmental = pheno.is_developmental(observed)
        if args.subset == "developmental" and not developmental:
            skipped_subset += 1
        elif d is None:
            skipped_disease += 1
        elif not observed:
            skipped_terms += 1
        else:
            prepared.append((d, observed, excluded, developmental))
    if args.max_cases and len(prepared) > args.max_cases:
        step = len(prepared) / args.max_cases  # an even, deterministic thinning of the sorted list
        prepared = [prepared[int(i * step)] for i in range(args.max_cases)]
    if not prepared:
        _common.fail("no tuning case has a diagnosis present in the knowledge base")

    shape = (len(floors), len(alphas), len(taus))
    sum_logp, top10 = np.zeros(shape), np.zeros(shape)
    n_with_excluded = 0
    for d, observed, excluded, developmental in tqdm(prepared, desc="tuning cases", unit="case"):
        obs, exc = pheno.raw_ratio_stacks(observed, excluded, ascertained=developmental)
        prior = log_prior_clinic if developmental and pheno.ascertainment_enabled else log_prior
        has_excluded = exc.shape[0] > 0
        n_with_excluded += int(has_excluded)
        absent = [np.log(np.maximum(exc, f)).sum(axis=0) for f in floors] if has_excluded else [np.zeros(n_dis)]
        for ai, alpha in enumerate(alphas):
            present = np.log(np.maximum(obs, alpha)).sum(axis=0)
            for fi, absent_evidence in enumerate(absent):
                evidence = present + absent_evidence
                for ti, tau in enumerate(taus):
                    logw = prior + tau * evidence
                    logp = logw[d] - logsumexp(logw)
                    hit = float((logw > logw[d]).sum() < 10)
                    if has_excluded:
                        sum_logp[fi, ai, ti] += logp
                        top10[fi, ai, ti] += hit
                    else:  # no absent features recorded: the excluded floor is irrelevant for this case
                        sum_logp[:, ai, ti] += logp
                        top10[:, ai, ti] += hit
    used = len(prepared)

    mean_logp = sum_logp / used
    best_f, best_a, best_t = (int(i) for i in np.unravel_index(int(np.argmax(mean_logp)), mean_logp.shape))
    result = {
        "unmatched_lr": alphas[best_a],
        "excluded_lr_floor": floors[best_f],
        "evidence_temperature": taus[best_t],
        "criterion": "mean log posterior probability of the true disorder",
        "mean_log_posterior": float(mean_logp[best_f, best_a, best_t]),
        "top10_accuracy": float(top10[best_f, best_a, best_t] / used),
        "subset": args.subset,
        "clinic_prior_used": bool(pheno.ascertainment_enabled),
        "n_cases_used": used,
        "n_cases_with_excluded_features": n_with_excluded,
        "n_cases_not_developmental": skipped_subset,
        "n_cases_disorder_not_in_kb": skipped_disease,
        "n_cases_no_usable_terms": skipped_terms,
        "split": "tune (sha1 of cohort/case id, even)",
        "cases_file": str(args.cases),
        "knowledge_base": kb.meta.get("versions", {}),
        "grid": {
            "excluded_floors": floors,
            "alphas": alphas,
            "taus": taus,
            "axes": "mean_log_posterior[excluded_floor][alpha][tau]",
            "mean_log_posterior": mean_logp.round(4).tolist(),
            "top10_accuracy": (top10 / used).round(4).tolist(),
        },
    }
    config.write_json(config.TUNED_PATH, result)

    print(
        f"\nTuned on {used} real cases, subset '{args.subset}' "
        f"({n_with_excluded} record absent features; {skipped_disease} skipped: disorder not in knowledge base)."
    )
    print("best mean log posterior for each excluded_lr_floor:")
    for fi, f in enumerate(floors):
        a_i, t_i = (int(i) for i in np.unravel_index(int(np.argmax(mean_logp[fi])), mean_logp[fi].shape))
        print(f"  floor {f:>5.2f}: {mean_logp[fi].max():>8.3f}  (unmatched_lr {alphas[a_i]}, temperature {taus[t_i]})")
    print(f"\nat excluded_lr_floor = {floors[best_f]} (rows: unmatched_lr, columns: evidence_temperature)")
    print("            " + "".join(f"{t:>9.2f}" for t in taus))
    for a, row in zip(alphas, mean_logp[best_f]):
        print(f"  {a:>8.3f}  " + "".join(f"{v:>9.3f}" for v in row))
    print(
        f"\nSelected unmatched_lr={alphas[best_a]}, excluded_lr_floor={floors[best_f]}, "
        f"evidence_temperature={taus[best_t]} (top-10 accuracy {top10[best_f, best_a, best_t] / used:.1%})."
    )
    # a floor of 1 is a natural bound (no penalty), so reaching it is not a grid problem
    alpha_on_edge = best_a == 0 or (best_a == len(alphas) - 1 and alphas[best_a] < 1.0)
    floor_on_edge = best_f == 0 or (best_f == len(floors) - 1 and floors[best_f] < 1.0)
    if alpha_on_edge or floor_on_edge or best_t in (0, len(taus) - 1):
        print("NOTE: the optimum is on the edge of the grid; widen the grids and rerun.")
    if alphas[best_a] >= 1.0:
        print("NOTE: unmatched_lr = 1 was selected: an observed feature a disorder does not explain carries no penalty.")
    if floors[best_f] >= 1.0:
        print("NOTE: excluded_lr_floor = 1 was selected: absent features cannot count against a disorder.")
    print(f"Saved {config.TUNED_PATH}\nNext: python scripts/04_calibrate_yields.py")


if __name__ == "__main__":
    main()
