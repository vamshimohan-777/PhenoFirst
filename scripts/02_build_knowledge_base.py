"""Step 2 - build the knowledge base from the downloaded datasets.

    python scripts/02_build_knowledge_base.py

Reads data/raw/, writes data/processed/kb/. Takes a few minutes; the ClinVar pass dominates.
Besides the model files it writes review tables so the curation logic can be inspected:

    kb/review_chromosomal_units.tsv   how each chromosomal disorder was typed (class, locus, size source)
    kb/review_top_prior_units.tsv     the 200 units with the highest prior
    kb/review_spectrum_sources.tsv    where each unit's variant-class spectrum came from
"""

from __future__ import annotations

import argparse

import _common
from phenofirst import config, kb, sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=_common.Path, default=config.KB_DIR)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    config.setup_logging(args.verbose)
    try:
        base = kb.build()
    except (FileNotFoundError, sources.SourceFormatError) as exc:
        _common.fail(str(exc))
    base.save(args.out_dir)

    units, atoms = base.units, base.atoms
    chrom = units[units["kind"] == "chromosomal"]
    lesion = atoms.groupby("unit_idx")["vclass"].agg(lambda s: "+".join(sorted(set(s))))
    chrom.assign(lesion=chrom.index.map(lesion))[
        ["disease_id", "disease_name", "lesion", "bands", "marker_genes", "prior_per_100k", "spectrum_source"]
    ].to_csv(args.out_dir / "review_chromosomal_units.tsv", sep="\t", index=False)
    units.sort_values("prior_per_100k", ascending=False).head(200)[
        ["disease_id", "disease_name", "gene", "kind", "prior_per_100k", "inheritance", "validity_class", "spectrum_source"]
    ].to_csv(args.out_dir / "review_top_prior_units.tsv", sep="\t", index=False)
    units["spectrum_source"].str.replace(r":.*", "", regex=True).value_counts().rename_axis("source").to_frame(
        "units"
    ).to_csv(args.out_dir / "review_spectrum_sources.tsv", sep="\t")

    counts = base.meta["counts"]
    print(f"\nKnowledge base written to {args.out_dir}")
    print(f"  phenotype terms : {counts['phenotype_terms']}")
    print(f"  disorders       : {counts['disorders']} ({counts['umbrella_disorders_absorbed']} umbrella entries absorbed)")
    print(f"  units           : {counts['units']}")
    print(f"  atoms           : {counts['atoms']}")
    print(f"  ClinVar P/LP    : {counts['clinvar_plp_records']} records")
    print(f"  validity        : {counts['validity_classes']}")
    if base.meta["unverified_mechanism_overrides"]:
        print("  WARNING: unverified entries in config/mechanism_overrides.yaml:", "; ".join(base.meta["unverified_mechanism_overrides"]))
    print("Next: python scripts/03_tune_likelihood.py")


if __name__ == "__main__":
    main()
