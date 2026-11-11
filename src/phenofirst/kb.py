"""Knowledge base: disorders, aetiology units, variant-class spectra and the phenotype matrix.

An *aetiology unit* is one way a child can have a disorder: a (disorder, gene) pair, a chromosomal
disorder, or a disorder with no known molecular test target. Each unit carries a prior (Orphanet
prevalence), a validity weight (ClinGen / Gene2Phenotype) and a spectrum of *atoms* - the variant
classes and sizes that cause it (ClinVar, Orphanet classification, curated overrides). Test coverage
is later evaluated atom by atom.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config, sources
from .hpo import HPO

log = logging.getLogger(__name__)

VCLASSES = ("snv_indel", "cnv", "aneuploidy", "repeat_expansion", "upd_imprinting", "mtdna", "sv_other", "undetectable")
VCLASS_CODE = {name: i for i, name in enumerate(VCLASSES)}

INHERITANCE_ROOTS = {"HP:0000007": "AR", "HP:0000006": "AD", "HP:0001417": "XL", "HP:0001427": "MT"}
ONSET_ROOT = "HP:0003674"
ADULT_ONSET = "HP:0003581"

VALIDITY_RANK = {"definitive": 6, "strong": 5, "moderate": 4, "limited": 3, "disputed": 2, "refuted": 1, "no_known": 0}
_CLINGEN_CLASS = {
    "definitive": "definitive", "strong": "strong", "moderate": "moderate", "limited": "limited",
    "disputed": "disputed", "refuted": "refuted", "no known disease relationship": "no_known",
}  # fmt: skip
_G2P_CLASS = {
    "definitive": "definitive", "strong": "strong", "moderate": "moderate", "limited": "limited",
    "disputed": "disputed", "refuted": "refuted",
    # terms used in Gene2Phenotype releases before 2023
    "confirmed": "definitive", "probable": "strong", "possible": "limited", "both rd and if": "definitive",
}  # fmt: skip
_NAMESPACE_RANK = {"OMIM": 0, "ORPHA": 1, "DECIPHER": 2}
_NAME_BAND = re.compile(r"(?<![0-9A-Za-z.])(\d{1,2}|X|Y)([pq])(\d{2})?(?![A-Za-z])")
_ARM_PHRASE = re.compile(r"(short|long) arm of (?:the )?chromosome (\d{1,2}|X|Y)", re.I)


# =========================================================================== container
@dataclass
class KnowledgeBase:
    hpo: HPO
    term_ids: list[str]
    diseases: pd.DataFrame
    units: pd.DataFrame
    atoms: pd.DataFrame
    annotations: pd.DataFrame  # pooled direct annotations: disease_idx, term, freq
    U: sp.csc_matrix  # disease x term: highest annotated frequency of the term or any descendant
    bg: np.ndarray  # background frequency of each term across disorders
    cnv_edges: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.term_index = {t: i for i, t in enumerate(self.term_ids)}
        self.member_to_disease: dict[str, int] = {}
        for idx, members in zip(self.diseases.index, self.diseases["members"]):
            for member in members.split(";"):
                self.member_to_disease[member] = int(idx)

    # ------------------------------------------------------------------ persistence
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.hpo.to_json(directory / "hpo.json")
        pd.DataFrame({"term_id": self.term_ids, "name": [self.hpo.label(t) for t in self.term_ids]}).to_parquet(
            directory / "terms.parquet"
        )
        self.diseases.to_parquet(directory / "diseases.parquet")
        self.units.to_parquet(directory / "units.parquet")
        self.atoms.to_parquet(directory / "atoms.parquet")
        self.annotations.to_parquet(directory / "annotations.parquet")
        sp.save_npz(directory / "phenotype_matrix.npz", self.U.tocsc())
        np.save(directory / "background.npy", self.bg)
        np.save(directory / "cnv_edges.npy", self.cnv_edges)
        config.write_json(directory / "kb_meta.json", self.meta)

    @classmethod
    def load(cls, directory: Path | None = None) -> KnowledgeBase:
        directory = directory or config.KB_DIR
        config.require_file(directory / "kb_meta.json", "build it with: python scripts/02_build_knowledge_base.py")
        return cls(
            hpo=HPO.from_json(directory / "hpo.json"),
            term_ids=pd.read_parquet(directory / "terms.parquet")["term_id"].tolist(),
            diseases=pd.read_parquet(directory / "diseases.parquet"),
            units=pd.read_parquet(directory / "units.parquet"),
            atoms=pd.read_parquet(directory / "atoms.parquet"),
            annotations=pd.read_parquet(directory / "annotations.parquet"),
            U=sp.load_npz(directory / "phenotype_matrix.npz").tocsc(),
            bg=np.load(directory / "background.npy"),
            cnv_edges=np.load(directory / "cnv_edges.npy"),
            meta=config.read_json(directory / "kb_meta.json"),
        )


# =========================================================================== helpers
class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _canonical_key(disease_id: str) -> tuple[int, int, str]:
    prefix, _, local = disease_id.partition(":")
    return (_NAMESPACE_RANK.get(prefix, 9), int(local) if local.isdigit() else 0, disease_id)


def _norm_class_label(label: str) -> str:
    return re.sub(r"\s+", "", label)


def name_bands(texts: list[str]) -> list[str]:
    """Cytoband keys mentioned in disorder names: '22q11.2 deletion' -> ['22q11'], 'Trisomy 10p' -> ['10p']."""
    found: list[str] = []
    for text in texts:
        for chrom, arm, band in _NAME_BAND.findall(text):
            found.append(chrom + arm + band if band else chrom + arm)
    if not found:
        for text in texts:
            for which, chrom in _ARM_PHRASE.findall(text):
                found.append(chrom + ("p" if which.lower() == "short" else "q"))
    return list(dict.fromkeys(found))


def type_lesion(names: list[str], path: str, decipher: bool) -> tuple[str, str]:
    """Classify a chromosomal disorder as (variant class, direction) from its names and Orphanet groups."""
    own = " | ".join(names).lower()
    groups = path.lower()
    if re.search(r"microdeletion", own):
        return "cnv", "loss"
    if re.search(r"microduplication|microtriplication", own):
        return "cnv", "gain"
    if "uniparental disomy" in own or "uniparental disomy" in groups:
        return "upd_imprinting", ""
    if re.search(
        r"polyploidy|total autosomal trisomy|total autosomal monosomy|number anomaly|ring chromosome|"
        r"complex chromosomal rearrangement",
        groups,
    ):
        return "aneuploidy", ""
    if re.search(r"duplication|triplication", groups):
        return "cnv", "gain"
    if re.search(r"deletion", groups):
        return "cnv", "loss"
    if re.search(r"deletion|monosomy|del\(", own):
        return "cnv", "loss"
    if re.search(r"duplication|triplication|trisomy|tetrasomy|dup\(", own):
        return "cnv", "gain"
    return ("cnv", "") if decipher else ("aneuploidy", "")


def _best_class(classes: list[str]) -> str | None:
    known = [c for c in classes if c in VALIDITY_RANK]
    return max(known, key=lambda c: VALIDITY_RANK[c]) if known else None


# =========================================================================== build
def build(raw_dir: Path | None = None, model_cfg: dict[str, Any] | None = None) -> KnowledgeBase:  # noqa: C901
    raw = raw_dir or config.RAW_DIR
    cfg = model_cfg or config.load_model_config()
    hint = "run: python scripts/01_download_data.py"
    p = {
        "obo": config.require_file(raw / "hpo" / "hp.obo", hint),
        "hpoa": config.require_file(raw / "hpo" / "phenotype.hpoa", hint),
        "g2d": config.require_file(raw / "hpo" / "genes_to_disease.txt", hint),
        "validity": config.require_file(raw / "clingen" / "gene_validity.csv", hint),
        "dosage": config.require_file(raw / "clingen" / "ClinGen_gene_curation_list_GRCh38.tsv", hint),
        "clinvar": config.require_file(raw / "clinvar" / "variant_summary.txt.gz", hint),
        "orpha1": config.require_file(raw / "orphanet" / "en_product1.xml", hint),
        "orpha6": config.require_file(raw / "orphanet" / "en_product6.xml", hint),
        "orpha9": config.require_file(raw / "orphanet" / "en_product9_prev.xml", hint),
        "orpha3": config.require_file(raw / "orphanet" / "en_product3_156.xml", hint),
        "ot": config.require_file(raw / "opentargets" / "disease", hint),
    }
    g2p_path = sources.find_g2p_file(raw / "g2p")

    # ---------------------------------------------------------------- ontology and annotations
    hpo = HPO.from_obo(p["obo"])
    root = cfg["phenotype"]["root_term"]
    term_ids = sorted(hpo.descendants(root))
    term_index = {t: i for i, t in enumerate(term_ids)}
    log.info("HPO %s: %d phenotype terms", hpo.version, len(term_ids))

    hpoa, hpoa_version = sources.read_hpoa(p["hpoa"])
    resolve = {t: hpo.resolve(t) for t in hpoa["hpo_id"].unique()}
    hpoa["term"] = hpoa["hpo_id"].map(resolve)
    n_unresolved = int(hpoa["term"].isna().sum())
    if n_unresolved:
        log.warning("phenotype.hpoa: %d annotations use terms absent from hp.obo and are ignored", n_unresolved)
    hpoa = hpoa[hpoa["term"].notna()].copy()

    pheno = hpoa[(hpoa["aspect"] == "P") & (hpoa["qualifier"].str.upper() != "NOT")].copy()
    pheno = pheno[pheno["term"].isin(set(term_index))]
    names = hpoa.drop_duplicates("database_id").set_index("database_id")["disease_name"].to_dict()
    universe = sorted(pheno["database_id"].unique(), key=_canonical_key)
    log.info("phenotype.hpoa %s: %d disorders with phenotype annotations", hpoa_version, len(universe))

    # inheritance and onset per source identifier
    modes: dict[str, set[str]] = defaultdict(set)
    for db_id, term in hpoa.loc[hpoa["aspect"] == "I", ["database_id", "term"]].itertuples(index=False):
        anc = hpo.ancestors(term)
        for root_term, mode in INHERITANCE_ROOTS.items():
            if root_term in anc:
                modes[db_id].add(mode)
    adult_terms = hpo.descendants(ADULT_ONSET)
    onset_terms = hpo.descendants(ONSET_ROOT)
    onsets: dict[str, set[str]] = defaultdict(set)
    for db_id, term in hpoa.loc[hpoa["aspect"] == "C", ["database_id", "term"]].itertuples(index=False):
        if term in onset_terms:
            onsets[db_id].add(term)
    for db_id, onset in hpoa.loc[hpoa["onset"] != "", ["database_id", "onset"]].itertuples(index=False):
        resolved = hpo.resolve(onset)
        if resolved in onset_terms:
            onsets[db_id].add(resolved)

    # ---------------------------------------------------------------- Orphanet
    orpha_dis, orpha_xref = sources.read_orphanet_nomenclature(p["orpha1"])
    orpha_names = orpha_dis.set_index("orpha")["name"].to_dict()
    orpha_syn = orpha_dis.set_index("orpha")["synonyms"].to_dict()
    omim_x = orpha_xref[orpha_xref["source"].str.upper() == "OMIM"]
    # columns of orpha_xref: orpha, source, reference, relation
    exact_pairs = [(o, f"OMIM:{r}") for o, _, r, rel in omim_x.itertuples(index=False, name=None) if rel == "E"]
    narrower: dict[str, set[str]] = defaultdict(set)
    for o, _, r, rel in omim_x.itertuples(index=False, name=None):
        if rel == "BTNT":
            narrower[o].add(f"OMIM:{r}")

    orpha_genes = sources.read_orphanet_genes(p["orpha6"])
    gcfg = cfg["gene_disease"]
    causal_orpha: dict[str, set[str]] = defaultdict(set)
    marker_orpha: dict[str, set[str]] = defaultdict(set)
    for o, gene, assoc, _status in orpha_genes.itertuples(index=False, name=None):
        if assoc.startswith(gcfg["orphanet_causal_prefix"]):
            causal_orpha[o].add(gene)
        elif assoc in gcfg["orphanet_marker_types"]:
            marker_orpha[o].add(gene)

    chrom_tree = sources.read_orphanet_classification_subtree(p["orpha3"], gcfg["orphanet_chromosomal_root"])
    chrom_tree = chrom_tree[~chrom_tree["disorder_type"].isin(["Category", "Clinical group"])]
    chrom_path = chrom_tree.set_index("orpha")["path"].to_dict()
    log.info("Orphanet: %d disorders, %d under 'rare chromosomal anomaly'", len(orpha_dis), len(chrom_path))

    prevalence, regional_only = _orphanet_prevalence(sources.read_orphanet_prevalence(p["orpha9"]), cfg["prior"])
    log.info(
        "Orphanet prevalence: %d disorders with a usable record (%s first); %d with founder-population records only",
        len(prevalence), ", ".join(cfg["prior"]["geography_preference"]), len(regional_only),
    )  # fmt: skip

    # ---------------------------------------------------------------- canonical disorders
    in_universe = set(universe)
    uf = _UnionFind(universe)
    for o, omim in exact_pairs:
        if o in in_universe and omim in in_universe:
            uf.union(o, omim)
    members: dict[str, list[str]] = defaultdict(list)
    for d in universe:
        members[uf.find(d)].append(d)
    groups = [sorted(m, key=_canonical_key) for m in members.values()]
    groups.sort(key=lambda m: _canonical_key(m[0]))
    group_of = {d: gi for gi, m in enumerate(groups) for d in m}

    g2d = sources.read_genes_to_disease(p["g2d"])
    g2d = g2d[g2d["association_type"].isin(gcfg["hpo_association_types"]) & g2d["disease_id"].str.startswith("OMIM:")]
    causal_omim: dict[str, set[str]] = defaultdict(set)
    for gene, dis in g2d[["gene_symbol", "disease_id"]].itertuples(index=False, name=None):
        causal_omim[dis].add(gene)

    n_groups = len(groups)
    causal = [set().union(*(causal_omim.get(d, set()) | causal_orpha.get(d, set()) for d in m)) for m in groups]
    markers = [set().union(*(marker_orpha.get(d, set()) for d in m)) for m in groups]
    chromosomal = [any(d in chrom_path or d.startswith("DECIPHER:") for d in m) for m in groups]
    own_prev: list[float | None] = []
    prev_note: list[str] = []
    for m in groups:
        vals = [prevalence[d] for d in m if d in prevalence]
        if vals:
            best = max(vals, key=lambda v: v[0])
            own_prev.append(best[0])
            prev_note.append(f"orphanet:{best[1]}:{best[2]}")
        else:
            own_prev.append(None)
            prev_note.append("default:regional_records_only" if any(d in regional_only for d in m) else "default")

    # ORPHA-only disorders that are umbrella terms for OMIM subtypes already in the universe
    inherited: dict[int, float] = {}
    dropped: set[int] = set()
    for gi, m in enumerate(groups):
        if chromosomal[gi] or any(d.startswith("OMIM:") for d in m):
            continue
        targets = {group_of[o] for d in m for o in narrower.get(d, ()) if o in group_of} - {gi}
        if not targets:
            continue
        covered = set().union(*(causal[t] for t in targets))
        remaining = causal[gi] - covered
        n_share = len(targets) + (1 if remaining else 0)
        if own_prev[gi] is not None:
            share = own_prev[gi] / n_share  # type: ignore[operator]
            for t in targets:
                inherited[t] = max(inherited.get(t, 0.0), share)
            own_prev[gi] = share
        if remaining:
            causal[gi] = remaining
        else:
            dropped.add(gi)
    log.info("canonical disorders: %d (%d umbrella entries absorbed into OMIM subtypes)", n_groups - len(dropped), len(dropped))

    keep = [gi for gi in range(n_groups) if gi not in dropped]
    new_index = {gi: i for i, gi in enumerate(keep)}
    pcfg = cfg["prior"]
    disease_rows = []
    for gi in keep:
        m = groups[gi]
        prev = own_prev[gi]
        note = prev_note[gi]
        if gi in inherited and (prev is None or inherited[gi] > prev):
            prev, note = inherited[gi], "orphanet:share_of_umbrella_disorder"
        if prev is None:
            prev = float(pcfg["default_prevalence_per_100k"])
        mode_set = set().union(*(modes.get(d, set()) for d in m))
        onset_set = set().union(*(onsets.get(d, set()) for d in m))
        orpha_members = [d for d in m if d.startswith("ORPHA:")]
        all_names = [names.get(m[0], m[0])] + [orpha_names.get(d, "") for d in orpha_members]
        all_names += [s for d in orpha_members for s in orpha_syn.get(d, "").split("|") if s]
        disease_rows.append(
            {
                "disease_id": m[0],
                "name": names.get(m[0], m[0]),
                "members": ";".join(m),
                "prevalence_per_100k": float(prev),
                "prevalence_source": note,
                "inheritance": "|".join(sorted(mode_set)),
                "adult_onset_only": bool(onset_set) and onset_set <= adult_terms,
                "chromosomal": chromosomal[gi],
                "chromosomal_path": " > ".join(sorted({chrom_path[d] for d in m if d in chrom_path})),
                "alt_names": "|".join(dict.fromkeys(n for n in all_names if n)),
                "causal_genes": ";".join(sorted(causal[gi])),
                "marker_genes": ";".join(sorted(markers[gi] | (causal[gi] if chromosomal[gi] else set()))),
            }
        )
    diseases = pd.DataFrame(disease_rows)
    diseases.index.name = "disease_idx"
    member_to_disease = {d: new_index[gi] for gi in keep for d in groups[gi]}

    # ---------------------------------------------------------------- phenotype matrix
    pheno["disease_idx"] = pheno["database_id"].map(member_to_disease)
    pheno = pheno[pheno["disease_idx"].notna()].copy()
    pheno["disease_idx"] = pheno["disease_idx"].astype(int)
    midpoints = {k: float(v) for k, v in cfg["phenotype"]["frequency_term_midpoints"].items()}
    parsed = {s: sources.parse_frequency(s, midpoints) for s in pheno["frequency"].unique()}
    pheno["f_n"] = pheno["frequency"].map(lambda s: parsed[s][0])
    pheno["f_m"] = pheno["frequency"].map(lambda s: parsed[s][1])
    pheno["f_p"] = pheno["frequency"].map(lambda s: parsed[s][2])
    pooled = pheno.groupby(["disease_idx", "term"], sort=True).agg(n=("f_n", "sum"), m=("f_m", "sum"), p=("f_p", "mean"))
    freq = np.where(
        pooled["m"] > 0,
        pooled["n"] / pooled["m"].where(pooled["m"] > 0, 1.0),
        np.where(pooled["p"].notna(), pooled["p"], float(cfg["phenotype"]["default_annotation_frequency"])),
    )
    pooled["freq"] = freq
    pooled = pooled[pooled["freq"] > 0].reset_index()
    pooled["freq"] = pooled["freq"].clip(lower=float(cfg["phenotype"]["min_frequency"]), upper=1.0)

    rows: list[int] = []
    cols: list[int] = []
    freqs: list[float] = []
    n_annot = np.zeros(len(diseases), dtype=int)
    for group_key, sub in pooled.groupby("disease_idx", sort=True):
        row_idx = int(cast(int, group_key))
        top_freq: dict[int, float] = {}
        n_annot[row_idx] = len(sub)
        for term, f in zip(sub["term"], sub["freq"]):
            for ancestor in hpo.ancestors(term):
                j = term_index.get(ancestor)
                if j is not None and top_freq.get(j, 0.0) < f:
                    top_freq[j] = float(f)
        rows.extend([row_idx] * len(top_freq))
        cols.extend(top_freq.keys())
        freqs.extend(top_freq.values())
    U = sp.csc_matrix((np.asarray(freqs, dtype=np.float32), (rows, cols)), shape=(len(diseases), len(term_ids)))
    bg = np.asarray(U.mean(axis=0)).ravel().astype(float)
    diseases["n_annotations"] = n_annot

    # ---------------------------------------------------------------- curated validity
    mondo_map: dict[str, set[int]] = defaultdict(set)
    ot_x = sources.read_opentargets_disease_xrefs(p["ot"])
    for mondo, target in ot_x.itertuples(index=False, name=None):
        if target in member_to_disease:
            mondo_map[mondo].add(member_to_disease[target])
    mondo_x = orpha_xref[(orpha_xref["source"].str.upper() == "MONDO") & (orpha_xref["relation"] == "E")]
    for o, _, ref, _rel in mondo_x.itertuples(index=False, name=None):
        if o in member_to_disease:
            mondo_map[f"MONDO:{ref.replace('MONDO:', '')}"].add(member_to_disease[o])

    g2p = sources.read_g2p(g2p_path)
    for mim, mondo in g2p[["disease_mim", "disease_mondo"]].itertuples(index=False, name=None):
        if mim.strip().isdigit() and mondo.strip() and f"OMIM:{mim.strip()}" in member_to_disease:
            mondo_map[mondo.strip()].add(member_to_disease[f"OMIM:{mim.strip()}"])

    # gene -> [(set of disorder indices the curation refers to, class)]
    curations: dict[str, list[tuple[set[int], str, str]]] = defaultdict(list)
    clingen = sources.read_clingen_validity(p["validity"])
    for gene, mondo, cls in clingen[["gene_symbol", "disease_id_mondo", "classification"]].itertuples(index=False, name=None):
        label = _CLINGEN_CLASS.get(cls.strip().lower())
        if label:
            curations[gene.strip()].append((mondo_map.get(mondo.strip(), set()), label, "clingen"))
    g2p_modes: dict[str, set[str]] = defaultdict(set)
    for gene, mim, mondo, conf, allelic in g2p[
        ["gene_symbol", "disease_mim", "disease_mondo", "confidence", "allelic_requirement"]
    ].itertuples(index=False, name=None):
        gene = gene.strip()
        label = _G2P_CLASS.get(conf)
        targets = set(mondo_map.get(mondo.strip(), set()))
        if mim.strip().isdigit() and f"OMIM:{mim.strip()}" in member_to_disease:
            targets.add(member_to_disease[f"OMIM:{mim.strip()}"])
        if label:
            curations[gene].append((targets, label, "g2p"))
        low = allelic.lower()
        if "biallelic" in low:
            g2p_modes[gene].add("AR")
        elif "monoallelic_autosomal" in low:
            g2p_modes[gene].add("AD")
        elif "_x_" in low or low.endswith("_x"):
            g2p_modes[gene].add("XL")
        elif "mitochondrial" in low:
            g2p_modes[gene].add("MT")
    ddg2p_genes = set(g2p["gene_symbol"].str.strip())
    log.info("validity: %d ClinGen curations, %d Gene2Phenotype records", len(clingen), len(g2p))

    def validity_for(d_idx: int, gene: str) -> tuple[str, str]:
        records = curations.get(gene, [])
        specific = [(c, s) for targets, c, s in records if d_idx in targets]
        lumped = [(c, s) for targets, c, s in records if not targets]
        for pool, tag in ((specific, "disease-specific"), (lumped, "gene-level")):
            best = _best_class([c for c, _ in pool])
            if best:
                srcs = "+".join(sorted({s for c, s in pool if c == best}))
                return best, f"{srcs}:{tag}"
        return "uncurated", "none"

    # ---------------------------------------------------------------- ClinVar spectra
    ccfg = cfg["clinvar"]
    edges = np.asarray(ccfg["cnv_size_bin_edges_bp"], dtype=float)
    n_bins = len(edges)
    records = sources.read_clinvar_plp(p["clinvar"], ccfg)
    dosage = sources.read_clingen_dosage_genes(p["dosage"])
    accepted = set(ccfg["dosage_scores_accepted"])
    hi_genes = set(dosage.loc[dosage["hi_score"].isin(accepted), "gene_symbol"])
    ts_genes = set(dosage.loc[dosage["ts_score"].isin(accepted), "gene_symbol"])
    spectra = _ClinVarSpectra(records, member_to_disease, hi_genes, ts_genes, n_bins, ccfg)

    # ---------------------------------------------------------------- units and atoms
    overrides = _load_overrides(edges)
    wcfg = cfg["validity"]["weights"]
    unit_rows: list[dict[str, Any]] = []
    atom_rows: list[tuple[int, str, int, float, str]] = []
    for index_label, row in diseases.iterrows():
        d_idx = int(cast(int, index_label))
        genes = [g for g in row["causal_genes"].split(";") if g]
        member_ids = row["members"].split(";")
        override = next((o for o in overrides if o["disease_ids"] & set(member_ids)), None)
        texts = row["alt_names"].split("|")
        bands = name_bands(texts) or (name_bands([row["chromosomal_path"]]) if row["chromosomal"] else [])
        base = {
            "disease_idx": d_idx,
            "disease_id": row["disease_id"],
            "disease_name": row["name"],
            "bands": ";".join(bands) if row["chromosomal"] else "",
        }
        if row["chromosomal"]:
            lesion, direction = type_lesion(texts, row["chromosomal_path"], any(m.startswith("DECIPHER:") for m in member_ids))
            if override:
                atoms, source = override["atoms"], f"override:{override['name']}"
            elif lesion == "cnv":
                shares, source = spectra.band_sizes(bands, direction)
                atoms = [("cnv", b, float(s), "") for b, s in enumerate(shares) if s > 0]
                source = f"orphanet_class:cnv_{direction or 'any'}+{source}"
            else:
                atoms, source = [(lesion, -1, 1.0, "")], f"orphanet_class:{lesion}"
            unit_specs = [("", "chromosomal", atoms, source, "CHR", "not_applicable", "none", 1.0)]
        elif genes:
            unit_specs = []
            for gene in genes:
                if override:
                    atoms, source = override["atoms"], f"override:{override['name']}"
                else:
                    atoms, source = spectra.unit_atoms(d_idx, gene)
                vclass, vsource = validity_for(d_idx, gene)
                mode = "|".join(sorted(set(row["inheritance"].split("|")) - {""})) or "|".join(sorted(g2p_modes.get(gene, set())))
                unit_specs.append((gene, "monogenic", atoms, source, mode or "UNKNOWN", vclass, vsource, float(wcfg[vclass])))
        else:
            unit_specs = [("", "no_test_target", [], "none", row["inheritance"] or "UNKNOWN", "not_applicable", "none", 0.0)]
        for gene, kind, atoms, source, mode, vclass, vsource, weight in unit_specs:
            unit_idx = len(unit_rows)
            unit_rows.append(
                {
                    **base,
                    "gene": gene,
                    "marker_genes": row["marker_genes"] if kind == "chromosomal" else gene,
                    "kind": kind,
                    "prior_per_100k": row["prevalence_per_100k"] / len(unit_specs),
                    "inheritance": mode,
                    "validity_class": vclass,
                    "validity_source": vsource,
                    "validity_weight": weight,
                    "spectrum_source": source,
                    "in_ddg2p": bool(gene) and gene in ddg2p_genes,
                    "adult_onset_only": bool(row["adult_onset_only"]),
                }
            )
            atom_rows.extend((unit_idx, c, b, s, t) for c, b, s, t in atoms)
    units = pd.DataFrame(unit_rows)
    units.index.name = "unit_idx"
    atoms_df = pd.DataFrame(atom_rows, columns=["unit_idx", "vclass", "size_bin", "share", "tags"])
    atoms_df["size_bin"] = atoms_df["size_bin"].astype(int)

    for o in overrides:  # an override that reaches no unit is silently useless - say so
        n_hit = int(units["spectrum_source"].eq(f"override:{o['name']}").sum())
        (log.info if n_hit else log.warning)("mechanism override '%s' applied to %d unit(s)", o["name"], n_hit)
    unverified = [o["name"] for o in overrides if not o["verified"]]
    if unverified:
        log.warning(
            "config/mechanism_overrides.yaml: %d entr%s not yet verified against the primary source: %s",
            len(unverified), "y is" if len(unverified) == 1 else "ies are", "; ".join(unverified),
        )  # fmt: skip
    kinds = units["kind"].value_counts().to_dict()
    log.info("units: %s; atoms: %d", kinds, len(atoms_df))

    manifest = config.read_json(config.MANIFEST_PATH) if config.MANIFEST_PATH.exists() else {}
    meta = {
        "built_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "versions": {
            "hpo": hpo.version,
            "hpoa": hpoa_version,
            "orphanet": sources.orphanet_release(p["orpha1"]),
            "gene2phenotype": g2p_path.name,
        },
        "counts": {
            "phenotype_terms": len(term_ids),
            "disorders": len(diseases),
            "umbrella_disorders_absorbed": len(dropped),
            "units": {k: int(v) for k, v in kinds.items()},
            "atoms": len(atoms_df),
            "clinvar_plp_records": len(records),
            "units_with_disease_specific_spectrum": int(units["spectrum_source"].eq("clinvar:gene_in_disease").sum()),
            "validity_classes": {k: int(v) for k, v in units["validity_class"].value_counts().items()},
        },
        "unverified_mechanism_overrides": unverified,
        "model_config": cfg,
        "source_files": manifest.get("files", []),
    }
    annotations = pooled[["disease_idx", "term", "freq"]].reset_index(drop=True)
    return KnowledgeBase(hpo, term_ids, diseases, units, atoms_df, annotations, U, bg, edges, meta)


# =========================================================================== build parts
def _orphanet_prevalence(
    prev: pd.DataFrame, pcfg: dict[str, Any]
) -> tuple[dict[str, tuple[float, str, str]], set[str]]:
    """Usable prevalence per ORPHA code -> (cases per 100 000, 'type class' label, geography).

    Geography comes first. Tier 1: the configured geographies, in order of preference. Tier 2 (only
    for disorders with nothing in tier 1, if enabled): national records from any country, the median
    across countries. Records for an excluded geography ("Specific population": founder groups) are
    never used. Within a tier the preferred record type wins and several such records are combined by
    their median. Also returns the ORPHA codes whose only numeric records were unusable; they fall
    back to the default prior and are labelled as such.
    """
    class_value = {_norm_class_label(k): float(v) for k, v in pcfg["prevalence_class_per_100k"].items()}
    type_rank = {t: i for i, t in enumerate(pcfg["prevalence_type_preference"])}
    geo_rank = {g: i for i, g in enumerate(pcfg["geography_preference"])}
    prev = prev.copy()
    labels = prev["prevalence_class"].map(_norm_class_label)
    prev["value"] = labels.map(class_value)
    unknown = {c for c in labels.unique() if c not in class_value and c.lower() not in {"", "unknown", "notyetdocumented"}}
    if unknown:
        log.warning("Orphanet prevalence classes without a configured value (ignored): %s", sorted(unknown))
    numeric = prev[prev["value"].notna() & prev["prevalence_type"].isin(list(type_rank))].copy()
    numeric["type_rank"] = numeric["prevalence_type"].map(type_rank)
    usable = numeric[numeric["geographic"].isin(list(geo_rank))].copy()
    usable["geo_rank"] = usable["geographic"].map(geo_rank)
    usable = usable.sort_values(["orpha", "geo_rank", "type_rank"])
    first = usable.drop_duplicates("orpha")[["orpha", "geo_rank", "type_rank"]]
    top = usable.merge(first, on=["orpha", "geo_rank", "type_rank"])
    out: dict[str, tuple[float, str, str]] = {}
    for orpha, group in top.groupby("orpha", sort=False):
        classes = "/".join(sorted(set(group["prevalence_class"])))
        label = f"{group['prevalence_type'].iat[0]} {classes}"
        out[str(orpha)] = (float(group["value"].median()), label, str(group["geographic"].iat[0]))

    if pcfg.get("other_geographies", "median") == "median":
        barred = set(pcfg.get("excluded_geographies", ["Specific population"])) | set(geo_rank)
        national = numeric[~numeric["orpha"].isin(list(out)) & ~numeric["geographic"].isin(list(barred))]
        for orpha, group in national.groupby("orpha", sort=False):
            group = group[group["type_rank"] == group["type_rank"].min()]
            per_country = group.groupby("geographic")["value"].median()
            classes = "/".join(sorted(set(group["prevalence_class"])))
            label = f"{group['prevalence_type'].iat[0]} {classes}"
            where = f"single country ({per_country.index[0]})" if len(per_country) == 1 else f"several countries ({len(per_country)})"
            out[str(orpha)] = (float(per_country.median()), label, where)
    return out, set(numeric["orpha"]) - set(out)


class _ClinVarSpectra:
    """Variant-class spectra from pathogenic ClinVar records.

    Spectrum vectors have 3 + n_bins components: snv_indel, mtdna, sv_other, then one per CNV size bin.
    """

    HEAD = ("snv_indel", "mtdna", "sv_other")

    def __init__(
        self,
        records: pd.DataFrame,
        member_to_disease: dict[str, int],
        hi_genes: set[str],
        ts_genes: set[str],
        n_bins: int,
        ccfg: dict[str, Any],
    ) -> None:
        self.n_bins = n_bins
        self.pseudo = float(ccfg["shrinkage_pseudocount"])
        self.min_specific = float(ccfg["min_records_disease_specific"])
        self.min_share = float(ccfg["min_share"])
        head = {name: i for i, name in enumerate(self.HEAD)}
        rec = records.copy()
        rec["key"] = np.where(rec["vclass"] == "cnv", len(self.HEAD) + rec["size_bin"], rec["vclass"].map(head))
        rec["key"] = rec["key"].astype(int)
        rec["dis"] = [
            tuple({member_to_disease[i] for i in ids if i in member_to_disease})
            for ids in (o + r for o, r in zip(rec["omim"], rec["orpha"]))
        ]

        by_gene = rec[rec["genes"].map(len) > 0].explode("genes")
        is_multi_cnv = (by_gene["vclass"] == "cnv") & by_gene["multi_gene"]
        dosage_ok = ((by_gene["direction"] == "loss") & by_gene["genes"].isin(hi_genes)) | (
            (by_gene["direction"] == "gain") & by_gene["genes"].isin(ts_genes)
        )
        gene_level = by_gene[~is_multi_cnv | dosage_ok]
        self.gene = self._vectors(gene_level.groupby(["genes", "key"])["weight"].sum())
        total = np.sum(list(self.gene.values()), axis=0) if self.gene else np.zeros(len(self.HEAD) + n_bins)
        if total.sum() <= 0:
            raise sources.SourceFormatError("ClinVar: no gene-level pathogenic records - cannot build spectra")
        self.global_spec = total / total.sum()

        by_pair = by_gene[by_gene["dis"].map(len) > 0].explode("dis")
        pair_counts = by_pair.groupby(["dis", "genes", "key"])["weight"].sum()
        self.pair: dict[tuple[int, str], np.ndarray] = {}
        for index_key, w in pair_counts.items():
            dis, gene, key = cast(tuple[Any, Any, Any], index_key)
            vec = self.pair.setdefault((int(dis), str(gene)), np.zeros(len(self.HEAD) + n_bins))
            vec[int(key)] += float(w)

        # A named deletion/duplication syndrome is a multi-gene event. Intragenic deletions of single genes
        # that happen to lie in the same band belong to monogenic units and must not dilute its size profile.
        cnv = rec[(rec["vclass"] == "cnv") & rec["direction"].isin(["loss", "gain"]) & rec["multi_gene"]]
        self.band = self._histograms(cnv[cnv["band"] != ""].groupby(["band", "direction", "size_bin"])["weight"].sum())
        self.arm = self._histograms(cnv[cnv["arm"] != ""].groupby(["arm", "direction", "size_bin"])["weight"].sum())
        self.direction_hist = {
            d: np.bincount(g["size_bin"].to_numpy(dtype=int), weights=g["weight"].to_numpy(), minlength=n_bins)
            for d, g in cnv.groupby("direction")
        }

    def _vectors(self, counts: pd.Series) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for index_key, w in counts.items():
            gene, key = cast(tuple[Any, Any], index_key)
            vec = out.setdefault(str(gene), np.zeros(len(self.HEAD) + self.n_bins))
            vec[int(key)] += float(w)
        return out

    def _histograms(self, counts: pd.Series) -> dict[tuple[str, str], np.ndarray]:
        out: dict[tuple[str, str], np.ndarray] = {}
        for index_key, w in counts.items():
            locus, direction, b = cast(tuple[Any, Any, Any], index_key)
            vec = out.setdefault((str(locus), str(direction)), np.zeros(self.n_bins))
            vec[int(b)] += float(w)
        return out

    def _shrink(self, counts: np.ndarray | None, parent: np.ndarray) -> np.ndarray:
        if counts is None:
            return parent
        return (counts + self.pseudo * parent) / (counts.sum() + self.pseudo)

    def unit_atoms(self, disease_idx: int, gene: str) -> tuple[list[tuple[str, int, float, str]], str]:
        gene_counts = self.gene.get(gene)
        spec = self._shrink(gene_counts, self.global_spec)
        source = "clinvar:gene" if gene_counts is not None else "clinvar:all_genes"
        pair = self.pair.get((disease_idx, gene))
        if pair is not None and pair.sum() >= self.min_specific:
            spec, source = self._shrink(pair, spec), "clinvar:gene_in_disease"
        spec = np.where(spec >= self.min_share, spec, 0.0)
        spec = spec / spec.sum()
        atoms: list[tuple[str, int, float, str]] = []
        for i, share in enumerate(spec):
            if share <= 0:
                continue
            if i < len(self.HEAD):
                atoms.append((self.HEAD[i], -1, float(share), ""))
            else:
                atoms.append(("cnv", i - len(self.HEAD), float(share), ""))
        return atoms, source

    def band_sizes(self, bands: list[str], direction: str) -> tuple[np.ndarray, str]:
        """Size distribution of pathogenic CNVs at a locus (band, then chromosome arm, then genome-wide)."""
        directions = [direction] if direction in ("loss", "gain") else ["loss", "gain"]
        for table, label in ((self.band, "band"), (self.arm, "arm")):
            for locus in bands:
                key = locus if label == "band" else re.sub(r"\d+$", "", locus) if re.search(r"[pq]\d+$", locus) else locus
                hist = sum((table.get((key, d), np.zeros(self.n_bins)) for d in directions), np.zeros(self.n_bins))
                if hist.sum() >= self.min_specific:
                    return hist / hist.sum(), f"clinvar_{label}:{key}"
        hist = sum((self.direction_hist.get(d, np.zeros(self.n_bins)) for d in directions), np.zeros(self.n_bins))
        if hist.sum() <= 0:
            raise sources.SourceFormatError("ClinVar: no pathogenic copy-number records - cannot size CNV disorders")
        return hist / hist.sum(), "clinvar_cnv:genome_wide"


def _load_overrides(edges: np.ndarray) -> list[dict[str, Any]]:
    path = config.CONFIG_DIR / "mechanism_overrides.yaml"
    if not path.exists():
        return []
    out = []
    for entry in config.load_yaml(path).get("overrides", []) or []:
        atoms = []
        total = sum(float(a["share"]) for a in entry["atoms"])
        if total <= 0:
            raise ValueError(f"{path.name}: '{entry.get('name')}' has no positive shares")
        for a in entry["atoms"]:
            vclass = a["class"]
            if vclass not in VCLASS_CODE:
                raise ValueError(f"{path.name}: unknown class '{vclass}' in '{entry.get('name')}'")
            if vclass == "cnv":
                if "size_bp" not in a:
                    raise ValueError(f"{path.name}: cnv atom in '{entry.get('name')}' needs size_bp")
                b = int(sources.size_bin(np.asarray([float(a["size_bp"])]), edges)[0])
            else:
                b = -1
            tags = "methyl" if a.get("methylation_visible") else ""
            atoms.append((vclass, b, float(a["share"]) / total, tags))
        out.append(
            {
                "name": entry.get("name", "unnamed"),
                "disease_ids": set(entry["disease_ids"]),
                "atoms": atoms,
                "verified": bool(entry.get("verified", False)),
            }
        )
    return out
