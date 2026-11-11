"""Parsers for the raw source files. Each returns a tidy DataFrame and fails loudly on format drift."""

from __future__ import annotations

import csv
import json
import logging
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

log = logging.getLogger(__name__)


class SourceFormatError(RuntimeError):
    pass


def _require_columns(df: pd.DataFrame, required: set[str], what: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise SourceFormatError(f"{what}: missing column(s) {sorted(missing)}; found {list(df.columns)}")


def _leading_comment_lines(path: Path, prefix: str = "#") -> int:
    n = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith(prefix):
                break
            n += 1
    return n


# --------------------------------------------------------------------------- HPO annotations
def read_hpoa(path: Path) -> tuple[pd.DataFrame, str]:
    """phenotype.hpoa -> one row per annotation, plus the release version string."""
    skip = _leading_comment_lines(path)
    version = ""
    with open(path, encoding="utf-8") as fh:
        for _ in range(skip):
            line = fh.readline()
            if line.startswith("#version:"):
                version = line.split(":", 1)[1].strip()
    df = pd.read_csv(path, sep="\t", skiprows=skip, dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    _require_columns(
        df, {"database_id", "disease_name", "qualifier", "hpo_id", "onset", "frequency", "aspect"}, path.name
    )
    return df, version


_FRACTION = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
_PERCENT = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*%\s*$")


def parse_frequency(value: str, term_midpoints: dict[str, float]) -> tuple[float, float, float]:
    """HPOA frequency field -> (n, m, p). Fractions fill n/m, other encodings fill p, unknown is all-NaN."""
    nan = float("nan")
    value = (value or "").strip()
    if not value:
        return nan, nan, nan
    if value in term_midpoints:
        return nan, nan, float(term_midpoints[value])
    if m := _FRACTION.match(value):
        den = int(m.group(2))
        if den > 0:
            return float(min(int(m.group(1)), den)), float(den), nan
        return nan, nan, nan
    if m := _PERCENT.match(value):
        return nan, nan, min(float(m.group(1)) / 100.0, 1.0)
    return nan, nan, nan


def read_genes_to_disease(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    _require_columns(df, {"gene_symbol", "association_type", "disease_id"}, path.name)
    return df


# --------------------------------------------------------------------------- Gene2Phenotype
def find_g2p_file(g2p_dir: Path, panel: str = "DDG2P") -> Path:
    files = sorted(g2p_dir.glob(f"{panel}_*.csv*"))
    if not files:
        raise FileNotFoundError(f"No {panel}_*.csv.gz in {g2p_dir}; run scripts/01_download_data.py")
    return files[-1]


def read_g2p(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, compression="infer")
    df.columns = [re.sub(r"\s+", "_", c.strip().lower()) for c in df.columns]
    _require_columns(df, {"gene_symbol", "confidence", "allelic_requirement"}, path.name)
    for col in ("disease_mim", "disease_mondo", "disease_name", "panel", "variant_types"):
        if col not in df.columns:
            df[col] = ""
    df["confidence"] = df["confidence"].str.strip().str.lower()
    return df


# --------------------------------------------------------------------------- ClinGen
def read_clingen_validity(path: Path) -> pd.DataFrame:
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    header_idx = next((i for i, r in enumerate(rows) if r and r[0].strip().upper() == "GENE SYMBOL"), None)
    if header_idx is None:
        raise SourceFormatError(f"{path.name}: header row starting with 'GENE SYMBOL' not found")
    header = [re.sub(r"[^a-z0-9]+", "_", c.strip().lower()).strip("_") for c in rows[header_idx]]
    data = [r for r in rows[header_idx + 1 :] if r and not r[0].startswith("+") and len(r) == len(header)]
    df = pd.DataFrame(data, columns=header)
    _require_columns(df, {"gene_symbol", "disease_id_mondo", "classification"}, path.name)
    return df


def read_clingen_dosage_genes(path: Path) -> pd.DataFrame:
    skip = _leading_comment_lines(path)
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()
    if skip == 0:
        raise SourceFormatError(f"{path.name}: expected '#'-prefixed header lines")
    header = lines[skip - 1].lstrip("#").rstrip("\n").split("\t")
    df = pd.read_csv(path, sep="\t", skiprows=skip, names=header, dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE)
    _require_columns(df, {"Gene Symbol", "Haploinsufficiency Score", "Triplosensitivity Score"}, path.name)
    out = pd.DataFrame(
        {
            "gene_symbol": df["Gene Symbol"].str.strip(),
            "hi_score": pd.to_numeric(df["Haploinsufficiency Score"], errors="coerce"),
            "ts_score": pd.to_numeric(df["Triplosensitivity Score"], errors="coerce"),
        }
    )
    return out


# --------------------------------------------------------------------------- ClinVar
_CLINVAR_COLUMNS = {
    "Type", "GeneSymbol", "ClinicalSignificance", "PhenotypeIDS", "Assembly", "Chromosome", "Start", "Stop",
    "Cytogenetic", "ReviewStatus", "NumberSubmitters", "VariationID", "ReferenceAlleleVCF", "AlternateAlleleVCF",
}  # fmt: skip
_SIZED_TYPES = {
    "deletion": "loss", "duplication": "gain", "tandem duplication": "gain",
    "indel": "", "insertion": "", "microsatellite": "", "variation": "",
}  # fmt: skip
_CNV_TYPES = {"copy number loss": "loss", "copy number gain": "gain"}
_SV_TYPES = {"inversion", "translocation", "complex", "fusion"}
_OMIM_RE = re.compile(r"OMIM:(\d+)")
_ORPHA_RE = re.compile(r"Orphanet:(?:ORPHA)?(\d+)")
_BAND_RE = re.compile(r"^(\d{1,2}|X|Y)([pq])(\d{2})?")


def parse_clinvar_genes(value: str) -> tuple[tuple[str, ...], bool]:
    """GeneSymbol field -> (symbols, spans_multiple_genes).

    ClinVar writes 'subset of 102 genes: PRRT2' or 'covers 17 genes, none of which ...' for large CNVs.
    """
    value = value.strip()
    if not value or value == "-":
        return (), False
    low = value.lower()
    if low.startswith("covers"):
        return (), True
    multi = False
    if low.startswith("subset of"):
        multi = True
        value = value.split(":", 1)[1] if ":" in value else ""
    genes = tuple(g for g in (x.strip() for x in re.split(r"[;,|]", value)) if g and g != "-")
    return genes, multi or len(genes) > 1


def cytoband_keys(value: str) -> tuple[str, str]:
    """'22q11.21' -> ('22q11', '22q'); unknown -> ('', '')."""
    m = _BAND_RE.match(value.strip())
    if not m:
        return "", ""
    arm = m.group(1) + m.group(2)
    return (arm + m.group(3) if m.group(3) else ""), arm


def size_bin(size: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Index of the CNV size bin [edges[i], edges[i+1]); the last bin is open-ended."""
    return np.clip(np.searchsorted(edges, size, side="right") - 1, 0, len(edges) - 1)


def read_clinvar_plp(path: Path, cfg: dict[str, Any], chunksize: int = 400_000) -> pd.DataFrame:
    """Pathogenic / likely pathogenic ClinVar records on one assembly, classified by variant class and size.

    Returned columns: variation_id, vclass (snv_indel|cnv|mtdna|sv_other), size_bp, size_bin (-1 unless cnv),
    direction (loss|gain|''), weight, genes (tuple), multi_gene, omim (tuple of 'OMIM:n'),
    orpha (tuple of 'ORPHA:n'), band, arm.
    """
    edges = np.asarray(cfg["cnv_size_bin_edges_bp"], dtype=float)
    small_max = float(cfg["small_variant_max_bp"])
    excluded_status = {s.lower() for s in cfg.get("exclude_review_status", [])}
    frames = []
    reader = pd.read_csv(
        path, sep="\t", usecols=lambda c: c in _CLINVAR_COLUMNS, dtype=str, keep_default_na=False,
        na_filter=False, chunksize=chunksize, quoting=csv.QUOTE_NONE, compression="infer",
        encoding="utf-8", on_bad_lines="skip",
    )  # fmt: skip
    gene_cache: dict[str, tuple[tuple[str, ...], bool]] = {}
    n_seen = 0
    with tqdm(desc="ClinVar rows", unit="row", unit_scale=True) as bar:
        for chunk in reader:
            if n_seen == 0:
                _require_columns(chunk, _CLINVAR_COLUMNS, path.name)
            n_seen += len(chunk)
            bar.update(len(chunk))
            sig = chunk["ClinicalSignificance"].str.lower()
            keep = (
                (chunk["Assembly"] == cfg["assembly"])
                & (sig.str.startswith("pathogenic") | sig.str.startswith("likely pathogenic"))
                & ~chunk["ReviewStatus"].str.lower().isin(excluded_status)
            )
            c = chunk.loc[keep].copy()
            if c.empty:
                continue
            vtype = c["Type"].str.lower()
            start = pd.to_numeric(c["Start"], errors="coerce")
            stop = pd.to_numeric(c["Stop"], errors="coerce")
            ref, alt = c["ReferenceAlleleVCF"], c["AlternateAlleleVCF"]
            has_vcf = ~ref.isin(["na", "-", ""]) & ~alt.isin(["na", "-", ""])
            size_vcf = (alt.str.len() - ref.str.len()).abs().clip(lower=1).astype(float)
            span = (stop - start + 1).where((start > 0) & (stop >= start))
            size = size_vcf.where(has_vcf, span)

            vclass = pd.Series("", index=c.index, dtype=object)
            direction = pd.Series("", index=c.index, dtype=object)
            is_snv = vtype == "single nucleotide variant"
            vclass[is_snv] = "snv_indel"
            sized = vtype.isin(list(_SIZED_TYPES)) & size.notna()
            vclass[sized & (size < small_max)] = "snv_indel"
            big = sized & (size >= small_max)
            vclass[big] = "cnv"
            direction[big] = vtype[big].map(_SIZED_TYPES)
            is_cn = vtype.isin(list(_CNV_TYPES)) & size.notna()
            vclass[is_cn] = "cnv"
            direction[is_cn] = vtype[is_cn].map(_CNV_TYPES)
            vclass[vtype.isin(list(_SV_TYPES))] = "sv_other"
            vclass[(c["Chromosome"] == "MT") & (vclass != "")] = "mtdna"

            c = c.loc[vclass != ""]
            if c.empty:
                continue
            vclass, direction, size = vclass[c.index], direction[c.index], size[c.index]
            is_cnv = (vclass == "cnv").to_numpy()
            bins = np.full(len(c), -1, dtype=np.int16)
            bins[is_cnv] = size_bin(size.to_numpy(dtype=float)[is_cnv], edges)

            for raw in c["GeneSymbol"].unique():
                if raw not in gene_cache:
                    gene_cache[raw] = parse_clinvar_genes(raw)
            parsed = c["GeneSymbol"].map(gene_cache)
            bands = c["Cytogenetic"].map(cytoband_keys)
            subs = pd.to_numeric(c["NumberSubmitters"], errors="coerce").fillna(1).clip(lower=1)
            frames.append(
                pd.DataFrame(
                    {
                        "variation_id": c["VariationID"].to_numpy(),
                        "vclass": vclass.to_numpy(),
                        "size_bp": size.to_numpy(dtype=float),
                        "size_bin": bins,
                        "direction": np.where(is_cnv, direction.to_numpy(), ""),
                        "weight": subs.to_numpy(dtype=float) if cfg.get("weight_by_submitters", True) else 1.0,
                        "genes": [p[0] for p in parsed],
                        "multi_gene": [p[1] for p in parsed],
                        "omim": [tuple(f"OMIM:{x}" for x in _OMIM_RE.findall(s)) for s in c["PhenotypeIDS"]],
                        "orpha": [tuple(f"ORPHA:{x}" for x in _ORPHA_RE.findall(s)) for s in c["PhenotypeIDS"]],
                        "band": [b[0] for b in bands],
                        "arm": [b[1] for b in bands],
                    }
                )
            )
    if not frames:
        raise SourceFormatError(f"{path.name}: no pathogenic records found on assembly {cfg['assembly']}")
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["variation_id", "vclass", "size_bin"]).reset_index(drop=True)
    log.info("ClinVar: %d rows read, %d P/LP records kept on %s", n_seen, len(out), cfg["assembly"])
    return out


# --------------------------------------------------------------------------- Orphanet (Orphadata XML)
def _text(el: ET.Element, path: str) -> str:
    return (el.findtext(path) or "").strip()


def _iter_disorders(path: Path) -> Iterator[ET.Element]:
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "Disorder":
            yield el
            el.clear()


def orphanet_release(path: Path) -> str:
    for _, el in ET.iterparse(path, events=("start",)):
        return el.attrib.get("date", "") if el.tag == "JDBOR" else ""
    return ""


def read_orphanet_nomenclature(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """en_product1.xml -> (disorders, external references)."""
    disorders, xrefs = [], []
    for el in _iter_disorders(path):
        code = _text(el, "OrphaCode")
        if not code:
            continue
        orpha = f"ORPHA:{code}"
        disorders.append(
            {
                "orpha": orpha,
                "name": _text(el, "Name"),
                "synonyms": "|".join((s.text or "").strip() for s in el.findall("SynonymList/Synonym")),
                "disorder_type": _text(el, "DisorderType/Name"),
                "disorder_group": _text(el, "DisorderGroup/Name"),
            }
        )
        for x in el.findall("ExternalReferenceList/ExternalReference"):
            relation = _text(x, "DisorderMappingRelation/Name")
            xrefs.append(
                {
                    "orpha": orpha,
                    "source": _text(x, "Source"),
                    "reference": _text(x, "Reference"),
                    "relation": relation.split(" ", 1)[0] if relation else "",
                }
            )
    if not disorders:
        raise SourceFormatError(f"{path.name}: no <Disorder> elements found")
    return pd.DataFrame(disorders), pd.DataFrame(xrefs, columns=["orpha", "source", "reference", "relation"])


def read_orphanet_genes(path: Path) -> pd.DataFrame:
    """en_product6.xml -> one row per disorder-gene association."""
    rows = []
    for el in _iter_disorders(path):
        code = _text(el, "OrphaCode")
        for assoc in el.findall("DisorderGeneAssociationList/DisorderGeneAssociation"):
            symbol = _text(assoc, "Gene/Symbol")
            if code and symbol:
                rows.append(
                    {
                        "orpha": f"ORPHA:{code}",
                        "gene_symbol": symbol,
                        "association_type": _text(assoc, "DisorderGeneAssociationType/Name"),
                        "status": _text(assoc, "DisorderGeneAssociationStatus/Name"),
                    }
                )
    if not rows:
        raise SourceFormatError(f"{path.name}: no disorder-gene associations found")
    return pd.DataFrame(rows)


def read_orphanet_prevalence(path: Path) -> pd.DataFrame:
    """en_product9_prev.xml -> one row per prevalence record."""
    rows = []
    for el in _iter_disorders(path):
        code = _text(el, "OrphaCode")
        for prev in el.findall("PrevalenceList/Prevalence"):
            rows.append(
                {
                    "orpha": f"ORPHA:{code}",
                    "prevalence_type": _text(prev, "PrevalenceType/Name"),
                    "qualification": _text(prev, "PrevalenceQualification/Name"),
                    "prevalence_class": _text(prev, "PrevalenceClass/Name"),
                    "geographic": _text(prev, "PrevalenceGeographic/Name"),
                    "validation": _text(prev, "PrevalenceValidationStatus/Name"),
                }
            )
    if not rows:
        raise SourceFormatError(f"{path.name}: no prevalence records found")
    return pd.DataFrame(rows)


def read_orphanet_classification_subtree(path: Path, root_code: str) -> pd.DataFrame:
    """en_product3_156.xml -> every disorder under the node with OrphaCode root_code.

    'path' joins the names of all ancestor groups (within the subtree) with ' > ', over all parents.
    """
    tree = ET.parse(path)
    root_node = None
    for node in tree.getroot().iter("ClassificationNode"):
        if _text(node, "Disorder/OrphaCode") == str(root_code):
            root_node = node
            break
    if root_node is None:
        raise SourceFormatError(f"{path.name}: classification node ORPHA:{root_code} not found")
    collected: dict[str, dict[str, Any]] = {}
    stack: list[tuple[ET.Element, tuple[str, ...]]] = [(root_node, ())]
    while stack:
        node, ancestors = stack.pop()
        code = _text(node, "Disorder/OrphaCode")
        name = _text(node, "Disorder/Name")
        entry = collected.setdefault(
            f"ORPHA:{code}", {"name": name, "disorder_type": _text(node, "Disorder/DisorderType/Name"), "paths": set()}
        )
        entry["paths"].update(ancestors)
        child_list = node.find("ClassificationNodeChildList")
        if child_list is not None:
            for child in child_list.findall("ClassificationNode"):
                stack.append((child, ancestors + (name,)))
    rows = [
        {"orpha": k, "name": v["name"], "disorder_type": v["disorder_type"], "path": " > ".join(sorted(v["paths"]))}
        for k, v in collected.items()
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Open Targets
def _norm_xref(value: str) -> str | None:
    value = value.strip().replace("_", ":", 1) if ":" not in value else value.strip()
    prefix, _, local = value.partition(":")
    prefix = prefix.upper()
    if prefix == "MONDO":
        return f"MONDO:{local}"
    if prefix in {"OMIM", "MIM"}:
        return f"OMIM:{local}" if local.isdigit() else None
    if prefix in {"ORPHANET", "ORPHA"}:
        return f"ORPHA:{local}" if local.isdigit() else None
    return None


def read_opentargets_disease_xrefs(directory: Path) -> pd.DataFrame:
    """Open Targets disease index -> (mondo, target) pairs linking MONDO to OMIM / Orphanet identifiers."""
    files = sorted(directory.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {directory}; run scripts/01_download_data.py")
    df = pd.concat([pd.read_parquet(f, columns=["id", "dbXRefs"]) for f in files], ignore_index=True)
    pairs: set[tuple[str, str]] = set()
    for disease_id, xrefs in zip(df["id"], df["dbXRefs"]):
        ids = {_norm_xref(str(disease_id))}
        if xrefs is not None:
            ids.update(_norm_xref(str(x)) for x in xrefs)
        ids.discard(None)
        mondos = [i for i in ids if i and i.startswith("MONDO:")]
        targets = [i for i in ids if i and not i.startswith("MONDO:")]
        pairs.update((m, t) for m in mondos for t in targets)
    return pd.DataFrame(sorted(pairs), columns=["mondo", "target"])


# --------------------------------------------------------------------------- Phenopacket Store
_ISO_AGE = re.compile(r"^P(?:(\d+(?:\.\d+)?)Y)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)W)?(?:(\d+(?:\.\d+)?)D)?")
_LOSS_WORDS = ("deletion", "ablation", "loss")
_GAIN_WORDS = ("duplication", "amplification", "gain", "insertion")
_OTHER_SV_WORDS = ("inversion", "translocation", "complex", "fusion")


def iso_age_to_months(value: str | None) -> float | None:
    if not value:
        return None
    m = _ISO_AGE.match(value)
    if not m or not any(m.groups()):
        return None
    y, mo, w, d = (float(g) if g else 0.0 for g in m.groups())
    return y * 12 + mo + w * 7 / 30.4375 + d / 30.4375


def parse_phenopacket(packet: dict[str, Any], source: str = "") -> dict[str, Any] | None:
    """GA4GH phenopacket -> flat case record, or None if it has no phenotype or no diagnosis."""
    observed: list[str] = []
    excluded: list[str] = []
    for feature in packet.get("phenotypicFeatures", []):
        term = (feature.get("type") or {}).get("id")
        if term:
            (excluded if feature.get("excluded") else observed).append(term)
    if not observed:
        return None

    disease_id = disease_label = ""
    gene = ""
    variants: list[dict[str, Any]] = []
    for interp in packet.get("interpretations", []):
        diagnosis = interp.get("diagnosis") or {}
        disease = diagnosis.get("disease") or {}
        if disease.get("id") and not disease_id:
            disease_id, disease_label = disease["id"], disease.get("label", "")
        for gi in diagnosis.get("genomicInterpretations", []):
            if gi.get("interpretationStatus", "CAUSATIVE") not in {"CAUSATIVE", "CONTRIBUTORY"}:
                continue
            desc = (gi.get("variantInterpretation") or {}).get("variationDescriptor") or {}
            symbol = (desc.get("geneContext") or {}).get("symbol", "")
            if symbol and not gene:
                gene = symbol
            vcf = desc.get("vcfRecord")
            structural = (desc.get("structuralType") or {}).get("label", "").lower()
            if vcf and vcf.get("ref") is not None and vcf.get("alt") is not None:
                ref, alt = str(vcf["ref"]), str(vcf["alt"])
                size = float(max(abs(len(alt) - len(ref)), 1))
                direction = "loss" if len(ref) > len(alt) else ("gain" if len(alt) > len(ref) else "")
                chrom = str(vcf.get("chrom", "")).lower().removeprefix("chr")
                variants.append({"kind": "sequence", "size_bp": size, "direction": direction, "mito": chrom in {"m", "mt"}})
            elif structural:
                if any(w in structural for w in _OTHER_SV_WORDS):
                    variants.append({"kind": "sv_other", "size_bp": None, "direction": "", "mito": False})
                else:
                    direction = "loss" if any(w in structural for w in _LOSS_WORDS) else (
                        "gain" if any(w in structural for w in _GAIN_WORDS) else ""
                    )
                    variants.append({"kind": "structural", "size_bp": None, "direction": direction, "mito": False})
            else:
                variants.append({"kind": "unknown", "size_bp": None, "direction": "", "mito": False})
    if not disease_id:
        diseases = packet.get("diseases") or []
        if diseases:
            term = diseases[0].get("term") or {}
            disease_id, disease_label = term.get("id", ""), term.get("label", "")
    if not disease_id:
        return None

    subject = packet.get("subject") or {}
    age = ((subject.get("timeAtLastEncounter") or {}).get("age") or {}).get("iso8601duration")
    parts = source.replace("\\", "/").split("/")
    cohort = parts[-2] if len(parts) >= 2 else ""
    if cohort == "phenopackets" and len(parts) >= 3:
        cohort = parts[-3]
    return {
        "case_id": str(packet.get("id", source)),
        "cohort": cohort,
        "source": source,
        "sex": str(subject.get("sex", "")).lower() or None,
        "age_months": iso_age_to_months(age),
        "observed": observed,
        "excluded": excluded,
        "disease_id": disease_id,
        "disease_label": disease_label,
        "gene": gene,
        "variants": variants,
    }


def iter_phenopackets(zip_path: Path) -> Iterator[dict[str, Any]]:
    """Every usable case in the Phenopacket Store release archive."""
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".json"):
                continue
            try:
                with zf.open(info) as fh:
                    packet = json.load(fh)
            except (json.JSONDecodeError, UnicodeDecodeError):
                log.warning("skipping unreadable JSON %s", info.filename)
                continue
            if not isinstance(packet, dict) or "phenotypicFeatures" not in packet:
                continue
            case = parse_phenopacket(packet, info.filename)
            if case is not None:
                yield case
