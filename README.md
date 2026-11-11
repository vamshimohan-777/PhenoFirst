# PhenoFirst

Phenotype-conditioned allocation of genetic tests under a budget.

Input: a child's observable phenotype as HPO terms, family history, the tests a centre can actually
order with their real prices, and a budget. Output: a ranked testing pathway - which test first, the
expected diagnostic yield of each step for *this* phenotype, expected cost per diagnosis, and the
conditions each step rules in or out.

PhenoFirst recommends a testing strategy. It does not make or exclude a diagnosis.

## Ground rules of this codebase

- **Real data only.** Every dataset is downloaded from its publisher by `scripts/01_download_data.py`
  and recorded with its SHA-256 in `data/raw/MANIFEST.json`. No sample, toy or placeholder dataset
  exists anywhere in the repository, and no script creates one.
- **No invented prices.** The test menu ships as a template with every price empty. The tools refuse
  to run until `config/test_menu.yaml` holds your centre's real prices. Two menus built from openly
  published price lists, with their sources, are in `config/menus/` and can be passed with `--menu`.
- **No invented literature numbers.** Calibration targets are the figures quoted in the project brief,
  each flagged `verified_against_primary_source: false` until you check it.
- One script, `08_simulate_from_annotations.py`, produces simulated children (the annotation-derived
  simulation in the validation plan). It is opt-in, is not part of the pipeline, and labels all its
  output `SIMULATED`.

## Status

As of 2026-11-10 steps 1-5 (ranking) run end to end on the real data, and the per-patient output
runs on real published cases in its prices-free form (`06_recommend.py --yields-only`).

| Check | Result |
|---|---|
| Calibration, fitted: exome/genome yield, trio increment | 35.5%, 12.5 points (by construction) |
| Calibration, held out: microarray yield (published 15-20%) | 16.1% |
| `p_explained`, proband-only factor | 0.850, 0.740 |
| Held-out real cases, true disorder in top 10: all / developmental | 56.6% / 50.2% |
| Held-out real cases, true gene in top 10: all / developmental | 60.2% / 52.9% |
| Tuned likelihood: unmatched LR, absent-feature floor, temperature | 1.0, 1.0, 0.7 |

Read these with three reservations:

- **The held-out microarray check is no longer a clean test.** It read 7.7%, then 12.1% and 12.6%, and
  reached 16.1% only after four faults were fixed, each found by inspecting the output of the previous
  run (founder-population priors, no clinic prior, an override that missed Fragile X, CNV sizes
  diluted by single-gene deletions). Each was a genuine fault and none was a parameter tuned to the
  target, but the figure has been looked at four times. Add independent targets from the four
  cost-effectiveness studies to `config/literature_yields.yaml` before reporting external validity.
- **Both likelihood floors tuned to 1.** On the published cases, features recorded as absent count
  *against* the true diagnosis at every penalty tried, and unexplained observed features are close
  to uninformative. The model therefore scores only what a disorder explains. This is a property of
  how those case reports were encoded and may not hold at a first consultation.
- **Absolute yields rest on three unverified figures**, read as additive: trio exome about 48% plus
  microarray about 16% implies about 65% for a genome. If the published exome figures already
  include copy-number findings, every absolute yield here is too high.

### Priced pathways on published price lists (2026-11-11)

There is still no `config/test_menu.yaml` for your own centre. To run the priced steps on real prices,
two openly published lists were turned into menus, each with its source and date in the file:

| Menu | Source | Tests and prices (INR) |
|---|---|---|
| `config/menus/ccmb_hyderabad_2026-02.yaml` | CSIR-CCMB Molecular Diagnostics charges dated 11-02-2026 (copy in `data/raw/price_lists/`) | DM1 TP-PCR 2,500; microdeletion MLPA 4,000; Fragile X TP-PCR 6,000; AS/PWS MS-MLPA 7,000; mitochondrial genome 7,500; exome 15,000; genome 75,000 |
| `config/menus/redcliffe_labs_2026-11.yaml` | Redcliffe Labs website, selling prices read 2026-11-10 | microarray 750K 16,000; exome 19,999; trio exome 49,999 |

The `detects` values in both are nominal, and the loci of the CCMB microdeletion MLPA are mapped from
the syndrome names printed in the list. Budgets below are the menus' own price points, not anyone's
actual budget.

Retrospective pathway validation, 2,395 held-out published developmental cases
(`results/<menu>/validation/summary.md`): share of cases whose causal variant a pathway could detect,
and mean expected spend.

| Menu, budget | Exome-first | PhenoFirst |
|---|---|---|
| CCMB, 15,000 | 69.1%, 15,000 | 64.1%, 14,479 |
| CCMB, 22,500 | 69.9%, 17,006 | 69.4%, 16,614 |
| CCMB, 30,000 | 69.9%, 18,812 | 69.5%, 17,367 |
| CCMB, 45,000 | 69.9%, 23,178 | 69.5%, 17,792 |
| CCMB, 75,000 | 69.9%, 23,178 | 72.3%, 62,798 |
| Redcliffe, 19,999 | 69.1%, 19,999 | 60.0%, 19,276 |
| Redcliffe, 35,999 | 70.5%, 24,936 | 70.0%, 25,581 |
| Redcliffe, 49,999 | 93.5%, 49,999 | 85.3%, 42,429 |
| Redcliffe, 65,999 | 94.8%, 51,041 | 94.2%, 54,951 |

What this shows, plainly:

- **On these cases PhenoFirst does not beat exome-first.** It reaches fewer diagnoses when the budget
  buys exactly one large test (it sometimes chooses the targeted tests or the microarray instead), is
  within half a point at larger budgets, and spends 2-23% less on the CCMB menu at 22,500-45,000.
- **The case set is tilted towards exome.** 93% of the published cases are sequence variants and 6%
  copy-number, against roughly a quarter copy-number in the calibrated clinic population. Among the
  154 developmental copy-number cases, exome-first at a one-test budget reaches none and PhenoFirst
  about 10% (Redcliffe, 19,999). A cohort ascertained before testing is needed to settle the question.
- **With a loose budget it spends the budget.** The objective is the highest yield within the budget,
  so at 75,000 on the CCMB menu it buys the genome for most children: 2.4 points more diagnoses for
  2.7 times the spend. A ceiling on cost per additional diagnosis is not implemented.
- These rates are conditional on a diagnosis existing and are not clinic yields.

Per-patient pathways (`results/<menu>/recommendations/`) and a shared-budget allocation for twelve
published cases (`results/<menu>/allocation/`) were produced with both menus.

## Setup (Windows PowerShell)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1
.\.venv\Scripts\Activate.ps1
```

`setup_venv.ps1` creates `.venv` (Python 3.12), installs the dependencies and runs
`scripts\check_environment.py`. On this machine Windows Application Control blocks the DLLs of very
recent wheels (pandas 3.1.1 and pyarrow 26.0.1 were blocked on 2026-11-10), so `requirements.txt`
pins `pandas<3` and `pyarrow<26`, which load.

On Linux/macOS: `python3.12 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && pip install --no-deps -e .`

## Pipeline

| Step | Command | Needs from you | Produces |
|---|---|---|---|
| 1 | `python scripts/01_download_data.py` | internet, ~0.6 GB | `data/raw/` + `MANIFEST.json` |
| 2 | `python scripts/02_build_knowledge_base.py` | - | `data/processed/kb/` + review tables |
| 3 | `python scripts/03_tune_likelihood.py` | - | `data/processed/tuned_likelihood.json` |
| 4 | `python scripts/04_calibrate_yields.py` | - | `data/processed/calibration.json` |
| 5 | `python scripts/05_validate_real_cases.py --budgets A,B,C` | real menu, real budgets | `results/validation/` |
| 6 | `python scripts/06_recommend.py --patient patients/X.yaml --budget N` | real menu, a patient | `results/recommendations/` |
| 7 | `python scripts/07_allocate_cohort.py --patients-dir patients --total-budget N` | real menu, patients | `results/allocation/` |

Steps 1-5 in one go: `powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1 -Budgets "A,B,C"`.
Without a menu or budgets it runs steps 1-4 and the phenotype-ranking half of step 5
(`05_validate_real_cases.py --ranking-only`), which need nothing from you.

Every script has `--help`. `01_download_data.py --dry-run` lists what would be fetched.

**Before you have prices:** `python scripts/06_recommend.py --case-key "<cohort>/<id>" --yields-only`
(or `--patient ...`) prints the expected yield of every defined test for that phenotype, with the
contributing genes. It uses no prices and does no optimisation, so it is not a pathway.

### What you must supply

1. **The test menu.** Copy `config/test_menu.template.yaml` to `config/test_menu.yaml` (git-ignored).
   For each test the centre can order: `available: true`, the real price, the currency, and where and
   when the price was obtained. Replace the nominal `detects` values with the laboratory's validated
   sensitivities where you have them. Gene panels and biochemical screens take a gene list file from
   the laboratory's own documentation.
2. **Budgets**, in the menu currency.
3. **Patients.** Copy `config/patient.template.yaml` to `patients/<id>.yaml` (git-ignored), or pass a
   GA4GH phenopacket JSON. To try the tool on a real published case:
   `python scripts/06_recommend.py --case-key "<cohort>/<id>" --budget N` (keys are listed in
   `results/validation/cases.csv`).
4. **Verification of literature values**: `config/literature_yields.yaml` and
   `config/mechanism_overrides.yaml` (see below).

## Data sources

All open, none needs an application. URLs and licences: `config/sources.yaml`.

| Dataset | Files | Used for |
|---|---|---|
| HPO | `hp.obo`, `phenotype.hpoa`, `genes_to_disease.txt` | ontology; disorder-phenotype annotations with frequencies, inheritance, onset; OMIM gene-disorder links |
| Orphanet (Orphadata) | products 1, 6, 9 (prevalence), 3 (genetic-disease classification) | OMIM/MONDO cross-references; causal gene links; prevalence -> prior; chromosomal disorders and their type |
| ClinVar | `variant_summary.txt.gz` | per-gene and per-disorder spectrum of pathogenic variant classes and CNV sizes (the coverage model) |
| ClinGen | gene-disease validity, dosage sensitivity | validity weighting; which genes a multi-gene CNV may be credited to |
| Gene2Phenotype | DDG2P (newest monthly release) | validity weighting; allelic requirement; DD gene list |
| Open Targets | disease index | MONDO -> OMIM / Orphanet identifier mapping (links ClinGen curations to disorders) |
| Phenopacket Store | `all_phenopackets.zip` | real published, molecularly solved cases: likelihood tuning (half) and validation (other half) |

Yield and cost parameters do not come from a cohort: yields are calibrated to published figures, costs
are your menu.

## How it works

**1. Aetiology units.** The knowledge base holds every way a child can have a known disorder:
a (disorder, gene) pair, a chromosomal disorder, or a disorder with no molecular test target (these
stay in the model as competitors that no genetic test can confirm). OMIM and Orphanet entries for the
same disorder are merged through Orphanet's exact cross-references; Orphanet umbrella entries are
folded into their OMIM subtypes.

**2. Prior.** Orphanet prevalence class per disorder, split equally across its genes; a default for
disorders with no usable record. Worldwide records are preferred, then European, then the median of
national records; founder-population records are never used. A centre can put its own country first
(`prior.geography_preference`). Adult-onset-only disorders are excluded for children.

**2b. Developmental-clinic prior.** Every child is seen *because of* a developmental problem, so the
prior is `prevalence x P(neurodevelopmental abnormality | disorder)`, the second factor being the
disorder's annotated frequency of HP:0012759 or anything below it. Disorders with no such annotation
keep a small incidental probability. Set `developmental_referral: false` in a patient file to use
the general prior instead.

**3. Phenotype likelihood** (`src/phenofirst/phenotype.py`). For each observed HPO term, a likelihood
ratio per disorder: annotated frequency over background frequency, taken at the best-matching
ancestor so that less specific and neighbouring terms get graded credit, with a floor for unexplained
features; the product is tempered because HPO terms are not independent. Explicitly absent features
are used when recorded. Under the clinic prior, developmental terms are scored among developmental
disorders only, so the referral reason is not counted twice. Three parameters are tuned on real
developmental cases (step 3): the floor for an observed feature a disorder does not explain, a
separate floor for a feature recorded as absent, and the temperature.

**4. Family history.** Consanguinity multiplies recessive units by `1 + F(1-q)/q` with `q` from the
unit's prevalence; an affected sibling or parent reweights units by Mendelian recurrence risks.

**5. Validity weighting.** Each (gene, disorder) unit carries its ClinGen / Gene2Phenotype
classification. By default moderate-or-better evidence is reportable and limited-or-worse is not.

**6. Coverage model** (`src/phenofirst/coverage.py`). Each unit has a spectrum of *atoms*: variant
class and, for CNVs, size bin - from ClinVar pathogenic records for the gene in that disorder (shrunk
towards the gene, then towards all genes), from the Orphanet chromosomal classification plus the
sizes of multi-gene pathogenic CNVs in ClinVar at the locus, or from a curated override. A test detects an atom with probability
`scope x sensitivity(class, size) x interpretation`: is the gene or locus within the assay's reach,
can the assay see that class at that size, and was it run as a trio.

**7. Expected yield.** `yield(test) = p_explained x sum over atoms of P(unit | phenotype) x validity x
share x detection`. Every yield decomposes into contributing genes, and the report shows them.

**8. Sequential optimisation** (`src/phenofirst/optimize.py`). Testing stops at the first diagnosis.
The solver enumerates every subset of the available tests exactly, keeps those within budget (cost
if every test is negative) and consistent with `requires` / `excludes`, takes the subset with the
highest expected yield, and orders it by dynamic programming to minimise expected spend. Tests
already done and negative condition the posterior first. Fixed strategies (exome-first,
microarray-first, cheapest-first) are evaluated under the same budget for comparison.
`07_allocate_cohort.py` extends this to one budget shared by several children.

**9. Calibration.** Two scale parameters cannot come from open data: the probability that the
condition is a reportable known disorder, and how much of the sequencing yield survives without
parental samples. They are solved from the exome/genome yield and trio increment in
`config/literature_yields.yaml`, evaluated on the clinic prior (the average referred child, no
individual phenotype) minus disorders recognised before referral (Down syndrome). The microarray
yield is held out and reported as external validation. Step 4 prints what the reference population
consists of - shares by unit kind and the largest contributors - so a miss can be traced.

## Outputs

- `results/recommendations/<id>.md` / `.json` - pathway table, per-step conditions, each test on its
  own with contributing genes, comparison with fixed strategies, what other budgets would buy, the
  phenotype match behind the differential, model provenance, limits.
- `results/validation/summary.md` - rank of the true disorder and gene; diagnosis reachable, mean
  spend and cost per diagnosis by budget and strategy with bootstrap intervals; the same split by
  variant class, HPO annotation depth and geography of prevalence evidence.
- `data/processed/kb/review_*.tsv` - how chromosomal disorders were typed, the highest-prior units,
  where each spectrum came from. Read these after step 2.

## Things to verify before relying on results

- `config/literature_yields.yaml`: the three targets are the brief's figures, unverified. Add targets
  from the four cost-effectiveness studies named in the brief.
- `config/mechanism_overrides.yaml`: mechanism shares for Fragile X, Prader-Willi, Angelman and
  myotonic dystrophy type 1 were entered from GeneReviews from memory and are flagged unverified.
  They exist because ClinVar variant counts cannot show that these disorders are caused by one
  recurrent expansion or by imprinting defects.
- `config/model.yaml`: every modelling choice (prevalence class values and geography rule, the
  clinic prior's incidental probability, default frequency, validity weights, recurrence risks, size
  bins) is listed there.
- `config/literature_yields.yaml`: the exclusion of Down syndrome from the reference population
  rests on how published yields are quoted and is flagged unverified.
- `config/test_menu.yaml`: the `detects` values are nominal until replaced.

## Known approximations

- ClinVar counts submitted variants, not patients. Submitter-count weighting only partly corrects
  this; recurrent non-sequence mechanisms outside the override file are under-represented.
- Repeat expansions and imprinting disorders are modelled only for the loci in the override file.
- Chromosomal disorders in Orphanet's classification are modelled as one lesion type each; the
  minority caused by a sequence variant in a single gene is not credited to sequencing.
- A CNV is counted as detectable when the lower edge of its size bin reaches the assay's threshold.
- Prevalence classes are coarse and mostly from European sources; most disorders have the lowest
  class or the default. A figure from a single country may itself reflect a local founder effect.
  Founder effects in your own population are not represented unless you add its records.
- Orphanet lists named syndromes. The long tail of unique, non-recurrent pathogenic CNVs has no
  entry, so copy-number yield is structurally under-represented.
- Phenotype-negative children are assumed to resemble diagnosed ones, so the overall chance of a
  known disorder is one calibrated constant. Phenotype shifts yield between tests, not the total.
- Published yields exclude clinically recognisable syndromes; only Down syndrome is excluded from
  the reference population here.
- Published validation cases are solved, well described and overlap HPO's own sources.
- The equity audit uses annotation depth and prevalence geography as proxies; the open cases have no
  ancestry labels.
- Nothing here has been validated prospectively. That needs a trial.

## Layout

```
config/      sources, model settings, menu template, literature targets, mechanism overrides, patient template
scripts/     setup_venv.ps1, run_pipeline.ps1, check_environment.py, 01-08 pipeline scripts
src/phenofirst/
  download.py  sources.py  hpo.py  kb.py          data in -> knowledge base
  phenotype.py coverage.py optimize.py engine.py  phenotype -> yields -> pathway
  evaluate.py  report.py                          validation and reports
data/        (git-ignored) raw downloads and the built knowledge base
results/     (git-ignored) validation, recommendations, allocation
```
