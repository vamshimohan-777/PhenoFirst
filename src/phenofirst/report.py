"""Human-readable (Markdown) rendering of PhenoFirst outputs."""

from __future__ import annotations

from typing import Any


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _money(x: float | None, currency: str) -> str:
    return "-" if x is None else f"{x:,.0f} {currency}".strip()


def _condition(c: dict[str, Any]) -> str:
    gene = f"{c['gene']} - " if c.get("gene") else ""
    mech = ", ".join(f"{k} {100 * v:.0f}%" for k, v in (c.get("mechanisms") or {}).items())
    return (
        f"{gene}{c['disease']} ({c['disease_id']}): {_pct(c['p_condition_at_this_step'])} likely at this point, "
        f"{_pct(c['p_detected_by_this_test'])} found by this test"
        + (f" [{mech}]" if mech else "")
    )


def recommendation_markdown(rec: dict[str, Any]) -> str:
    cur = rec["inputs"]["currency"]
    path = rec["recommended_pathway"]
    lines = [
        f"# PhenoFirst testing pathway - {rec['patient_id']}",
        "",
        "> " + rec["caveats"][0],
        "",
        "## Inputs",
        "",
        "Observed features: " + "; ".join(f"{t['label']} ({t['id']})" for t in rec["inputs"]["observed_terms"]),
    ]
    if rec["inputs"]["excluded_terms"]:
        lines.append("")
        lines.append("Absent features: " + "; ".join(f"{t['label']} ({t['id']})" for t in rec["inputs"]["excluded_terms"]))
    if rec["inputs"]["ignored_terms"]:
        lines.append("")
        lines.append("Ignored terms: " + "; ".join(f"{t['term']} ({t['reason']})" for t in rec["inputs"]["ignored_terms"]))
    fam = []
    if rec["inputs"]["consanguinity"] not in (None, "none", 0, 0.0):
        fam.append(f"consanguinity: {rec['inputs']['consanguinity']}")
    if rec["inputs"]["affected_sibling"]:
        fam.append("affected sibling")
    if rec["inputs"]["affected_parent"]:
        fam.append("affected parent")
    clinic = "developmental clinic (child referred for a neurodevelopmental problem)"
    lines += [
        "",
        "Prior: " + (clinic if rec["inputs"]["developmental_referral"] else "general (not a developmental referral)"),
        "",
        f"Family history: {', '.join(fam) if fam else 'none recorded'}",
        "",
        f"Tests already negative: {', '.join(rec['inputs']['prior_negative_tests']) or 'none'}",
        "",
        f"Budget for this child: {_money(rec['inputs']['budget'], cur)}",
        "",
        "## Recommended pathway",
        "",
    ]
    if not path["steps"]:
        lines.append("No available test both fits the budget and adds a meaningful chance of diagnosis.")
    else:
        lines += [
            f"Expected chance of a diagnosis: **{_pct(path['expected_yield'])}**. "
            f"Expected spend: **{_money(path['expected_cost'], cur)}** "
            f"(at most {_money(path['worst_case_cost'], cur)} if every test is negative). "
            f"Expected cost per diagnosis: {_money(path['expected_cost_per_diagnosis'], cur)}.",
            "",
            "| Step | Test | Price | Chance this step is reached | Diagnoses at this step | Cumulative yield |",
            "|---|---|---|---|---|---|",
        ]
        for s in path["steps"]:
            lines.append(
                f"| {s['step']} | {s['name']} | {_money(s['cost'], cur)} | {_pct(s['p_reach_this_step'])} | "
                f"{_pct(s['yield_at_this_step'])} | {_pct(s['cumulative_yield'])} |"
            )
        lines.append("")
        lines.append("Stop at the first test that gives a diagnosis.")
        for s in path["steps"]:
            lines += ["", f"### Step {s['step']}: {s['name']}", ""]
            lines.append(
                f"If this step is reached, the chance it gives the diagnosis is {_pct(s['yield_if_reached'])}. "
                "Conditions it is most likely to reveal - and makes less likely if negative:"
            )
            lines.append("")
            for c in s.get("conditions_discriminated") or []:
                lines.append(f"- {_condition(c)}")

    lines += [
        "",
        "## Each available test on its own",
        "",
        "| Test | Price | Expected yield | Cost per diagnosis | Main contributing genes |",
        "|---|---|---|---|---|",
    ]
    for t in rec["standalone_tests"]:
        genes = ", ".join(f"{c['gene'] or c['disease']} ({_pct(c['yield'])})" for c in t["top_contributors"])
        lines.append(
            f"| {t['name']} | {_money(t['cost'], cur)} | {_pct(t['expected_yield'])} | "
            f"{_money(t['cost_per_diagnosis'], cur)} | {genes or '-'} |"
        )

    lines += ["", "## Compared with fixed strategies under the same budget", "", "| Strategy | Tests | Expected yield | Expected spend | Cost per diagnosis |", "|---|---|---|---|---|"]
    lines.append(
        f"| PhenoFirst | {' > '.join(path['tests']) or '-'} | {_pct(path['expected_yield'])} | "
        f"{_money(path['expected_cost'], cur)} | {_money(path['expected_cost_per_diagnosis'], cur)} |"
    )
    for name, b in rec["baselines"].items():
        lines.append(
            f"| {name} | {' > '.join(b['tests']) or '-'} | {_pct(b['expected_yield'])} | "
            f"{_money(b['expected_cost'], cur)} | {_money(b['expected_cost_per_diagnosis'], cur)} |"
        )

    lines += ["", "## What other budgets would buy", "", "| Spend if all negative | Tests | Expected yield | Within budget |", "|---|---|---|---|"]
    for f in rec["budget_frontier"]:
        lines.append(
            f"| {_money(f['worst_case_cost'], cur)} | {' > '.join(f['tests']) or 'no testing'} | "
            f"{_pct(f['expected_yield'])} | {'yes' if f['within_budget'] else 'no'} |"
        )

    lines += ["", "## Phenotype match (why these conditions)", ""]
    for d in rec["differential"][:10]:
        gene = f"{d['gene']} - " if d.get("gene") else ""
        lines.append(
            f"- **{gene}{d['disease']}** ({d['disease_id']}; {d['kind']}; validity: {d['validity']}): "
            f"{_pct(d['probability_given_known_disorder'])} of the known-disorder probability"
        )
        matched = [e for e in d["evidence"] if e["status"] == "matched"]
        if matched:
            lines.append("  - explained features: " + "; ".join(f"{e['label']} (LR {e['likelihood_ratio']:.1f})" for e in matched))
        unmatched = [e["label"] for e in d["evidence"] if e["status"] == "unexplained"]
        if unmatched:
            lines.append("  - not explained: " + "; ".join(unmatched))

    m = rec["model"]
    lines += [
        "",
        "## Model and provenance",
        "",
        f"- Probability that the condition is a reportable known disorder (calibrated): {m['p_explained']:.3f}",
        f"- Proband-only interpretation factor (calibrated): {m['proband_only_factor']:.3f}",
        f"- Likelihood parameters: unmatched LR {m['unmatched_lr']}, absent-feature floor {m['excluded_lr_floor']}, temperature {m['evidence_temperature']} - {m['likelihood_parameters']}",
        f"- Knowledge base: {m['knowledge_base']} built {m['knowledge_base_built_at']}",
        f"- Test menu: {m['menu']} ({m['centre']})",
        "",
        "## Limits",
        "",
    ]
    lines += [f"- {c}" for c in rec["caveats"]]
    return "\n".join(lines) + "\n"


def yields_markdown(rec: dict[str, Any]) -> str:
    """Markdown for the unpriced output: expected yield of each test on its own."""
    lines = [
        f"# PhenoFirst expected yield per test - {rec['patient_id']}",
        "",
        "> " + rec["caveats"][0],
        "",
        "Observed features: " + "; ".join(f"{t['label']} ({t['id']})" for t in rec["inputs"]["observed_terms"]),
    ]
    if rec["inputs"]["excluded_terms"]:
        lines += ["", "Absent features: " + "; ".join(f"{t['label']} ({t['id']})" for t in rec["inputs"]["excluded_terms"])]
    if rec["inputs"]["ignored_terms"]:
        lines += ["", "Ignored terms: " + "; ".join(f"{t['term']} ({t['reason']})" for t in rec["inputs"]["ignored_terms"])]
    lines += [
        "",
        "Tests already negative: " + (", ".join(rec["inputs"]["prior_negative_tests"]) or "none"),
        "",
        "| Test | Expected yield | Main contributing genes / disorders |",
        "|---|---|---|",
    ]
    for t in rec["standalone_tests"]:
        genes = ", ".join(f"{c['gene'] or c['disease']} ({_pct(c['yield'])})" for c in t["top_contributors"])
        lines.append(f"| {t['name']} | {_pct(t['expected_yield'])} | {genes or '-'} |")
    lines += ["", "## Phenotype match", ""]
    for d in rec["differential"][:10]:
        gene = f"{d['gene']} - " if d.get("gene") else ""
        lines.append(
            f"- **{gene}{d['disease']}** ({d['disease_id']}; {d['kind']}; validity: {d['validity']}): "
            f"{_pct(d['probability_given_known_disorder'])} of the known-disorder probability"
        )
    m = rec["model"]
    lines += [
        "",
        "## Model and provenance",
        "",
        f"- p_explained {m['p_explained']:.3f}; proband-only factor {m['proband_only_factor']:.3f}",
        f"- Likelihood parameters: unmatched LR {m['unmatched_lr']}, absent-feature floor {m['excluded_lr_floor']}, "
        f"temperature {m['evidence_temperature']} - {m['likelihood_parameters']}",
        f"- Knowledge base: {m['knowledge_base']} built {m['knowledge_base_built_at']}",
        f"- Test definitions: {m['menu']} (nominal sensitivities unless replaced)",
        "",
        "## Limits",
        "",
    ]
    lines += [f"- {c}" for c in rec["caveats"]]
    return "\n".join(lines) + "\n"


def table_markdown(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    """Simple Markdown table: columns is a list of (key, header)."""
    out = ["| " + " | ".join(h for _, h in columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key)
            if isinstance(value, float):
                cells.append(f"{value:.4g}")
            elif isinstance(value, list | tuple) and len(value) == 2 and all(isinstance(v, float) for v in value):
                cells.append(f"{value[0]:.4g} - {value[1]:.4g}")
            else:
                cells.append("-" if value is None else str(value))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"
