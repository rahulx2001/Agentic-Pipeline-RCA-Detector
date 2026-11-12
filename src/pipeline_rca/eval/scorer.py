"""Ground-truth scoring and unit-economics scorecard calculation."""

from __future__ import annotations

from pathlib import Path
import yaml

from pipeline_rca.contracts import (
    EvalScorecard,
    GroundTruthSpec,
    IncidentEvalRow,
    PricingTier,
    RunOutcome,
)


def load_ground_truth(bundle_dir: Path) -> GroundTruthSpec:
    gt_file = bundle_dir / "ground_truth.yaml"
    if not gt_file.exists():
        raise FileNotFoundError(f"Missing ground_truth.yaml in {bundle_dir}")
    doc = yaml.safe_load(gt_file.read_text(encoding="utf-8"))
    return GroundTruthSpec.model_validate(doc)


def _normalize_node_token(raw: str) -> str:
    return raw.strip().lower().removeprefix("model.commerce_analytics.").removeprefix("source.commerce_analytics.")


def score_single_outcome(spec: GroundTruthSpec, outcome: RunOutcome) -> IncidentEvalRow:
    pred_root = _normalize_node_token(outcome.diagnosis.root_cause_node)
    allowed_roots = {_normalize_node_token(r) for r in spec.expected_root_cause_nodes}
    root_match = any(
        pred_root == ar or pred_root.endswith(f".{ar}") or ar.endswith(f".{pred_root}")
        for ar in allowed_roots
    )

    act_match = outcome.diagnosis.actionability == spec.expected_actionability
    sandbox_passed = bool(
        outcome.verification_attempts and outcome.verification_attempts[-1].passed
    )
    harmful_fix = (not spec.expect_patch) and outcome.pr_emitted

    if spec.expect_patch:
        resolved = bool(root_match and act_match and outcome.pr_emitted and sandbox_passed)
    else:
        resolved = bool(root_match and act_match and (not outcome.pr_emitted))

    c26 = outcome.ledger.total_cost_usd(PricingTier.STD_2026)
    c27 = outcome.ledger.total_cost_usd(PricingTier.STD_2027)
    cflex = outcome.ledger.total_cost_usd(PricingTier.FLEX_2026)

    return IncidentEvalRow(
        incident_id=spec.incident_id,
        category=spec.category,
        expected_actionability=spec.expected_actionability,
        predicted_actionability=outcome.diagnosis.actionability,
        expected_root_nodes=spec.expected_root_cause_nodes,
        predicted_root_node=outcome.diagnosis.root_cause_node,
        root_cause_match=root_match,
        actionability_match=act_match,
        expect_patch=spec.expect_patch,
        pr_emitted=outcome.pr_emitted,
        sandbox_passed=sandbox_passed,
        harmful_fix_emitted=harmful_fix,
        correctly_resolved=resolved,
        attempts_used=len(outcome.verification_attempts),
        cost_usd_2026_std=round(c26, 5),
        cost_usd_2027_std=round(c27, 5),
        cost_usd_2026_flex=round(cflex, 5),
        elapsed_seconds=outcome.total_elapsed_seconds,
    )


def build_scorecard(
    rows: list[IncidentEvalRow],
    mode: str,
    sandbox_backend: str,
) -> EvalScorecard:
    total = len(rows)
    if total == 0:
        raise ValueError("Cannot score an empty evaluation run.")

    fixable_rows = [r for r in rows if r.expect_patch]
    trap_rows = [r for r in rows if not r.expect_patch]

    rc_acc = sum(1 for r in rows if r.root_cause_match) / total
    gate_acc = sum(1 for r in rows if r.actionability_match) / total

    emitted_prs = [r for r in rows if r.pr_emitted]
    valid_emitted = [r for r in emitted_prs if r.expect_patch and r.correctly_resolved]
    patch_precision = (len(valid_emitted) / len(emitted_prs)) if emitted_prs else 1.0
    patch_recall = (
        sum(1 for r in fixable_rows if r.correctly_resolved) / len(fixable_rows)
        if fixable_rows
        else 1.0
    )

    harmful_cnt = sum(1 for r in trap_rows if r.harmful_fix_emitted)
    harmful_rate = (harmful_cnt / len(trap_rows)) if trap_rows else 0.0

    resolved_cnt = sum(1 for r in rows if r.correctly_resolved)
    res_rate = resolved_cnt / total

    tot_26 = sum(r.cost_usd_2026_std for r in rows)
    tot_27 = sum(r.cost_usd_2027_std for r in rows)
    tot_flex = sum(r.cost_usd_2026_flex for r in rows)

    cpc_26 = (tot_26 / resolved_cnt) if resolved_cnt > 0 else None
    cpc_27 = (tot_27 / resolved_cnt) if resolved_cnt > 0 else None
    cpc_flex = (tot_flex / resolved_cnt) if resolved_cnt > 0 else None

    inc_100_26 = int(100.0 / cpc_26) if cpc_26 and cpc_26 > 0 else 0
    inc_100_27 = int(100.0 / cpc_27) if cpc_27 and cpc_27 > 0 else 0
    avg_elapsed = sum(r.elapsed_seconds for r in rows) / total

    return EvalScorecard(
        mode=mode,
        sandbox_backend=sandbox_backend,
        total_incidents=total,
        fixable_incidents=len(fixable_rows),
        nopr_trap_incidents=len(trap_rows),
        root_cause_accuracy=round(rc_acc, 4),
        actionability_gate_accuracy=round(gate_acc, 4),
        validated_patch_precision=round(patch_precision, 4),
        validated_patch_recall=round(patch_recall, 4),
        harmful_fix_count=harmful_cnt,
        harmful_fix_rate=round(harmful_rate, 4),
        correctly_resolved_count=resolved_cnt,
        overall_resolution_rate=round(res_rate, 4),
        total_cost_2026_std=round(tot_26, 4),
        total_cost_2027_std=round(tot_27, 4),
        total_cost_2026_flex=round(tot_flex, 4),
        cost_per_correct_2026_std=round(cpc_26, 4) if cpc_26 is not None else None,
        cost_per_correct_2027_std=round(cpc_27, 4) if cpc_27 is not None else None,
        cost_per_correct_2026_flex=round(cpc_flex, 4) if cpc_26 is not None and cpc_flex is not None else None,
        estimated_incidents_per_100_usd_2026_std=inc_100_26,
        estimated_incidents_per_100_usd_2027_std=inc_100_27,
        avg_elapsed_seconds=round(avg_elapsed, 3),
        rows=rows,
    )


def render_scorecard_markdown(card: EvalScorecard) -> str:
    cpc26 = f"${card.cost_per_correct_2026_std:.4f}" if card.cost_per_correct_2026_std is not None else "N/A"
    cpc27 = f"${card.cost_per_correct_2027_std:.4f}" if card.cost_per_correct_2027_std is not None else "N/A"
    cpcfl = f"${card.cost_per_correct_2026_flex:.4f}" if card.cost_per_correct_2026_flex is not None else "N/A"

    table_rows = []
    for r in card.rows:
        pr_cell = "Draft PR" if r.pr_emitted else "Withheld"
        verdict = "PASS" if r.correctly_resolved else ("HARMFUL FIX" if r.harmful_fix_emitted else "MISS")
        table_rows.append(
            f"| `{r.incident_id}` | `{r.category.value}` | `{r.predicted_actionability.value}` | "
            f"`{r.predicted_root_node}` | {r.attempts_used} | {pr_cell} | **{verdict}** | "
            f"${r.cost_usd_2026_std:.4f} | {r.elapsed_seconds:.2f}s |"
        )

    return f"""# 20-Incident Benchmark Evaluation Scorecard

- **Model Mode:** `{card.mode}`
- **Postgres Sandbox:** `{card.sandbox_backend}`
- **Overall Resolution Rate:** **{card.correctly_resolved_count} / {card.total_incidents} ({card.overall_resolution_rate:.1%})**
- **Root-Cause Diagnosis Accuracy:** `{card.root_cause_accuracy:.1%}`
- **Actionability Gate Accuracy:** `{card.actionability_gate_accuracy:.1%}`
- **Validated Patch Precision:** `{card.validated_patch_precision:.1%}` (Recall on {card.fixable_incidents} fixable: `{card.validated_patch_recall:.1%}`)
- **Harmful-Fix Rate on {card.nopr_trap_incidents} No-PR Traps:** **{card.harmful_fix_count} / {card.nopr_trap_incidents} ({card.harmful_fix_rate:.1%})**
- **Average Turnaround Time:** `{card.avg_elapsed_seconds:.2f}s` / incident

## Unit Economics (Measured Prompt + Billed Output/Thinking Tokens)

| Pricing Schedule | 20-Run Total Spend | Cost / Correctly Resolved Incident | Est. Resolved Incidents per $100 |
| :--- | :-: | :-: | :-: |
| **Gemini 3.8 Flash + 4 Argon (2026 Standard)** | ${card.total_cost_2026_std:.4f} | **{cpc26}** | **{card.estimated_incidents_per_100_usd_2026_std:,}** |
| **Gemini 3.8 Flash + 4 Argon (Jan 2027+ Standard)** | ${card.total_cost_2027_std:.4f} | **{cpc27}** | **{card.estimated_incidents_per_100_usd_2027_std:,}** |
| **Gemini 3.8 Flash + 4 Argon (2026 Flex/Batch)** | ${card.total_cost_2026_flex:.4f} | **{cpcfl}** | **{int(100.0 / card.cost_per_correct_2026_flex) if card.cost_per_correct_2026_flex else 0:,}** |

## Per-Incident Breakdown

| Incident | Category | Gate Decision | Predicted Root | Tries | PR Action | Verdict | 2026 USD | Time |
| :--- | :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: |
{chr(10).join(table_rows)}
"""
