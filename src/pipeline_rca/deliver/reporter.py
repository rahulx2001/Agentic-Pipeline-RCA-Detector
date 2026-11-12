"""Stage 5: Deterministic Evidence Report, JSON artifact, and `git apply`-ready `.patch` writer."""

from __future__ import annotations

import difflib
from pathlib import Path

from pipeline_rca.contracts import (
    ActionabilityClass,
    CandidatePatch,
    PricingTier,
    RunOutcome,
)


def compute_unified_patch(original_project_dir: Path, patch: CandidatePatch) -> str:
    """Produce a standard `git apply`-compatible unified diff across all edited/added files."""
    chunks: list[str] = []
    for edit in patch.edits:
        rel = edit.relative_path.lstrip("/")
        orig_path = original_project_dir / rel
        old_lines = (
            orig_path.read_text(encoding="utf-8").splitlines(keepends=True)
            if orig_path.exists()
            else []
        )
        new_lines = edit.updated_content.splitlines(keepends=True)
        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] += "\n"

        from_file = f"a/{rel}" if orig_path.exists() else "/dev/null"
        to_file = f"b/{rel}"
        diff_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=from_file,
                tofile=to_file,
                lineterm="\n",
            )
        )
        if diff_lines:
            header = f"diff --git a/{rel} b/{rel}\n"
            chunks.append(header + "".join(diff_lines))
    return "\n".join(chunks)


def _render_report_markdown(outcome: RunOutcome) -> str:
    d = outcome.diagnosis
    ledger = outcome.ledger
    c2026 = ledger.total_cost_usd(PricingTier.STD_2026)
    c2027 = ledger.total_cost_usd(PricingTier.STD_2027)
    cflex = ledger.total_cost_usd(PricingTier.FLEX_2026)

    status_label = (
        "VALIDATED PATCH READY (Draft PR Eligible)"
        if outcome.pr_emitted
        else (
            f"GATED — REPORT ONLY (`{d.actionability.value}`, SQL Patch Deliberately Withheld)"
            if d.actionability != ActionabilityClass.CODE_FIXABLE
            else "UNVERIFIED — SANDBOX FAILED (PR Suppressed)"
        )
    )

    blast = ", ".join(f"`{m}`" for m in d.affected_downstream_models) or "_None (leaf node)_"
    evidence_md = "\n".join(f"- {item}" for item in d.evidence) or "- _(none)_"
    remediation_md = "\n".join(f"1. {step}" for step in d.remediation_steps) or "1. Review evidence."

    attempts_rows = []
    for v in outcome.verification_attempts:
        viol_summary = (
            "PASS (0 violations)"
            if v.passed
            else "; ".join(f"{x.rule_id}: {x.detail}" for x in v.invariant_violations)
        )
        grain_str = (
            f"{v.target_row_count}"
            + (f" / {v.expected_grain_count}" if v.expected_grain_count is not None else "")
            if v.target_row_count is not None
            else "-"
        )
        sum_str = f"{v.target_measure_sum:.2f}" if v.target_measure_sum is not None else "-"
        attempts_rows.append(
            f"| {v.attempt} | `{v.model_used}` | `{v.dbt_command}` | "
            f"{'PASS' if v.passed else 'FAIL'} | {grain_str} | {sum_str} | {v.elapsed_seconds:.2f}s | {viol_summary} |"
        )

    sandbox_section = ""
    if attempts_rows:
        sandbox_section = (
            "## Disposable Postgres Sandbox Verification\n\n"
            f"- **Sandbox Engine:** `{outcome.sandbox_backend}`\n\n"
            "| Try | Model | Command | Status | Rows (Actual/Expected) | Measure SUM | Time | Guardrail Details |\n"
            "| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :--- |\n"
            + "\n".join(attempts_rows)
            + "\n"
        )
    else:
        sandbox_section = (
            "## Disposable Postgres Sandbox Verification\n\n"
            f"_Skipped patch loop because Actionability Gate classified incident as `{d.actionability.value}`._\n"
        )

    patch_section = ""
    if outcome.pr_emitted and outcome.unified_diff:
        patch_section = f"## Validated Unified Patch (`proposed_fix.patch`)\n\n```diff\n{outcome.unified_diff.strip()}\n```\n"
    elif d.diagnostic_sql:
        patch_section = f"## Diagnostic Triage Query (Read-Only)\n\n```sql\n{d.diagnostic_sql.strip()}\n```\n"

    return f"""# Pipeline Failure RCA Report: `{outcome.incident_id}`

- **Outcome:** **{status_label}**
- **Actionability Gate:** `{d.actionability.value}` (category: `{d.failure_category.value}`, confidence: `{d.confidence:.0%}`)
- **Root-Cause Locus:** `{d.root_cause_node}` → failed target `{d.affected_target_model}`
- **Downstream Blast Radius:** {blast}
- **Turnaround Time:** `{outcome.total_elapsed_seconds:.2f}s`

## Root-Cause Summary

{d.root_cause_summary}

## Supporting Evidence

{evidence_md}

{sandbox_section}
{patch_section}
## Recommended Engineering Action

{remediation_md}

## Token & Unit-Economics Ledger

| Calls | Input Tokens | Output Tokens | Thinking Tokens | 2026 Std USD | 2027 Std USD | 2026 Flex USD |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| {len(ledger.calls)} | {ledger.total_input_tokens:,} | {ledger.total_output_tokens:,} | {ledger.total_thinking_tokens:,} | ${c2026:.4f} | ${c2027:.4f} | ${cflex:.4f} |
"""


def _render_pr_draft_markdown(outcome: RunOutcome) -> str:
    assert outcome.validated_patch is not None
    p = outcome.validated_patch
    d = outcome.diagnosis
    last_v = outcome.verification_attempts[-1]
    edits_list = "\n".join(f"- `{e.relative_path}` — {e.rationale}" for e in p.edits)
    ut_line = (
        f"- Added dbt unit test: `{p.added_unit_test_name}`\n"
        if p.added_unit_test_name
        else ""
    )

    return f"""# [Draft PR] {p.patch_title}

## Why This Failed
{d.root_cause_summary}

## Supporting Evidence
{chr(10).join('- ' + item for item in d.evidence)}

## Files Modified
{edits_list}
{ut_line}
## Disposable Postgres Validation (`{outcome.sandbox_backend}`)
- Command: `{last_v.dbt_command}` → **EXIT 0 (PASS)**
- Anti-cheat checks: Test-Tampering Lock PASS · SQLGlot AST Guard PASS · Grain & Measure Parity PASS
- Post-fix row count: `{last_v.target_row_count}` | Conserved sum: `{last_v.target_measure_sum}`
- Downstream marts verified green: {", ".join(f"`{m}`" for m in d.affected_downstream_models) or "_(leaf)_"}
"""


def write_run_artifacts(
    outcome: RunOutcome,
    runs_root: Path,
) -> Path:
    """Persist `report.md`, `report.json`, and (only if validated) `proposed_fix.patch` + `pr_draft.md`."""
    out_dir = runs_root / outcome.incident_id
    out_dir.mkdir(parents=True, exist_ok=True)
    outcome.output_dir = out_dir

    # Clean stale patch files if re-running into an existing folder
    for stale in ("proposed_fix.patch", "pr_draft.md"):
        (out_dir / stale).unlink(missing_ok=True)

    (out_dir / "report.md").write_text(_render_report_markdown(outcome), encoding="utf-8")
    if outcome.pr_emitted and outcome.validated_patch is not None and outcome.unified_diff.strip():
        (out_dir / "proposed_fix.patch").write_text(outcome.unified_diff, encoding="utf-8")
        (out_dir / "pr_draft.md").write_text(_render_pr_draft_markdown(outcome), encoding="utf-8")

    (out_dir / "report.json").write_text(
        outcome.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return out_dir
