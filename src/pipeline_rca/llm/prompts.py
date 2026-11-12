"""Structured prompts for Stage 3 (RCA & Actionability Gate) and Stage 4 (Patch Synthesis)."""

from __future__ import annotations

import json

from pipeline_rca.contracts import (
    DiagnosisResult,
    LocalizedContext,
    VerificationReport,
)


def build_diagnosis_prompt(ctx: LocalizedContext) -> str:
    """Construct the bounded Stage 3 root-cause & triage gate prompt."""
    nodes_block = "\n\n".join(
        f"### {n.resource_type.upper()} `{n.name}` ({n.original_file_path})\n```sql\n{n.raw_code.strip()}\n```"
        for n in ctx.focal_nodes
    )
    sources_block = "\n".join(
        f"- `{s.name}` ({s.original_file_path}): columns={json.dumps(s.catalog_columns)}"
        for s in ctx.upstream_sources
    ) or "(none)"
    git_block = "\n\n".join(h.raw_patch for h in ctx.relevant_git_hunks) or "(ZERO GIT COMMITS)"
    yml_block = "\n\n".join(
        f"### `{path}`\n```yaml\n{content.strip()}\n```"
        for path, content in ctx.schema_yaml_files.items()
    )
    ast_block = "\n".join(
        f"- `{sig.node_name}`: missing_from_parents={sig.missing_from_parents}, "
        f"renamed_candidates={sig.renamed_candidates}, "
        f"unaggregated_multi_join={sig.has_unaggregated_multi_join}"
        for sig in ctx.ast_signals
    )

    return f"""You are a Staff Data Reliability Engineer performing root-cause analysis on a failed dbt run.

## Actionability Gate Rules (CRITICAL)
1. Classify `actionability` as `INFRA_OR_CONFIG` if the failure is caused by warehouse lock/statement timeouts, connection errors, or missing runtime `env_var` / CLI `--vars` with no buggy SQL commit.
2. Classify `actionability` as `SOURCE_DATA_ISSUE` if a data test (`not_null`, `unique`, `relationships`, non-empty row check) failed on upstream/staging data with ZERO git code changes (`zero_code_changes_detected=True`). NEVER propose SQL patches (`COALESCE`, `SELECT DISTINCT`, `WHERE x IS NOT NULL`) that hide corrupt upstream feeds.
3. Classify `actionability` as `CODE_FIXABLE` ONLY when the failure stems from SQL/YAML code, schema/alias drift, broken `ref()`, SQL cast/dialect/GROUP BY errors, join cardinality bugs, or intentional enum rollouts in git.

## Pre-Computed Deterministic Signals
- Incident: `{ctx.incident_id}`
- Primary failed node: `{ctx.primary_failed_node}` (`{ctx.failure_type}`)
- Zero git code changes: `{ctx.zero_code_changes_detected}`
- Infra timeout signature: `{ctx.infra_timeout_signature}`
- Missing env/var signature: `{ctx.missing_var_signature}`
- Downstream blast radius: `{ctx.downstream_blast_radius}`
- SQLGlot AST signals:
{ast_block}

## Error Messages
{chr(10).join(ctx.error_messages)}

## Recent Git Diff
```diff
{git_block}
```

## Upstream Sources
{sources_block}

## Pruned Focal SQL Models
{nodes_block}

## Schema & Project YAML
{yml_block}

Return a JSON object strictly matching the `DiagnosisResult` schema.
"""


def build_patch_prompt(
    ctx: LocalizedContext,
    diagnosis: DiagnosisResult,
    prior_failure: VerificationReport | None = None,
) -> str:
    """Construct the bounded Stage 4 SQL/YAML patch synthesis prompt."""
    files_map: dict[str, str] = {}
    for n in ctx.focal_nodes:
        if n.original_file_path:
            files_map[n.original_file_path] = n.raw_code
    for yml_path, yml_body in ctx.schema_yaml_files.items():
        files_map[yml_path] = yml_body

    files_rendered = "\n\n".join(
        f"### FILE: `{rel}`\n```\n{body}\n```"
        for rel, body in sorted(files_map.items())
    )

    retry_section = ""
    if prior_failure is not None:
        violations_txt = "\n".join(
            f"- [{v.rule_id}] {v.file_path or ''}: {v.detail}"
            for v in prior_failure.invariant_violations
        )
        retry_section = f"""
## PRIOR SANDBOX ATTEMPT #{prior_failure.attempt} FAILED — FIX THESE EXACT ERRORS
Command: `{prior_failure.dbt_command}` (exit={prior_failure.dbt_exit_code})
Violations:
{violations_txt}

dbt Output Excerpt:
```
{prior_failure.dbt_output_excerpt}
```
"""

    return f"""Generate a minimal, production-safe dbt patch for this `CODE_FIXABLE` incident.

## Hard Sandbox Verification Invariants (Anti-Cheat Gate)
1. `dbt build --select @{diagnosis.affected_target_model}` must exit 0 against PostgreSQL.
2. TEST-TAMPERING LOCK: Do NOT delete, comment out, or weaken existing `schema.yml` or `tests/*.sql` tests. You may only rename a tested column if the model's SQL column was legitimately renamed, or append a newly rolled-out enum to `accepted_values`.
3. AST SHORTCUT BLOCK: Do NOT add top-level `SELECT DISTINCT` or new `WHERE ... IS NOT NULL` predicates to silence duplicate/null tests. Fix 1:N join fan-outs via pre-aggregation CTEs or intermediate rollup models.
4. GRAIN & MEASURE CONSERVATION: Preserve primary key grain (`{diagnosis.grain_key_column}`) and numeric measure totals (`{diagnosis.conserved_sum_column}`).
5. Provide the COMPLETE updated file content for every modified file in `edits`.

## Confirmed Diagnosis
- Root cause node: `{diagnosis.root_cause_node}`
- Target model: `{diagnosis.affected_target_model}`
- Summary: {diagnosis.root_cause_summary}
- Downstream models: {diagnosis.affected_downstream_models}
{retry_section}
## Recent Git Diff
```diff
{chr(10).join(h.raw_patch for h in ctx.relevant_git_hunks)}
```

## Editable Project Files
{files_rendered}

Return a JSON object strictly matching the `CandidatePatch` schema.
"""
