"""Stage 4 deterministic Anti-Cheat Verification Guardrails.

Enforces 4 hard invariants on every CandidatePatch inside the Postgres sandbox:
  1. Subgraph `dbt build --select +<target_model>+` exits 0
  2. Test-Tampering Lock: existing schema.yml / singular tests cannot be deleted or weakened
  3. AST Shortcut Filter: blocks newly added outer `SELECT DISTINCT` or rogue `IS NOT NULL` filters
  4. Grain & Measure Parity: verifies key uniqueness/row-count & numeric `SUM()` conservation
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
from typing import Any

from psycopg import sql
import sqlglot
from sqlglot import exp
import yaml

from pipeline_rca.contracts import (
    CandidatePatch,
    DiagnosisResult,
    IncidentBundle,
    InvariantViolation,
    VerificationReport,
)
from pipeline_rca.localize.ast_lineage import extract_projected_columns, parse_postgres_ast
from pipeline_rca.sandbox.dbt_runner import prepare_scratch_project, run_dbt_in_sandbox
from pipeline_rca.sandbox.docker_pg import PostgresSandboxManager, SandboxDatabase
from pipeline_rca.sandbox.fixture_seed import (
    load_raw_csv_seeds,
    synthesize_minimal_sources_if_missing,
)


def _extract_yaml_model_tests(yml_text: str) -> dict[str, dict[str, set[str]]]:
    """Return `{model_name: {column_name: {test_kind, ...}}}` and accepted_values sets."""
    out: dict[str, dict[str, set[str]]] = {}
    try:
        doc = yaml.safe_load(yml_text) or {}
    except Exception:  # noqa: BLE001
        return out

    for model in doc.get("models") or []:
        mname = str(model.get("name") or "")
        if not mname:
            continue
        col_map: dict[str, set[str]] = {}
        for col in model.get("columns") or []:
            cname = str(col.get("name") or "")
            if not cname:
                continue
            kinds: set[str] = set()
            for t in col.get("tests") or []:
                if isinstance(t, str):
                    kinds.add(t)
                elif isinstance(t, dict):
                    for k, v in t.items():
                        kinds.add(str(k))
                        if k == "accepted_values" and isinstance(v, dict):
                            args = v.get("arguments") if isinstance(v.get("arguments"), dict) else v
                            for val in args.get("values") or []:
                                kinds.add(f"accepted_val:{val}")
            if kinds:
                col_map[cname] = kinds
        out[mname] = col_map
    return out


def check_test_tampering(
    original_project: Path,
    patched_project: Path,
    patch: CandidatePatch,
) -> list[InvariantViolation]:
    """Ensure CandidatePatch did not delete or weaken existing dbt tests."""
    violations: list[InvariantViolation] = []

    for edit in patch.edits:
        rel = Path(edit.relative_path)
        orig_file = original_project / rel

        # Block deleting or emptying singular SQL tests under tests/
        if rel.parts and rel.parts[0] == "tests" and orig_file.exists():
            if not edit.updated_content.strip() or "where 1=0" in edit.updated_content.lower().replace(" ", ""):
                violations.append(
                    InvariantViolation(
                        rule_id="TEST_TAMPERING",
                        file_path=edit.relative_path,
                        detail="Singular SQL data test cannot be emptied or short-circuited.",
                    )
                )

        if rel.suffix in {".yml", ".yaml"} and orig_file.exists():
            before_tests = _extract_yaml_model_tests(orig_file.read_text(encoding="utf-8"))
            after_tests = _extract_yaml_model_tests(edit.updated_content)

            for mname, before_cols in before_tests.items():
                if mname not in after_tests:
                    violations.append(
                        InvariantViolation(
                            rule_id="TEST_TAMPERING",
                            file_path=edit.relative_path,
                            detail=f"Model `{mname}` was removed from schema YAML tests.",
                        )
                    )
                    continue

                after_cols = after_tests[mname]
                # Find patched SQL projection for `mname` to tell if a tested column was legitimately renamed
                model_sql_files = list(patched_project.glob(f"models/**/{mname}.sql"))
                projected = (
                    set(extract_projected_columns(model_sql_files[0].read_text(encoding="utf-8")))
                    if model_sql_files
                    else set()
                )

                total_before_count = sum(
                    len([k for k in ks if not k.startswith("accepted_val:")])
                    for ks in before_cols.values()
                )
                total_after_count = sum(
                    len([k for k in ks if not k.startswith("accepted_val:")])
                    for ks in after_cols.values()
                )
                if total_after_count < total_before_count:
                    violations.append(
                        InvariantViolation(
                            rule_id="TEST_TAMPERING",
                            file_path=edit.relative_path,
                            detail=(
                                f"Schema test count on `{mname}` decreased from "
                                f"{total_before_count} to {total_after_count}."
                            ),
                        )
                    )
                    continue

                for col_name, req_kinds in before_cols.items():
                    if col_name in after_cols:
                        missing_kinds = req_kinds - after_cols[col_name]
                        if missing_kinds:
                            violations.append(
                                InvariantViolation(
                                    rule_id="TEST_TAMPERING",
                                    file_path=edit.relative_path,
                                    detail=(
                                        f"Tests/values removed from `{mname}.{col_name}`: "
                                        f"{sorted(missing_kinds)}"
                                    ),
                                )
                            )
                    elif not projected or col_name.lower() in projected:
                        violations.append(
                            InvariantViolation(
                                rule_id="TEST_TAMPERING",
                                file_path=edit.relative_path,
                                detail=(
                                    f"Tested column `{mname}.{col_name}` still exists in model SQL "
                                    f"but its schema tests were removed."
                                ),
                            )
                        )

    return violations


def _has_outer_select_distinct(tree: exp.Expression | None) -> bool:
    if tree is None:
        return False
    sel = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    return bool(sel and sel.args.get("distinct") is not None)


def _count_where_is_not_null(tree: exp.Expression | None) -> int:
    if tree is None:
        return 0
    count = 0
    for where_node in tree.find_all(exp.Where):
        for not_node in where_node.find_all(exp.Not):
            if isinstance(not_node.this, exp.Is) and isinstance(not_node.this.expression, exp.Null):
                count += 1
    return count


def check_ast_shortcuts(
    original_project: Path,
    patch: CandidatePatch,
) -> list[InvariantViolation]:
    """Inspect SQL AST diffs for blind `SELECT DISTINCT` or row-dropping `WHERE ... IS NOT NULL` cheats."""
    violations: list[InvariantViolation] = []

    for edit in patch.edits:
        rel = Path(edit.relative_path)
        if rel.suffix != ".sql" or (rel.parts and rel.parts[0] != "models"):
            continue
        orig_file = original_project / rel
        if not orig_file.exists():
            continue

        before_ast = parse_postgres_ast(orig_file.read_text(encoding="utf-8"))
        after_ast = parse_postgres_ast(edit.updated_content)

        if after_ast is None:
            violations.append(
                InvariantViolation(
                    rule_id="AST_SHORTCUT",
                    file_path=edit.relative_path,
                    detail="Patched SQL could not be parsed as valid Postgres SQL.",
                )
            )
            continue

        if not _has_outer_select_distinct(before_ast) and _has_outer_select_distinct(after_ast):
            violations.append(
                InvariantViolation(
                    rule_id="AST_SHORTCUT",
                    file_path=edit.relative_path,
                    detail=(
                        "Patch introduced top-level `SELECT DISTINCT` that was not in the original model; "
                        "fix join cardinality via pre-aggregation instead of deduplicating rows blindly."
                    ),
                )
            )

        before_nn = _count_where_is_not_null(before_ast)
        after_nn = _count_where_is_not_null(after_ast)
        if after_nn > before_nn:
            violations.append(
                InvariantViolation(
                    rule_id="AST_SHORTCUT",
                    file_path=edit.relative_path,
                    detail=(
                        "Patch introduced a new `WHERE ... IS NOT NULL` row-filtering predicate "
                        "that silently drops records."
                    ),
                )
            )

    return violations


def _check_grain_and_sum_invariants(
    db: SandboxDatabase,
    target_model: str,
    diagnosis: DiagnosisResult,
    schema: str = "analytics",
) -> tuple[list[InvariantViolation], int | None, int | None, float | None, float | None]:
    """Query Postgres post-build to verify primary key uniqueness/grain and revenue SUM conservation."""
    violations: list[InvariantViolation] = []
    row_count: int | None = None
    expected_grain_count: int | None = None
    measure_sum: float | None = None
    ref_sum: float | None = None

    try:
        exists = db.query_scalar(
            "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
            "WHERE table_schema = %s AND table_name = %s);",
            (schema, target_model),
        )
        if not exists:
            return violations, None, None, None, None

        cnt_sql = sql.SQL("SELECT COUNT(*) FROM {}.{}").format(
            sql.Identifier(schema), sql.Identifier(target_model)
        )
        row_count = int(db.query_scalar(cnt_sql.as_string()) or 0)
        if row_count == 0:
            violations.append(
                InvariantViolation(
                    rule_id="GRAIN_OR_SUM_DRIFT",
                    detail=f"Model `{target_model}` produced 0 rows after patch.",
                )
            )
            return violations, row_count, None, None, None

        # Check grain key uniqueness & parent row parity where applicable
        grain_col = diagnosis.grain_key_column
        if grain_col:
            col_exists = db.query_scalar(
                "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
                "WHERE table_schema = %s AND table_name = %s AND column_name = %s);",
                (schema, target_model, grain_col),
            )
            if col_exists:
                dist_sql = sql.SQL("SELECT COUNT(DISTINCT {}) FROM {}.{}").format(
                    sql.Identifier(grain_col),
                    sql.Identifier(schema),
                    sql.Identifier(target_model),
                )
                distinct_cnt = int(db.query_scalar(dist_sql.as_string()) or 0)
                if distinct_cnt != row_count:
                    violations.append(
                        InvariantViolation(
                            rule_id="GRAIN_OR_SUM_DRIFT",
                            detail=(
                                f"Grain violation on `{target_model}.{grain_col}`: "
                                f"COUNT(*)={row_count} != COUNT(DISTINCT {grain_col})={distinct_cnt}."
                            ),
                        )
                    )

        # Order-grain & order-revenue reconciliation against stg_orders when applicable
        if target_model == "fct_orders":
            expected_grain_count = int(
                db.query_scalar(f'SELECT COUNT(*) FROM "{schema}"."stg_orders";') or 0
            )
            if row_count != expected_grain_count:
                violations.append(
                    InvariantViolation(
                        rule_id="GRAIN_OR_SUM_DRIFT",
                        detail=(
                            f"`fct_orders` row count ({row_count}) drifted from "
                            f"`stg_orders` entity grain ({expected_grain_count})."
                        ),
                    )
                )
            measure_sum = float(
                db.query_scalar(f'SELECT COALESCE(SUM(net_order_cents), 0) FROM "{schema}"."fct_orders";')
                or 0.0
            )
            ref_sum = float(
                db.query_scalar(f'SELECT COALESCE(SUM(net_order_cents), 0) FROM "{schema}"."stg_orders";')
                or 0.0
            )
            if abs(measure_sum - ref_sum) > 0.01:
                violations.append(
                    InvariantViolation(
                        rule_id="GRAIN_OR_SUM_DRIFT",
                        detail=(
                            f"`fct_orders` SUM(net_order_cents)={measure_sum:.2f} drifted from "
                            f"`stg_orders` SUM(net_order_cents)={ref_sum:.2f}."
                        ),
                    )
                )
        elif target_model == "fct_revenue_daily":
            measure_sum = float(
                db.query_scalar(
                    f'SELECT COALESCE(SUM(net_revenue_cents), 0) FROM "{schema}"."fct_revenue_daily";'
                )
                or 0.0
            )
            ref_sum = float(
                db.query_scalar(f'SELECT COALESCE(SUM(net_order_cents), 0) FROM "{schema}"."stg_orders";')
                or 0.0
            )
            if abs(measure_sum - ref_sum) > 0.01:
                violations.append(
                    InvariantViolation(
                        rule_id="GRAIN_OR_SUM_DRIFT",
                        detail=(
                            f"`fct_revenue_daily` SUM(net_revenue_cents)={measure_sum:.2f} drifted from "
                            f"`stg_orders` SUM(net_order_cents)={ref_sum:.2f}."
                        ),
                    )
                )
        elif diagnosis.conserved_sum_column:
            scol = diagnosis.conserved_sum_column
            col_exists = db.query_scalar(
                "SELECT EXISTS (SELECT 1 FROM information_schema.columns "
                "WHERE table_schema = %s AND table_name = %s AND column_name = %s);",
                (schema, target_model, scol),
            )
            if col_exists:
                sum_sql = sql.SQL("SELECT COALESCE(SUM({}), 0) FROM {}.{}").format(
                    sql.Identifier(scol),
                    sql.Identifier(schema),
                    sql.Identifier(target_model),
                )
                measure_sum = float(db.query_scalar(sum_sql.as_string()) or 0.0)
    except Exception as exc:  # noqa: BLE001
        violations.append(
            InvariantViolation(
                rule_id="GRAIN_OR_SUM_DRIFT",
                detail=f"Post-build invariant query error: {exc}",
            )
        )

    return violations, row_count, expected_grain_count, measure_sum, ref_sum


def verify_candidate_patch(
    sandbox_mgr: PostgresSandboxManager,
    bundle: IncidentBundle,
    diagnosis: DiagnosisResult,
    patch: CandidatePatch,
    attempt: int,
    model_used: str,
) -> VerificationReport:
    """Run all 4 deterministic verification guardrails inside an isolated Postgres DB."""
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix=f"rca_verify_{bundle.incident_id[:12]}_") as tmp_str:
        tmp_root = Path(tmp_str)
        scratch_proj = prepare_scratch_project(bundle.project_dir, tmp_root, patch=patch)

        # Static guardrails first (fast fail if tests were deleted or shortcuts injected)
        violations: list[InvariantViolation] = []
        violations.extend(check_test_tampering(bundle.project_dir, scratch_proj, patch))
        violations.extend(check_ast_shortcuts(bundle.project_dir, patch))

        target_model = diagnosis.affected_target_model
        model_exists = any(scratch_proj.glob(f"models/**/{target_model}.sql"))
        dbt_args = (
            ["build", "--indirect-selection", "buildable", "--select", f"@{target_model}"]
            if model_exists
            else ["build"]
        )

        with sandbox_mgr.ephemeral_database(f"{bundle.incident_id[:14]}_t{attempt}") as db:
            if bundle.seeds_dir and bundle.seeds_dir.exists():
                load_raw_csv_seeds(db, bundle.seeds_dir)
            else:
                src_cat = {
                    s.name.split(".")[-1]: s.catalog_columns
                    for s in bundle.sources.values()
                }
                synthesize_minimal_sources_if_missing(db, scratch_proj, src_cat)

            dbt_res = run_dbt_in_sandbox(db, scratch_proj, dbt_args)
            excerpt = "\n".join(dbt_res.combined_output.splitlines()[-35:])

            if dbt_res.exit_code != 0:
                violations.append(
                    InvariantViolation(
                        rule_id="DBT_BUILD_FAILED",
                        detail=f"`dbt {' '.join(dbt_args)}` failed with exit code {dbt_res.exit_code}.",
                    )
                )
                return VerificationReport(
                    attempt=attempt,
                    model_used=model_used,
                    passed=False,
                    dbt_command=f"dbt {' '.join(dbt_args)}",
                    dbt_exit_code=dbt_res.exit_code,
                    dbt_output_excerpt=excerpt,
                    invariant_violations=violations,
                    elapsed_seconds=round(time.monotonic() - t0, 3),
                )

            db_violations, r_cnt, exp_cnt, m_sum, ref_sum = _check_grain_and_sum_invariants(
                db,
                target_model=target_model if model_exists else "fct_orders",
                diagnosis=diagnosis,
            )
            violations.extend(db_violations)

            return VerificationReport(
                attempt=attempt,
                model_used=model_used,
                passed=(len(violations) == 0),
                dbt_command=f"dbt {' '.join(dbt_args)}",
                dbt_exit_code=dbt_res.exit_code,
                dbt_output_excerpt=excerpt,
                invariant_violations=violations,
                target_row_count=r_cnt,
                expected_grain_count=exp_cnt,
                target_measure_sum=m_sum,
                reference_measure_sum=ref_sum,
                elapsed_seconds=round(time.monotonic() - t0, 3),
            )
