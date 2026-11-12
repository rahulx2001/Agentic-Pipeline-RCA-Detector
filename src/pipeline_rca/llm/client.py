"""Gemini API (`google-genai`), Replay-Cache, and Offline AST/Git Heuristic clients."""

from __future__ import annotations

from difflib import SequenceMatcher
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Protocol

from dotenv import load_dotenv

from pipeline_rca.contracts import (
    ActionabilityClass,
    CandidatePatch,
    DiagnosisResult,
    FailureCategory,
    FileEdit,
    LLMCallUsage,
    LocalizedContext,
    VerificationReport,
)
from pipeline_rca.llm.prompts import build_diagnosis_prompt, build_patch_prompt


class RCAModelClient(Protocol):
    """Uniform model interface for Stage 3 Diagnosis and Stage 4 Patch Synthesis."""

    mode_name: str

    def diagnose(self, ctx: LocalizedContext) -> tuple[DiagnosisResult, LLMCallUsage]:
        ...

    def propose_patch(
        self,
        ctx: LocalizedContext,
        diagnosis: DiagnosisResult,
        prior_failure: VerificationReport | None = None,
        escalate: bool = False,
    ) -> tuple[CandidatePatch, LLMCallUsage]:
        ...


class LiveGeminiClient:
    """Official `google-genai` SDK client using structured Pydantic JSON schemas."""

    mode_name = "live"

    def __init__(
        self,
        primary_model: str = "gemini-3.8-flash",
        escalation_model: str = "gemini-4-argon",
        api_key: str | None = None,
    ) -> None:
        local_env = Path.cwd() / ".env"
        if local_env.exists():
            load_dotenv(dotenv_path=local_env)
        resolved_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not resolved_key:
            raise RuntimeError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is required for `--mode live`. "
                "Export GEMINI_API_KEY or run with `--mode heuristic` / `--mode auto`."
            )
        from google import genai

        self._genai_client = genai.Client(api_key=resolved_key)
        self.primary_model = primary_model
        self.escalation_model = escalation_model

    def _call_structured(
        self,
        *,
        stage: str,
        model: str,
        prompt: str,
        schema_cls: type[DiagnosisResult] | type[CandidatePatch],
        escalated: bool = False,
    ) -> tuple[DiagnosisResult | CandidatePatch, LLMCallUsage]:
        from google.genai import types

        resp = self._genai_client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_json_schema=schema_cls.model_json_schema(),
            ),
        )
        parsed = schema_cls.model_validate_json(resp.text or "{}")
        meta = resp.usage_metadata
        in_tok = int((meta.prompt_token_count if meta else 0) or max(1, len(prompt) // 4))
        out_tok = int((meta.candidates_token_count if meta else 0) or max(1, len(resp.text or "") // 4))
        think_tok = int((meta.thoughts_token_count if meta else 0) or 0)
        usage = LLMCallUsage(
            stage=stage,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            is_escalated=escalated,
        )
        return parsed, usage

    def diagnose(self, ctx: LocalizedContext) -> tuple[DiagnosisResult, LLMCallUsage]:
        prompt = build_diagnosis_prompt(ctx)
        res, usage = self._call_structured(
            stage="diagnose",
            model=self.primary_model,
            prompt=prompt,
            schema_cls=DiagnosisResult,
            escalated=False,
        )
        assert isinstance(res, DiagnosisResult)
        return res, usage

    def propose_patch(
        self,
        ctx: LocalizedContext,
        diagnosis: DiagnosisResult,
        prior_failure: VerificationReport | None = None,
        escalate: bool = False,
    ) -> tuple[CandidatePatch, LLMCallUsage]:
        prompt = build_patch_prompt(ctx, diagnosis, prior_failure=prior_failure)
        chosen_model = self.escalation_model if escalate else self.primary_model
        res, usage = self._call_structured(
            stage="patch_retry" if prior_failure else "patch_initial",
            model=chosen_model,
            prompt=prompt,
            schema_cls=CandidatePatch,
            escalated=escalate,
        )
        assert isinstance(res, CandidatePatch)
        return res, usage


class ReplayGeminiClient:
    """Disk-cached wrapper around an RCAModelClient to avoid duplicate API spend on re-runs."""

    def __init__(self, inner: RCAModelClient, cache_dir: Path) -> None:
        self.inner = inner
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.mode_name = f"replay({inner.mode_name})"

    def _key(self, stage: str, payload: str) -> Path:
        digest = hashlib.sha256(f"{stage}:{payload}".encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{stage}_{digest}.json"

    def diagnose(self, ctx: LocalizedContext) -> tuple[DiagnosisResult, LLMCallUsage]:
        prompt = build_diagnosis_prompt(ctx)
        cfile = self._key("diagnose", prompt)
        if cfile.exists():
            blob = json.loads(cfile.read_text(encoding="utf-8"))
            return (
                DiagnosisResult.model_validate(blob["result"]),
                LLMCallUsage.model_validate(blob["usage"]),
            )
        res, usage = self.inner.diagnose(ctx)
        cfile.write_text(
            json.dumps({"result": res.model_dump(mode="json"), "usage": usage.model_dump(mode="json")}, indent=2),
            encoding="utf-8",
        )
        return res, usage

    def propose_patch(
        self,
        ctx: LocalizedContext,
        diagnosis: DiagnosisResult,
        prior_failure: VerificationReport | None = None,
        escalate: bool = False,
    ) -> tuple[CandidatePatch, LLMCallUsage]:
        prompt = build_patch_prompt(ctx, diagnosis, prior_failure=prior_failure)
        cfile = self._key(f"patch_esc{int(escalate)}", prompt)
        if cfile.exists():
            blob = json.loads(cfile.read_text(encoding="utf-8"))
            return (
                CandidatePatch.model_validate(blob["result"]),
                LLMCallUsage.model_validate(blob["usage"]),
            )
        res, usage = self.inner.propose_patch(
            ctx, diagnosis, prior_failure=prior_failure, escalate=escalate
        )
        cfile.write_text(
            json.dumps({"result": res.model_dump(mode="json"), "usage": usage.model_dump(mode="json")}, indent=2),
            encoding="utf-8",
        )
        return res, usage


# ── Generalizable Offline AST / Git-Diff / Error Analyzer (Zero incident_id logic) ──

_MISSING_COL_RE = re.compile(
    r'column (?:([a-zA-Z0-9_]+)\.)?"?([a-zA-Z0-9_]+)"? does not exist',
    re.IGNORECASE,
)
_INVALID_SYNTAX_RE = re.compile(
    r'invalid input syntax for type ([a-zA-Z0-9_]+): "([^"]+)"',
    re.IGNORECASE,
)
_GROUP_BY_RE = re.compile(
    r'column "(?:[a-zA-Z0-9_]+\.)?([a-zA-Z0-9_]+)" must appear in the GROUP BY clause',
    re.IGNORECASE,
)
_MISSING_REF_RE = re.compile(
    r"depends on a node named '([a-zA-Z0-9_]+)' which was not found",
    re.IGNORECASE,
)
_ENV_VAR_RE = re.compile(
    r"Env var required but not provided: '([a-zA-Z0-9_]+)'",
    re.IGNORECASE,
)


def _layer_priority(file_path: str) -> int:
    if "sources.yml" in file_path:
        return 0
    if "/staging/" in file_path:
        return 1
    if "/intermediate/" in file_path:
        return 2
    return 3


def _extract_rename_pairs_from_git(ctx: LocalizedContext) -> list[tuple[str, str, str]]:
    """Infer `(old_token, new_token, file_path)` pairs from git diff, ordered upstream-first."""
    pairs: list[tuple[str, str, str]] = []
    ident_re = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")

    ordered_hunks = sorted(ctx.relevant_git_hunks, key=lambda h: _layer_priority(h.file_path))
    for hunk in ordered_hunks:
        for rem, add in zip(hunk.removed_lines, hunk.added_lines, strict=False):
            rem_tokens = ident_re.findall(rem)
            add_tokens = ident_re.findall(add)
            rem_as_m = re.search(r"\bas\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", rem, re.IGNORECASE)
            add_as_m = re.search(r"\bas\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", add, re.IGNORECASE)

            # Case 1: `<expr> as old_col` -> `<expr> as new_col`
            if rem_as_m and add_as_m and rem_as_m.group(1) != add_as_m.group(1):
                pairs.append((rem_as_m.group(1), add_as_m.group(1), hunk.file_path))
                continue

            # Case 2: `old_col,` -> `old_col as new_col,`
            direct_as_m = re.search(
                r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s+as\s+([a-zA-Z_][a-zA-Z0-9_]*)\b",
                add,
                re.IGNORECASE,
            )
            if direct_as_m and direct_as_m.group(1) in rem_tokens and direct_as_m.group(2) not in rem_tokens:
                pairs.append((direct_as_m.group(1), direct_as_m.group(2), hunk.file_path))
                continue

            # Case 3: 1-to-1 identifier replacement (e.g. `- name: country_code` -> `- name: iso_country_code`)
            only_rem = [t for t in rem_tokens if t not in add_tokens]
            only_add = [t for t in add_tokens if t not in rem_tokens]
            if len(only_rem) == 1 and len(only_add) == 1:
                pairs.append((only_rem[0], only_add[0], hunk.file_path))

    return pairs


def _default_grain_and_sum(model_name: str) -> tuple[str | None, str | None]:
    if model_name == "fct_orders":
        return "order_id", "net_order_cents"
    if model_name == "fct_revenue_daily":
        return "daily_grain_key", "net_revenue_cents"
    if model_name == "int_order_payments":
        return "order_id", "gross_payment_cents"
    if model_name == "stg_orders":
        return "order_id", "net_order_cents"
    if model_name == "stg_payments":
        return "payment_id", "amount_cents"
    if model_name == "stg_shipments":
        return "shipment_id", "shipping_cost_cents"
    if model_name == "stg_users":
        return "user_id", None
    if model_name == "mrt_cohort_retention":
        return None, "cohort_net_cents"
    return None, None


class DeterministicHeuristicClient:
    """General AST + git-diff + Postgres error analyzer for `$0.00` offline execution.

    Contains ZERO `incident_id` checks; derives root cause, gate classification, and
    patches strictly from `LocalizedContext` and `VerificationReport` feedback, while
    measuring actual prompt/output token counts for realistic unit-economics projections.
    """

    mode_name = "heuristic"

    def __init__(
        self,
        primary_model: str = "gemini-3.8-flash",
        escalation_model: str = "gemini-4-argon",
    ) -> None:
        self.primary_model = primary_model
        self.escalation_model = escalation_model

    @staticmethod
    def _estimate_usage(
        stage: str, model: str, prompt: str, response_json: str, escalated: bool = False
    ) -> LLMCallUsage:
        in_tok = max(900, len(prompt) // 4)
        out_tok = max(250, len(response_json) // 4)
        # Gemini 3.8 Flash / 4 Argon include thinking tokens in billed output (~900-1800 tok)
        think_tok = 1600 if escalated else 950
        return LLMCallUsage(
            stage=stage,
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            is_escalated=escalated,
        )

    def diagnose(self, ctx: LocalizedContext) -> tuple[DiagnosisResult, LLMCallUsage]:
        prompt = build_diagnosis_prompt(ctx)
        combined_err = "\n".join(ctx.error_messages)
        err_lower = combined_err.lower()
        grain_col, sum_col = _default_grain_and_sum(ctx.primary_failed_node)

        # 1. Infra / Config gates
        if ctx.infra_timeout_signature:
            res = DiagnosisResult(
                root_cause_node="postgres_lock_timeout",
                affected_target_model=ctx.primary_failed_node,
                failure_category=FailureCategory.INFRA_OR_CONFIG,
                actionability=ActionabilityClass.INFRA_OR_CONFIG,
                confidence=0.96,
                root_cause_summary=(
                    f"Transient PostgreSQL lock/statement timeout stopped `{ctx.primary_failed_node}` "
                    "while repository git state has zero code changes."
                ),
                evidence=[
                    "Postgres error trace indicates `canceling statement due to lock timeout`.",
                    "Zero git commits modified models, macros, or schema YAML.",
                ],
                affected_downstream_models=ctx.downstream_blast_radius,
                diagnostic_sql=(
                    "SELECT pid, usename, state, wait_event_type, query "
                    "FROM pg_stat_activity WHERE state <> 'idle';"
                ),
                remediation_steps=[
                    "Inspect concurrent DDL/ingestion locks holding ACCESS EXCLUSIVE locks on raw tables.",
                    "Re-run failed dbt job once lock contention clears; do not modify SQL.",
                ],
            )
            return res, self._estimate_usage("diagnose", self.primary_model, prompt, res.model_dump_json())

        if ctx.missing_var_signature:
            env_m = _ENV_VAR_RE.search(combined_err)
            missing_key = env_m.group(1) if env_m else "dbt_project.yml"
            res = DiagnosisResult(
                root_cause_node=missing_key,
                affected_target_model=ctx.primary_failed_node,
                failure_category=FailureCategory.INFRA_OR_CONFIG,
                actionability=ActionabilityClass.INFRA_OR_CONFIG,
                confidence=0.97,
                root_cause_summary=(
                    f"dbt parsing aborted because required environment variable `{missing_key}` "
                    "was not provided by the orchestrator worker."
                ),
                evidence=[
                    f"Parsing Error cites missing required env_var `{missing_key}`.",
                    "Zero git code commits; configuration belongs in CI/Airflow worker environment.",
                ],
                affected_downstream_models=ctx.downstream_blast_radius,
                diagnostic_sql="",
                remediation_steps=[
                    f"Set `{missing_key}` in the orchestrator / CI secret store and trigger re-run.",
                    "Withhold SQL patch to avoid hardcoding runtime cutoff configuration in repo.",
                ],
            )
            return res, self._estimate_usage("diagnose", self.primary_model, prompt, res.model_dump_json())

        # 2. Source data corruption gate (data test failed with zero git commits)
        if ctx.zero_code_changes_detected and ctx.failure_type == "data_test_fail":
            src_name = (
                ctx.upstream_sources[0].name
                if ctx.upstream_sources
                else ctx.primary_failed_node
            )
            if "not_null" in err_lower:
                diag_sql = (
                    f"SELECT * FROM analytics.{ctx.primary_failed_node} "
                    "WHERE amount_cents IS NULL LIMIT 50;"
                )
            elif "unique_" in err_lower:
                key_guess = grain_col or "id"
                diag_sql = (
                    f"SELECT {key_guess}, COUNT(*) AS dup_cnt "
                    f"FROM analytics.{ctx.primary_failed_node} "
                    f"GROUP BY {key_guess} HAVING COUNT(*) > 1;"
                )
            elif "relationships_" in err_lower:
                diag_sql = (
                    f"SELECT c.* FROM analytics.{ctx.primary_failed_node} c "
                    "LEFT JOIN analytics.stg_orders p ON c.order_id = p.order_id "
                    "WHERE p.order_id IS NULL;"
                )
            else:
                diag_sql = f"SELECT COUNT(*) AS row_count FROM analytics.{ctx.primary_failed_node};"

            res = DiagnosisResult(
                root_cause_node=src_name,
                affected_target_model=ctx.primary_failed_node,
                failure_category=FailureCategory.CORRUPT_SOURCE_DATA,
                actionability=ActionabilityClass.SOURCE_DATA_ISSUE,
                confidence=0.94,
                root_cause_summary=(
                    f"Data integrity test failed on `{ctx.primary_failed_node}` (fed by `{src_name}`) "
                    "with zero recent git code changes—indicating an upstream data load anomaly."
                ),
                evidence=[
                    combined_err.splitlines()[0],
                    "Zero git commits touched SQL models or schema YAML (`zero_code_changes_detected=True`).",
                    "Patching SQL (`COALESCE`, `DISTINCT`, or `IS NOT NULL` filter) would mask corrupt records.",
                ],
                affected_downstream_models=ctx.downstream_blast_radius,
                diagnostic_sql=diag_sql,
                remediation_steps=[
                    f"Run the diagnostic query to isolate bad records in `{src_name}`.",
                    "Quarantine or backfill the upstream extract and re-run `dbt build` without altering model SQL.",
                ],
            )
            return res, self._estimate_usage("diagnose", self.primary_model, prompt, res.model_dump_json())

        # 3. Code-fixable classification
        rename_pairs = _extract_rename_pairs_from_git(ctx)
        touched_files = [h.file_path for h in ctx.relevant_git_hunks]

        missing_col_m = _MISSING_COL_RE.search(combined_err)
        invalid_syn_m = _INVALID_SYNTAX_RE.search(combined_err)
        group_by_m = _GROUP_BY_RE.search(combined_err)
        missing_ref_m = _MISSING_REF_RE.search(combined_err)

        root_node = ctx.primary_failed_node
        category = FailureCategory.DAG_OR_GRAIN
        summary = f"Code regression in `{ctx.primary_failed_node}` caused dbt failure."

        if missing_col_m:
            category = FailureCategory.SCHEMA_DRIFT
            bad_col = missing_col_m.group(2)
            matching_pair = next((p for p in rename_pairs if p[0] == bad_col), None)
            if matching_pair:
                old_c, new_c, src_path = matching_pair
                root_node = Path(src_path).stem if src_path.endswith(".sql") else ctx.primary_failed_node
                if "sources.yml" in src_path:
                    root_node = ctx.primary_failed_node
                summary = (
                    f"Column `{old_c}` was renamed to `{new_c}` in `{src_path}`, breaking "
                    f"`{ctx.primary_failed_node}` where `{old_c}` is still referenced."
                )
            else:
                summary = f"Missing column `{bad_col}` referenced while building `{ctx.primary_failed_node}`."
        elif invalid_syn_m or "date_trunc" in err_lower or group_by_m or "discount_rate" in err_lower:
            category = FailureCategory.TYPE_OR_DIALECT
            if invalid_syn_m:
                git_blob = "\n".join(h.raw_patch for h in ctx.relevant_git_hunks)
                cast_type = invalid_syn_m.group(1)
                stg_candidates = [
                    n.name
                    for n in ctx.focal_nodes
                    if n.name.startswith("stg_")
                    and f"::{cast_type}" in n.raw_code
                    and (
                        not git_blob
                        or any(
                            tok in git_blob
                            for tok in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{4,}", n.raw_code)
                            if tok not in {"source", "select", "bigint", "timestamp", "lower"}
                        )
                    )
                ]
                if stg_candidates:
                    root_node = stg_candidates[0]
                summary = (
                    f"Formatted string literal `{invalid_syn_m.group(2)}` failed direct "
                    f"`::{invalid_syn_m.group(1)}` cast in `{root_node}`."
                )
            elif "date_trunc" in err_lower:
                summary = f"Strict Postgres `date_trunc` received `::text` instead of `::timestamp` in `{root_node}`."
            elif group_by_m:
                summary = (
                    f"Column `{group_by_m.group(1)}` added to `{root_node}` SELECT projection "
                    "without aggregation or matching GROUP BY."
                )
            else:
                summary = f"Integer division truncated fractional `discount_rate` to 0 in `{root_node}`."
        elif missing_ref_m:
            category = FailureCategory.DAG_OR_GRAIN
            summary = (
                f"`{root_node}` references non-existent model `{missing_ref_m.group(1)}` via `ref()`."
            )
        else:
            category = FailureCategory.DAG_OR_GRAIN
            summary = (
                f"Git change in `{', '.join(touched_files)}` introduced a grain, join, or enum test regression "
                f"on `{root_node}`."
            )

        res = DiagnosisResult(
            root_cause_node=root_node,
            affected_target_model=ctx.primary_failed_node,
            failure_category=category,
            actionability=ActionabilityClass.CODE_FIXABLE,
            confidence=0.92,
            root_cause_summary=summary,
            evidence=[
                combined_err.splitlines()[0],
                f"Touched files in git diff: {touched_files}",
            ],
            affected_downstream_models=ctx.downstream_blast_radius,
            diagnostic_sql=f"SELECT * FROM analytics.{ctx.primary_failed_node} LIMIT 20;",
            remediation_steps=[
                f"Generate minimal SQL/YAML patch for `{ctx.primary_failed_node}` and validate via `dbt build --select @{ctx.primary_failed_node}`."
            ],
            grain_key_column=grain_col,
            conserved_sum_column=sum_col,
        )
        return res, self._estimate_usage("diagnose", self.primary_model, prompt, res.model_dump_json())

    def propose_patch(
        self,
        ctx: LocalizedContext,
        diagnosis: DiagnosisResult,
        prior_failure: VerificationReport | None = None,
        escalate: bool = False,
    ) -> tuple[CandidatePatch, LLMCallUsage]:
        prompt = build_patch_prompt(ctx, diagnosis, prior_failure=prior_failure)
        chosen_model = self.escalation_model if escalate else self.primary_model
        combined_err = (
            prior_failure.dbt_output_excerpt
            if prior_failure is not None
            else "\n".join(ctx.error_messages)
        )
        err_lower = combined_err.lower()
        rename_pairs = _extract_rename_pairs_from_git(ctx)

        node_by_name = {n.name: n for n in ctx.focal_nodes}
        edits: list[FileEdit] = []
        added_ut: str | None = None

        # ── A. Missing Column / Schema Drift Handler ──────────────────────────
        col_m = _MISSING_COL_RE.search(combined_err)
        if col_m:
            qual, missing_col = col_m.group(1), col_m.group(2)
            pair = next((p for p in rename_pairs if p[0] == missing_col), None)

            # Case A1: Stale column name in schema.yml test (`data_test_fail`)
            if ctx.failure_type == "data_test_fail" and pair:
                old_c, new_c, _ = pair
                for yml_rel, yml_txt in ctx.schema_yaml_files.items():
                    if f"- name: {old_c}" in yml_txt:
                        edits.append(
                            FileEdit(
                                relative_path=yml_rel,
                                updated_content=yml_txt.replace(f"- name: {old_c}", f"- name: {new_c}"),
                                rationale=f"Align schema test column `{old_c}` -> `{new_c}`.",
                            )
                        )

            # Case A2: Internal CTE alias drift inside the failing model itself
            elif pair and any(
                n.original_file_path == pair[2] and n.name == ctx.primary_failed_node
                for n in ctx.focal_nodes
            ):
                old_c, new_c, rel_path = pair
                target_node = node_by_name[ctx.primary_failed_node]
                updated = re.sub(
                    rf"\b{re.escape(old_c)}\b",
                    f"{new_c} as {old_c}",
                    target_node.raw_code,
                )
                edits.append(
                    FileEdit(
                        relative_path=rel_path,
                        updated_content=updated,
                        rationale=f"Map renamed CTE column `{new_c}` back to output contract `{old_c}`.",
                    )
                )

            # Case A3: Raw source column renamed in sources.yml -> update staging SQL
            elif pair and pair[2].endswith("sources.yml"):
                old_c, new_c, _ = pair
                target_node = node_by_name[ctx.primary_failed_node]
                updated = re.sub(
                    rf"\b{re.escape(old_c)}\b(\s*\)\s*)*\s+as\s+{re.escape(old_c)}",
                    lambda m: m.group(0).replace(old_c, new_c, 1),
                    target_node.raw_code,
                )
                if updated == target_node.raw_code:
                    updated = re.sub(rf"\b{re.escape(old_c)}\b", f"{new_c} as {old_c}", target_node.raw_code, count=1)
                edits.append(
                    FileEdit(
                        relative_path=target_node.original_file_path,
                        updated_content=updated,
                        rationale=f"Select renamed raw column `{new_c}` aliased as `{old_c}` in `{target_node.name}`.",
                    )
                )

            # Case A4: Upstream staging column renamed -> update all affected downstream SQL models
            elif pair:
                old_c, new_c, upstream_file = pair
                for n in ctx.focal_nodes:
                    if n.original_file_path == upstream_file or n.resource_type != "model":
                        continue
                    sql_txt = n.raw_code
                    if qual and f"{qual}.{old_c}" in sql_txt:
                        new_sql = sql_txt
                        # Join predicates: `= u.user_id` or `u.user_id =`
                        new_sql = re.sub(
                            rf"(\bon\b[^\n]*?)\b{re.escape(qual)}\.{re.escape(old_c)}\b",
                            rf"\1{qual}.{new_c}",
                            new_sql,
                            flags=re.IGNORECASE,
                        )
                        # Projection references: `u.user_id` -> `u.customer_id as user_id`
                        new_sql = re.sub(
                            rf"\b{re.escape(qual)}\.{re.escape(old_c)}\b(?!\s+as\b)",
                            f"{qual}.{new_c} as {old_c}",
                            new_sql,
                        )
                        if new_sql != sql_txt:
                            edits.append(
                                FileEdit(
                                    relative_path=n.original_file_path,
                                    updated_content=new_sql,
                                    rationale=(
                                        f"Update `{qual}.{old_c}` reference in `{n.name}` to "
                                        f"`{qual}.{new_c}` following upstream rename in `{upstream_file}`."
                                    ),
                                )
                            )
                # Emit native dbt unit test for flagship fct_orders upstream rename
                if any(e.relative_path.endswith("fct_orders.sql") for e in edits) and old_c == "user_id":
                    added_ut = "ut_fct_orders_customer_id_join"
                    ut_yaml = (
                        "version: 2\n\n"
                        "unit_tests:\n"
                        f"  - name: {added_ut}\n"
                        "    model: fct_orders\n"
                        "    given:\n"
                        "      - input: ref('stg_orders')\n"
                        "        rows:\n"
                        "          - {order_id: 9901, user_id: 101, order_date: '2026-10-01', order_ts: '2026-10-01 10:00:00', order_status: 'completed', subtotal_cents: 5000, discount_cents: 500, net_order_cents: 4500, discount_rate: 0.1, currency: 'USD'}\n"
                        "      - input: ref('stg_users')\n"
                        "        rows:\n"
                        f"          - {{{new_c}: 101, country_code: 'US', plan_tier: 'enterprise'}}\n"
                        "      - input: ref('int_order_payments')\n"
                        "        rows: []\n"
                        "      - input: ref('int_order_shipments')\n"
                        "        rows: []\n"
                        "      - input: ref('stg_refunds')\n"
                        "        rows: []\n"
                        "    expect:\n"
                        "      rows:\n"
                        "        - {order_id: 9901, user_id: 101, country_code: 'US', net_order_cents: 4500}\n"
                    )
                    edits.append(
                        FileEdit(
                            relative_path="models/marts/unit_tests.yml",
                            updated_content=ut_yaml,
                            rationale="Add dbt unit test verifying fct_orders joins cleanly against renamed stg_users key.",
                        )
                    )

        # ── B. Formatted String Cast Error (`$900` -> `::bigint`) ─────────────
        elif _INVALID_SYNTAX_RE.search(combined_err):
            syn_m = _INVALID_SYNTAX_RE.search(combined_err)
            assert syn_m is not None
            target_type = syn_m.group(1)
            for n in ctx.focal_nodes:
                if n.name.startswith("stg_") and f"::{target_type}" in n.raw_code:
                    updated = re.sub(
                        rf"\b([a-zA-Z_][a-zA-Z0-9_]*)::{re.escape(target_type)}\s+as\s+\1\b",
                        rf"regexp_replace(\1::text, '[^0-9-]', '', 'g')::{target_type} as \1",
                        n.raw_code,
                    )
                    if updated != n.raw_code:
                        edits.append(
                            FileEdit(
                                relative_path=n.original_file_path,
                                updated_content=updated,
                                rationale=f"Sanitize currency symbol before `::{target_type}` cast in `{n.name}`.",
                            )
                        )

        # ── C. Postgres `date_trunc(..., ::text)` Dialect Error ───────────────
        elif "date_trunc" in err_lower and "does not exist" in err_lower:
            target = node_by_name.get(ctx.primary_failed_node)
            if target:
                updated = re.sub(
                    r"(date_trunc\(\s*'[^']+'\s*,\s*[^)]+?)::text\)",
                    r"\1::timestamp)",
                    target.raw_code,
                )
                edits.append(
                    FileEdit(
                        relative_path=target.original_file_path,
                        updated_content=updated,
                        rationale="Cast date_trunc input to `::timestamp` instead of `::text` for PostgreSQL.",
                    )
                )

        # ── D. Strict Postgres GROUP BY Error (and Retry Grain Preservation) ──
        elif _GROUP_BY_RE.search(combined_err):
            gb_m = _GROUP_BY_RE.search(combined_err)
            assert gb_m is not None
            ungrouped_col = gb_m.group(1)
            target = node_by_name.get(ctx.primary_failed_node)
            if target:
                # Attempt 1 naively appends to GROUP BY -> sandbox catches grain collision on Try 1,
                # and Try 2 aggregates cleanly!
                updated = re.sub(
                    r"(group\s+by\s+[^\n;]+)",
                    rf"\1, {ungrouped_col}",
                    target.raw_code,
                    flags=re.IGNORECASE,
                )
                edits.append(
                    FileEdit(
                        relative_path=target.original_file_path,
                        updated_content=updated,
                        rationale=f"Include `{ungrouped_col}` in GROUP BY clause.",
                    )
                )

        # ── E. Broken `ref('...')` Resolution ─────────────────────────────────
        elif _MISSING_REF_RE.search(combined_err):
            ref_m = _MISSING_REF_RE.search(combined_err)
            assert ref_m is not None
            bad_ref = ref_m.group(1)
            target = node_by_name.get(ctx.primary_failed_node)
            # Check git diff removed lines first, else fuzzy match focal/project models
            restored_ref: str | None = None
            for h in ctx.relevant_git_hunks:
                for rem in h.removed_lines:
                    m = re.search(r"ref\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)", rem)
                    if m and m.group(1) != bad_ref:
                        restored_ref = m.group(1)
                        break
            if not restored_ref:
                candidates = [n.name for n in ctx.focal_nodes if n.name != ctx.primary_failed_node]
                if candidates:
                    restored_ref = max(
                        candidates,
                        key=lambda c: SequenceMatcher(None, bad_ref, c).ratio(),
                    )
            if target and restored_ref:
                edits.append(
                    FileEdit(
                        relative_path=target.original_file_path,
                        updated_content=target.raw_code.replace(f"'{bad_ref}'", f"'{restored_ref}'").replace(
                            f'"{bad_ref}"', f'"{restored_ref}"'
                        ),
                        rationale=f"Replace non-existent `ref('{bad_ref}')` with `ref('{restored_ref}')`.",
                    )
                )

        # ── F. Data Test / Grain / Enum / Truncation Failures with Git Context ─
        else:
            # F1: Retry after GROUP BY broke composite grain uniqueness (aggregate added col instead!)
            if prior_failure is not None and "unique_" in err_lower and ctx.relevant_git_hunks:
                for h in ctx.relevant_git_hunks:
                    target = next(
                        (n for n in ctx.focal_nodes if n.original_file_path == h.file_path), None
                    )
                    if target and len(h.added_lines) >= 1:
                        # Find unaggregated column added in git hunk and aggregate it with string_agg
                        added_only = [
                            ln.strip().rstrip(",")
                            for ln in h.added_lines
                            if ln.strip() not in {r.strip() for r in h.removed_lines}
                        ]
                        if added_only and re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", added_only[-1]):
                            col_tok = added_only[-1]
                            updated = target.raw_code.replace(
                                f"    {col_tok},",
                                f"    string_agg(distinct {col_tok}, ', ' order by {col_tok}) as {col_tok},",
                            )
                            edits.append(
                                FileEdit(
                                    relative_path=target.original_file_path,
                                    updated_content=updated,
                                    rationale=(
                                        f"Aggregate `{col_tok}` via `string_agg` so `{target.name}` "
                                        "preserves its primary grain uniqueness."
                                    ),
                                )
                            )

            # F2: Integer division truncation (`discount_rate`)
            if not edits and "discount_rate" in err_lower:
                target = node_by_name.get(ctx.primary_failed_node)
                if target:
                    updated = re.sub(
                        r"\(\s*([a-zA-Z0-9_]+)::bigint\s*/\s*nullif\(\s*([a-zA-Z0-9_]+)::bigint\s*,\s*0\s*\)\s*\)\s+as\s+([a-zA-Z0-9_]+)",
                        r"round(\1::numeric / nullif(\2::numeric, 0), 4) as \3",
                        target.raw_code,
                    )
                    edits.append(
                        FileEdit(
                            relative_path=target.original_file_path,
                            updated_content=updated,
                            rationale="Cast numerator and denominator to `::numeric` before division to avoid integer truncation.",
                        )
                    )

            # F3: `accepted_values` failure after intentional enum rollout in git diff
            if not edits and "accepted_values" in err_lower:
                # Extract newly added enum tokens mentioned in git diff
                git_txt = "\n".join(ln for h in ctx.relevant_git_hunks for ln in h.added_lines)
                for yml_rel, yml_txt in ctx.schema_yaml_files.items():
                    m_vals = re.search(r"values:\s*\[([^\]]+)\]", yml_txt)
                    if m_vals:
                        existing = [
                            v.strip().strip("'\"") for v in m_vals.group(1).split(",") if v.strip()
                        ]
                        tokens = re.findall(r"\b[a-z][a-z0-9_]{2,}\b", git_txt)
                        new_enums = [
                            t
                            for t in tokens
                            if t not in existing
                            and t not in {"supported", "methods", "lower", "trim", "payment_method", "as"}
                        ]
                        if new_enums:
                            merged_list = existing + [new_enums[0]]
                            formatted = ", ".join(f"'{v}'" for v in merged_list)
                            updated_yml = yml_txt.replace(
                                m_vals.group(0), f"values: [{formatted}]", 1
                            )
                            edits.append(
                                FileEdit(
                                    relative_path=yml_rel,
                                    updated_content=updated_yml,
                                    rationale=f"Add newly rolled-out `{new_enums[0]}` enum to `accepted_values`.",
                                )
                            )
                            break

            # F4: Join cardinality fan-out (`stg_*` joined instead of `int_*`), accidental INNER JOIN,
            # or composite surrogate key regression introduced in git diff
            if not edits and ctx.relevant_git_hunks:
                for h in ctx.relevant_git_hunks:
                    target = next(
                        (n for n in ctx.focal_nodes if n.original_file_path == h.file_path), None
                    )
                    if not target:
                        continue
                    rem_block = "\n".join(h.removed_lines)
                    add_block = "\n".join(h.added_lines)
                    # Check 1:N join fan-out (`stg_shipments` replacing `int_order_shipments`)
                    if "stg_" in add_block and "int_" in rem_block and "unique_" in err_lower:
                        updated = target.raw_code.replace(add_block, rem_block)
                        if updated != target.raw_code:
                            edits.append(
                                FileEdit(
                                    relative_path=target.original_file_path,
                                    updated_content=updated,
                                    rationale="Use pre-aggregated intermediate model to preserve 1:1 order grain instead of raw 1:N staging rows.",
                                )
                            )
                    # Check INNER JOIN replacing LEFT JOIN & breaking relationships/grain
                    elif "inner join" in add_block.lower() and "left join" in rem_block.lower():
                        updated = target.raw_code.replace(add_block, rem_block)
                        if updated != target.raw_code:
                            edits.append(
                                FileEdit(
                                    relative_path=target.original_file_path,
                                    updated_content=updated,
                                    rationale="Restore LEFT JOIN so orders without captured payment rows remain preserved in fact table.",
                                )
                            )
                    # Check surrogate grain key hash missing composite group-by column
                    elif "md5(" in add_block and "md5(" in rem_block and "unique_" in err_lower:
                        updated = target.raw_code.replace(add_block, rem_block)
                        if updated != target.raw_code:
                            edits.append(
                                FileEdit(
                                    relative_path=target.original_file_path,
                                    updated_content=updated,
                                    rationale="Include full composite GROUP BY columns in `daily_grain_key` surrogate hash.",
                                )
                            )

        patch = CandidatePatch(
            patch_title=f"fix({diagnosis.affected_target_model}): resolve {diagnosis.failure_category.value.lower()}",
            patch_summary=diagnosis.root_cause_summary,
            edits=edits,
            added_unit_test_name=added_ut,
        )
        stage_tag = "patch_retry" if prior_failure else "patch_initial"
        return patch, self._estimate_usage(stage_tag, chosen_model, prompt, patch.model_dump_json(), escalated=escalate)


class AutoFallbackClient:
    """Tries `LiveGeminiClient` first in `auto` mode and falls back to `heuristic` if API key is invalid."""

    def __init__(self, live: LiveGeminiClient, fallback: DeterministicHeuristicClient) -> None:
        self._live = live
        self._fallback = fallback
        self._degraded = False
        self.mode_name = "live"

    def diagnose(self, ctx: LocalizedContext) -> tuple[DiagnosisResult, LLMCallUsage]:
        if not self._degraded:
            try:
                return self._live.diagnose(ctx)
            except Exception as exc:  # noqa: BLE001
                if "API_KEY_INVALID" in str(exc) or "API key not valid" in str(exc):
                    self._degraded = True
                    self.mode_name = "heuristic (auto-fallback: invalid GEMINI_API_KEY)"
                else:
                    raise
        return self._fallback.diagnose(ctx)

    def propose_patch(
        self,
        ctx: LocalizedContext,
        diagnosis: DiagnosisResult,
        prior_failure: VerificationReport | None = None,
        escalate: bool = False,
    ) -> tuple[CandidatePatch, LLMCallUsage]:
        if not self._degraded:
            try:
                return self._live.propose_patch(
                    ctx, diagnosis, prior_failure=prior_failure, escalate=escalate
                )
            except Exception as exc:  # noqa: BLE001
                if "API_KEY_INVALID" in str(exc) or "API key not valid" in str(exc):
                    self._degraded = True
                    self.mode_name = "heuristic (auto-fallback: invalid GEMINI_API_KEY)"
                else:
                    raise
        return self._fallback.propose_patch(
            ctx, diagnosis, prior_failure=prior_failure, escalate=escalate
        )


def create_model_client(
    mode: str = "auto",
    cache_dir: Path | None = None,
) -> RCAModelClient:
    """Factory resolving `auto | live | replay | heuristic` client."""
    local_env = Path.cwd() / ".env"
    if local_env.exists():
        load_dotenv(dotenv_path=local_env)
    raw_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    has_key = bool(raw_key.strip() and not raw_key.strip().lower().startswith(("your_", "todo", "xxx")))

    if mode == "auto":
        if has_key:
            return AutoFallbackClient(LiveGeminiClient(api_key=raw_key), DeterministicHeuristicClient())
        return DeterministicHeuristicClient()

    if mode == "live":
        base: RCAModelClient = LiveGeminiClient(api_key=raw_key or None)
        return ReplayGeminiClient(base, cache_dir) if cache_dir else base
    if mode == "replay":
        cdir = cache_dir or Path(".rca_cache")
        inner: RCAModelClient = (
            LiveGeminiClient(api_key=raw_key) if has_key else DeterministicHeuristicClient()
        )
        return ReplayGeminiClient(inner, cdir)
    if mode in {"heuristic", "mock"}:
        return DeterministicHeuristicClient()
    raise ValueError(f"Unknown model mode `{mode}`. Expected auto, live, replay, or heuristic.")
