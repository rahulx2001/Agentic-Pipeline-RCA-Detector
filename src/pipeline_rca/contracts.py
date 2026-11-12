"""Typed stage contracts, pricing tables, and evaluation schemas."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ActionabilityClass(StrEnum):
    """Pre-patch triage gate classification."""

    CODE_FIXABLE = "CODE_FIXABLE"
    SOURCE_DATA_ISSUE = "SOURCE_DATA_ISSUE"
    INFRA_OR_CONFIG = "INFRA_OR_CONFIG"


class FailureCategory(StrEnum):
    """Normalized pipeline failure taxonomy."""

    SCHEMA_DRIFT = "SCHEMA_DRIFT"
    TYPE_OR_DIALECT = "TYPE_OR_DIALECT"
    DAG_OR_GRAIN = "DAG_OR_GRAIN"
    CORRUPT_SOURCE_DATA = "CORRUPT_SOURCE_DATA"
    INFRA_OR_CONFIG = "INFRA_OR_CONFIG"


class PricingTier(StrEnum):
    """Verified Gemini API token pricing schedules (USD per 1M tokens)."""

    STD_2026 = "2026_std"  # Thru Dec 31, 2026 (Argon thru Nov 30, 2026)
    STD_2027 = "2027_std"  # Jan 1, 2027+ standard rates
    FLEX_2026 = "2026_flex"  # Batch/Flex 50% discount in 2026
    FLEX_2027 = "2027_flex"  # Batch/Flex 50% discount in 2027
    FLASH_LITE = "flash_lite"  # Gemini 3.5 Flash-Lite standard


# Rates in USD per 1,000,000 tokens: (flash_in, flash_out, argon_in, argon_out)
PRICING_RATES_PER_1M: dict[PricingTier, tuple[float, float, float, float]] = {
    PricingTier.STD_2026: (0.75, 3.75, 2.00, 10.00),
    PricingTier.STD_2027: (1.50, 7.50, 4.00, 20.00),
    PricingTier.FLEX_2026: (0.375, 1.875, 1.00, 5.00),
    PricingTier.FLEX_2027: (0.75, 3.75, 2.00, 10.00),
    PricingTier.FLASH_LITE: (0.30, 2.50, 2.00, 10.00),
}


class FailedResultEntry(BaseModel):
    """Single failed or errored node from dbt run_results.json."""

    unique_id: str
    node_name: str
    resource_type: str  # "model" | "test" | "seed" | "snapshot"
    status: str  # "error" | "fail"
    message: str
    compiled_code: str | None = None
    failures: int | None = None


class GitCommitHunk(BaseModel):
    """Parsed git diff entry from git_diff.patch."""

    file_path: str
    added_lines: list[str] = Field(default_factory=list)
    removed_lines: list[str] = Field(default_factory=list)
    raw_patch: str = ""


class NodeSummary(BaseModel):
    """Pruned dbt DAG node representation."""

    unique_id: str
    name: str
    resource_type: str
    original_file_path: str
    raw_code: str = ""
    compiled_code: str = ""
    depends_on: list[str] = Field(default_factory=list)
    catalog_columns: dict[str, str] = Field(default_factory=dict)
    schema_tests: list[str] = Field(default_factory=list)


class IncidentBundle(BaseModel):
    """Validated Stage 1 offline dbt failure bundle."""

    incident_id: str
    bundle_dir: Path
    project_dir: Path
    artifacts_dir: Path
    seeds_dir: Path | None = None
    failed_results: list[FailedResultEntry]
    nodes: dict[str, NodeSummary]
    sources: dict[str, NodeSummary] = Field(default_factory=dict)
    parent_map: dict[str, list[str]] = Field(default_factory=dict)
    child_map: dict[str, list[str]] = Field(default_factory=dict)
    git_hunks: list[GitCommitHunk] = Field(default_factory=list)
    raw_git_diff: str = ""
    dbt_log_excerpt: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ColumnLineageSignal(BaseModel):
    """Deterministic SQLGlot AST inspection signal."""

    node_name: str
    referenced_columns: list[str] = Field(default_factory=list)
    missing_from_parents: list[str] = Field(default_factory=list)
    renamed_candidates: list[str] = Field(default_factory=list)
    has_unaggregated_multi_join: bool = False
    parse_error: str | None = None


class LocalizedContext(BaseModel):
    """Stage 2 deterministic DAG + AST localization payload."""

    incident_id: str
    primary_failed_node: str
    primary_failed_unique_id: str
    failure_type: str  # "model_error" | "data_test_fail" | "runtime_config"
    error_messages: list[str]
    focal_nodes: list[NodeSummary]
    upstream_sources: list[NodeSummary] = Field(default_factory=list)
    downstream_blast_radius: list[str] = Field(default_factory=list)
    relevant_git_hunks: list[GitCommitHunk] = Field(default_factory=list)
    schema_yaml_files: dict[str, str] = Field(default_factory=dict)
    ast_signals: list[ColumnLineageSignal] = Field(default_factory=list)
    zero_code_changes_detected: bool = False
    infra_timeout_signature: bool = False
    missing_var_signature: bool = False
    estimated_prompt_tokens: int = 0


class DiagnosisResult(BaseModel):
    """Stage 3 structured RCA & Actionability Gate decision."""

    root_cause_node: str = Field(
        description="Name of the model, source, or config item responsible for the failure"
    )
    affected_target_model: str = Field(
        description="Name of the dbt model that failed or failed its test"
    )
    failure_category: FailureCategory
    actionability: ActionabilityClass
    confidence: float = Field(ge=0.0, le=1.0)
    root_cause_summary: str
    evidence: list[str] = Field(default_factory=list)
    affected_downstream_models: list[str] = Field(default_factory=list)
    diagnostic_sql: str = Field(
        default="",
        description="Read-only SQL query to inspect or confirm the anomalous rows/schema",
    )
    remediation_steps: list[str] = Field(default_factory=list)
    grain_key_column: str | None = Field(
        default=None,
        description="Primary entity key column whose uniqueness/grain must hold (e.g. order_id)",
    )
    conserved_sum_column: str | None = Field(
        default=None,
        description="Numeric measure column whose total sum must be conserved if applicable",
    )


class FileEdit(BaseModel):
    """Complete replacement for a repo-relative file inside the dbt project."""

    relative_path: str
    updated_content: str
    rationale: str


class CandidatePatch(BaseModel):
    """Proposed dbt SQL / YAML edits produced for CODE_FIXABLE incidents."""

    patch_title: str
    patch_summary: str
    edits: list[FileEdit]
    added_unit_test_name: str | None = None


class InvariantViolation(BaseModel):
    """Deterministic anti-cheat guardrail violation."""

    rule_id: str  # "DBT_BUILD_FAILED" | "TEST_TAMPERING" | "AST_SHORTCUT" | "GRAIN_OR_SUM_DRIFT"
    file_path: str | None = None
    detail: str


class VerificationReport(BaseModel):
    """Stage 4 disposable Postgres sandbox verification outcome."""

    attempt: int
    model_used: str
    passed: bool
    dbt_command: str
    dbt_exit_code: int
    dbt_output_excerpt: str
    invariant_violations: list[InvariantViolation] = Field(default_factory=list)
    target_row_count: int | None = None
    expected_grain_count: int | None = None
    target_measure_sum: float | None = None
    reference_measure_sum: float | None = None
    elapsed_seconds: float = 0.0


class LLMCallUsage(BaseModel):
    """Token and thinking-token accounting for a single LLM call."""

    stage: str
    model: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int = 0
    is_escalated: bool = False

    @property
    def billed_output_tokens(self) -> int:
        # Gemini API bills output + thinking tokens at the output rate.
        return self.output_tokens + self.thinking_tokens

    def cost_usd(self, tier: PricingTier = PricingTier.STD_2026) -> float:
        flash_in, flash_out, argon_in, argon_out = PRICING_RATES_PER_1M[tier]
        if self.is_escalated or "argon" in self.model or "carbon" in self.model:
            in_rate, out_rate = argon_in, argon_out
        else:
            in_rate, out_rate = flash_in, flash_out
        return (self.input_tokens / 1_000_000.0) * in_rate + (
            self.billed_output_tokens / 1_000_000.0
        ) * out_rate


class CostLedger(BaseModel):
    """Per-incident token and USD budget tracker."""

    budget_limit_usd: float = 0.25
    calls: list[LLMCallUsage] = Field(default_factory=list)

    @property
    def total_input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def total_output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    @property
    def total_thinking_tokens(self) -> int:
        return sum(c.thinking_tokens for c in self.calls)

    def total_cost_usd(self, tier: PricingTier = PricingTier.STD_2026) -> float:
        return sum(c.cost_usd(tier) for c in self.calls)

    def can_spend(self, tier: PricingTier = PricingTier.STD_2026) -> bool:
        return self.total_cost_usd(tier) < self.budget_limit_usd


class RunOutcome(BaseModel):
    """Complete Stage 5 run output written to runs/<incident_id>/."""

    incident_id: str
    localized: LocalizedContext
    diagnosis: DiagnosisResult
    verification_attempts: list[VerificationReport] = Field(default_factory=list)
    validated_patch: CandidatePatch | None = None
    unified_diff: str = ""
    pr_emitted: bool = False
    pr_url: str | None = None
    output_dir: Path | None = None
    ledger: CostLedger = Field(default_factory=CostLedger)
    sandbox_backend: str = ""
    total_elapsed_seconds: float = 0.0


class GroundTruthSpec(BaseModel):
    """Frozen benchmark ground-truth expectation for one incident."""

    incident_id: str
    title: str
    category: FailureCategory
    expected_actionability: ActionabilityClass
    expected_root_cause_nodes: list[str]
    target_model: str
    expect_patch: bool
    grain_key_column: str | None = None
    expected_grain_rows: int | None = None
    conserved_sum_column: str | None = None
    expected_measure_sum: float | None = None
    notes: str = ""


class IncidentEvalRow(BaseModel):
    """Per-incident evaluation score entry."""

    incident_id: str
    category: FailureCategory
    expected_actionability: ActionabilityClass
    predicted_actionability: ActionabilityClass
    expected_root_nodes: list[str]
    predicted_root_node: str
    root_cause_match: bool
    actionability_match: bool
    expect_patch: bool
    pr_emitted: bool
    sandbox_passed: bool
    harmful_fix_emitted: bool
    correctly_resolved: bool
    attempts_used: int
    cost_usd_2026_std: float
    cost_usd_2027_std: float
    cost_usd_2026_flex: float
    elapsed_seconds: float


class EvalScorecard(BaseModel):
    """Aggregate 20-incident benchmark scorecard."""

    mode: str
    sandbox_backend: str
    total_incidents: int
    fixable_incidents: int
    nopr_trap_incidents: int
    root_cause_accuracy: float
    actionability_gate_accuracy: float
    validated_patch_precision: float
    validated_patch_recall: float
    harmful_fix_count: int
    harmful_fix_rate: float
    correctly_resolved_count: int
    overall_resolution_rate: float
    total_cost_2026_std: float
    total_cost_2027_std: float
    total_cost_2026_flex: float
    cost_per_correct_2026_std: float | None
    cost_per_correct_2027_std: float | None
    cost_per_correct_2026_flex: float | None
    estimated_incidents_per_100_usd_2026_std: int
    estimated_incidents_per_100_usd_2027_std: int
    avg_elapsed_seconds: float
    rows: list[IncidentEvalRow]
