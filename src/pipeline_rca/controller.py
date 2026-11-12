"""Single bounded 5-stage pipeline RCA & validated patch controller."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import time

from pipeline_rca.contracts import (
    ActionabilityClass,
    CandidatePatch,
    CostLedger,
    PricingTier,
    RunOutcome,
    VerificationReport,
)
from pipeline_rca.deliver.git_pr import open_github_draft_pr
from pipeline_rca.deliver.reporter import compute_unified_patch, write_run_artifacts
from pipeline_rca.ingest.bundle_loader import load_incident_bundle
from pipeline_rca.llm.client import RCAModelClient
from pipeline_rca.localize.dag_pruner import localize_incident
from pipeline_rca.sandbox.docker_pg import PostgresSandboxManager
from pipeline_rca.sandbox.invariants import verify_candidate_patch


class PipelineRCAController:
    """Bounded deterministic controller orchestrating Stages 1 through 5."""

    def __init__(
        self,
        model_client: RCAModelClient,
        max_patch_attempts: int = 2,
        budget_limit_usd: float = 0.25,
        escalate_on_retry: bool = True,
        pricing_tier: PricingTier = PricingTier.STD_2026,
        sandbox_backend: str = "auto",
    ) -> None:
        self.model_client = model_client
        self.max_patch_attempts = max_patch_attempts
        self.budget_limit_usd = budget_limit_usd
        self.escalate_on_retry = escalate_on_retry
        self.pricing_tier = pricing_tier
        self.sandbox_backend = sandbox_backend

    def investigate(
        self,
        bundle_dir: Path,
        runs_root: Path = Path("runs"),
        shared_sandbox: PostgresSandboxManager | None = None,
        open_pr_repo: Path | None = None,
    ) -> RunOutcome:
        """Execute Stages 1-5 on `bundle_dir` with strict triage gating and sandbox validation."""
        t0 = time.monotonic()
        ledger = CostLedger(budget_limit_usd=self.budget_limit_usd)

        # Stage 1: Offline Bundle Ingest (0 LLM tokens)
        bundle = load_incident_bundle(bundle_dir)

        # Stage 2: Deterministic DAG + SQLGlot AST Localization (0 LLM tokens)
        localized = localize_incident(bundle)

        # Stage 3: Root-Cause Analysis & Actionability Gate (1 LLM call)
        diagnosis, diag_usage = self.model_client.diagnose(localized)
        ledger.calls.append(diag_usage)

        verification_attempts: list[VerificationReport] = []
        validated_patch: CandidatePatch | None = None
        unified_diff = ""
        pr_emitted = False
        active_backend_label = "not-invoked"

        # Stage 4: Disposable Postgres Sandbox Patch & Verification Loop (ONLY if CODE_FIXABLE)
        if diagnosis.actionability == ActionabilityClass.CODE_FIXABLE:
            mgr_ctx = (
                nullcontext(shared_sandbox)
                if shared_sandbox is not None
                else PostgresSandboxManager(backend=self.sandbox_backend)
            )
            with mgr_ctx as mgr:
                cfg = mgr.start()
                active_backend_label = f"{cfg.backend_kind} (PG {cfg.server_version})"
                prior_failure: VerificationReport | None = None

                for attempt in range(1, self.max_patch_attempts + 1):
                    if not ledger.can_spend(self.pricing_tier):
                        break

                    escalate = bool(attempt > 1 and self.escalate_on_retry)
                    candidate, patch_usage = self.model_client.propose_patch(
                        localized,
                        diagnosis,
                        prior_failure=prior_failure,
                        escalate=escalate,
                    )
                    ledger.calls.append(patch_usage)

                    if not candidate.edits:
                        v_rep = VerificationReport(
                            attempt=attempt,
                            model_used=patch_usage.model,
                            passed=False,
                            dbt_command="(no edits emitted)",
                            dbt_exit_code=1,
                            dbt_output_excerpt="CandidatePatch contained 0 file edits.",
                        )
                        verification_attempts.append(v_rep)
                        prior_failure = v_rep
                        continue

                    v_rep = verify_candidate_patch(
                        sandbox_mgr=mgr,
                        bundle=bundle,
                        diagnosis=diagnosis,
                        patch=candidate,
                        attempt=attempt,
                        model_used=patch_usage.model,
                    )
                    verification_attempts.append(v_rep)

                    if v_rep.passed:
                        validated_patch = candidate
                        unified_diff = compute_unified_patch(bundle.project_dir, candidate)
                        pr_emitted = bool(unified_diff.strip())
                        break

                    prior_failure = v_rep

        # Stage 5: Emit Evidence Report & Gated Patch / Optional GitHub Draft PR
        outcome = RunOutcome(
            incident_id=bundle.incident_id,
            localized=localized,
            diagnosis=diagnosis,
            verification_attempts=verification_attempts,
            validated_patch=validated_patch,
            unified_diff=unified_diff,
            pr_emitted=pr_emitted,
            ledger=ledger,
            sandbox_backend=active_backend_label,
            total_elapsed_seconds=round(time.monotonic() - t0, 3),
        )
        write_run_artifacts(outcome, runs_root=runs_root)

        if open_pr_repo is not None and outcome.pr_emitted:
            outcome.pr_url = open_github_draft_pr(outcome, target_repo_dir=open_pr_repo)
            write_run_artifacts(outcome, runs_root=runs_root)

        return outcome
