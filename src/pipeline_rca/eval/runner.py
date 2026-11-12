"""Batch evaluation runner executing the 20-incident suite on a shared Postgres session."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from pipeline_rca.contracts import EvalScorecard, IncidentEvalRow, PricingTier
from pipeline_rca.controller import PipelineRCAController
from pipeline_rca.eval.scorer import (
    build_scorecard,
    load_ground_truth,
    render_scorecard_markdown,
    score_single_outcome,
)
from pipeline_rca.llm.client import create_model_client
from pipeline_rca.sandbox.docker_pg import PostgresSandboxManager


def run_benchmark_suite(
    suite_dir: Path,
    runs_root: Path = Path("runs"),
    mode: str = "auto",
    sandbox_backend: str = "auto",
    pricing_tier: PricingTier = PricingTier.STD_2026,
    on_progress: Callable[[IncidentEvalRow, int, int], None] | None = None,
) -> EvalScorecard:
    """Run all frozen benchmark incidents in `suite_dir` and persist scorecard files."""
    incident_dirs = sorted(
        d for d in suite_dir.iterdir() if d.is_dir() and (d / "ground_truth.yaml").exists()
    )
    if not incident_dirs:
        raise FileNotFoundError(
            f"No incident bundles with ground_truth.yaml found in {suite_dir}"
        )

    client = create_model_client(mode=mode)
    controller = PipelineRCAController(
        model_client=client,
        pricing_tier=pricing_tier,
        sandbox_backend=sandbox_backend,
    )

    rows: list[IncidentEvalRow] = []
    with PostgresSandboxManager(backend=sandbox_backend) as shared_mgr:
        cfg = shared_mgr.start()
        backend_label = f"{cfg.backend_kind} (PG {cfg.server_version})"

        for idx, inc_dir in enumerate(incident_dirs, start=1):
            spec = load_ground_truth(inc_dir)
            outcome = controller.investigate(
                bundle_dir=inc_dir,
                runs_root=runs_root,
                shared_sandbox=shared_mgr,
            )
            row = score_single_outcome(spec, outcome)
            rows.append(row)
            if on_progress is not None:
                on_progress(row, idx, len(incident_dirs))

    card = build_scorecard(rows, mode=client.mode_name, sandbox_backend=backend_label)
    runs_root.mkdir(parents=True, exist_ok=True)
    (runs_root / "eval_scorecard.json").write_text(
        card.model_dump_json(indent=2), encoding="utf-8"
    )
    (runs_root / "eval_scorecard.md").write_text(
        render_scorecard_markdown(card), encoding="utf-8"
    )
    return card
