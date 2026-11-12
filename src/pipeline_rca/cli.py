"""Typer CLI entrypoints: `rca sandbox-check`, `rca demo`, `rca investigate`, and `rca eval`."""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Annotated

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
import typer

from pipeline_rca.contracts import PricingTier
from pipeline_rca.controller import PipelineRCAController
from pipeline_rca.eval.runner import run_benchmark_suite
from pipeline_rca.llm.client import create_model_client
from pipeline_rca.sandbox.docker_pg import PostgresSandboxManager, discover_docker_host

app = typer.Typer(
    name="rca",
    help="Bounded dbt pipeline failure RCA & validated Postgres sandbox patch controller.",
    no_args_is_help=True,
)
console = Console()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@app.command("sandbox-check")
def sandbox_check(
    backend: Annotated[
        str,
        typer.Option("--backend", help="Sandbox backend: auto | docker | local"),
    ] = "auto",
) -> None:
    """Verify Python 3.12 runtime, Docker/Colima socket discovery, and ~15 ms ephemeral DB creation."""
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    docker_sock = discover_docker_host() or "(not running — local ephemeral Postgres active)"

    t0 = time.monotonic()
    with PostgresSandboxManager(backend=backend) as mgr:
        cfg = mgr.start()
        boot_s = time.monotonic() - t0
        t1 = time.monotonic()
        with mgr.ephemeral_database("healthcheck") as db:
            db_ms = (time.monotonic() - t1) * 1000.0
            db.execute("CREATE TABLE probe (id int primary key); INSERT INTO probe VALUES (1);")
            ok_val = db.query_scalar("SELECT id FROM probe;")

    tbl = Table(title="Pipeline RCA Sandbox Preflight")
    tbl.add_column("Check", style="bold")
    tbl.add_column("Value")
    tbl.add_row("Python Runtime", py_ver)
    tbl.add_row("Docker / Colima Socket", docker_sock)
    tbl.add_row("Active Sandbox Backend", f"{cfg.backend_kind} (PostgreSQL {cfg.server_version})")
    tbl.add_row("Session Cluster Boot", f"{boot_s:.2f}s")
    tbl.add_row("Per-Attempt Ephemeral DB", f"{db_ms:.1f}ms (probe={ok_val})")
    console.print(tbl)


@app.command("investigate")
def investigate(
    bundle_dir: Annotated[Path, typer.Argument(help="Path to offline dbt incident bundle directory")],
    mode: Annotated[
        str,
        typer.Option("--mode", help="Model mode: auto | live | replay | heuristic"),
    ] = "auto",
    backend: Annotated[
        str,
        typer.Option("--backend", help="Postgres sandbox backend: auto | docker | local"),
    ] = "auto",
    pricing: Annotated[
        PricingTier,
        typer.Option("--pricing", help="Token pricing schedule"),
    ] = PricingTier.STD_2026,
    runs_dir: Annotated[
        Path,
        typer.Option("--runs-dir", help="Output directory for reports and .patch artifacts"),
    ] = Path("runs"),
    open_pr: Annotated[
        Path | None,
        typer.Option("--open-pr", help="Optional target git repo checkout to open a GitHub Draft PR"),
    ] = None,
) -> None:
    """Run the bounded 5-stage RCA & sandbox patch controller on an offline incident bundle."""
    client = create_model_client(mode=mode)
    controller = PipelineRCAController(
        model_client=client,
        pricing_tier=pricing,
        sandbox_backend=backend,
    )
    outcome = controller.investigate(
        bundle_dir=bundle_dir,
        runs_root=runs_dir,
        open_pr_repo=open_pr,
    )

    d = outcome.diagnosis
    cost = outcome.ledger.total_cost_usd(pricing)
    verdict = (
        "[bold green]VALIDATED PATCH + DRAFT PR ARTIFACTS EMITTED[/bold green]"
        if outcome.pr_emitted
        else f"[bold yellow]REPORT ONLY — PATCH WITHHELD ({d.actionability.value})[/bold yellow]"
    )

    console.print(
        Panel(
            f"{verdict}\n"
            f"[bold]Incident:[/bold] {outcome.incident_id}  |  [bold]Mode:[/bold] {client.mode_name}\n"
            f"[bold]Root Cause:[/bold] {d.root_cause_node} -> {d.affected_target_model} ({d.failure_category.value})\n"
            f"[bold]Summary:[/bold] {d.root_cause_summary}\n"
            f"[bold]Blast Radius:[/bold] {', '.join(d.affected_downstream_models) or '(leaf)'}\n"
            f"[bold]Sandbox Attempts:[/bold] {len(outcome.verification_attempts)} ({outcome.sandbox_backend})\n"
            f"[bold]Token Spend ({pricing.value}):[/bold] ${cost:.4f}  |  [bold]Elapsed:[/bold] {outcome.total_elapsed_seconds:.2f}s\n"
            f"[bold]Output Dir:[/bold] {outcome.output_dir}",
            title="Pipeline RCA Outcome",
        )
    )

    if outcome.pr_emitted and outcome.unified_diff:
        console.print(Syntax(outcome.unified_diff, "diff", theme="ansi_dark"))


@app.command("demo")
def demo(
    mode: Annotated[
        str,
        typer.Option("--mode", help="Model mode: auto | live | replay | heuristic"),
    ] = "auto",
    backend: Annotated[
        str,
        typer.Option("--backend", help="Postgres sandbox backend: auto | docker | local"),
    ] = "auto",
    runs_dir: Annotated[
        Path,
        typer.Option("--runs-dir", help="Output directory for demo artifacts"),
    ] = Path("runs"),
) -> None:
    """Run the flagship upstream column-rename demonstration (`inc_01_upstream_col_rename`)."""
    demo_bundle = _repo_root() / "benchmarks" / "incidents" / "inc_01_upstream_col_rename"
    if not demo_bundle.exists():
        raise typer.BadParameter(
            f"Demo bundle not found at {demo_bundle}. Run `python benchmarks/generator/build_incidents.py` first."
        )
    investigate(
        bundle_dir=demo_bundle,
        mode=mode,
        backend=backend,
        pricing=PricingTier.STD_2026,
        runs_dir=runs_dir,
        open_pr=None,
    )


@app.command("eval")
def evaluate_suite(
    suite_dir: Annotated[
        Path | None,
        typer.Option("--suite", help="Directory containing frozen benchmark incidents"),
    ] = None,
    mode: Annotated[
        str,
        typer.Option("--mode", help="Model mode: auto | live | replay | heuristic"),
    ] = "auto",
    backend: Annotated[
        str,
        typer.Option("--backend", help="Postgres sandbox backend: auto | docker | local"),
    ] = "auto",
    runs_dir: Annotated[
        Path,
        typer.Option("--runs-dir", help="Directory for per-run artifacts & scorecard"),
    ] = Path("runs"),
) -> None:
    """Run all 20 benchmark incidents and compute accuracy, harmful-fix rate, and unit economics."""
    resolved_suite = suite_dir or (_repo_root() / "benchmarks" / "incidents")

    def _progress(row: object, idx: int, total: int) -> None:
        from pipeline_rca.contracts import IncidentEvalRow

        assert isinstance(row, IncidentEvalRow)
        tag = "[green]PASS[/green]" if row.correctly_resolved else "[red]MISS[/red]"
        action = "PR" if row.pr_emitted else "NO-PR"
        console.print(
            f"[{idx:02d}/{total:02d}] {tag} {row.incident_id:38s} "
            f"gate={row.predicted_actionability.value:17s} action={action:5s} "
            f"tries={row.attempts_used} ({row.elapsed_seconds:.2f}s)"
        )

    card = run_benchmark_suite(
        suite_dir=resolved_suite,
        runs_root=runs_dir,
        mode=mode,
        sandbox_backend=backend,
        on_progress=_progress,
    )

    summary = Table(title="20-Incident Benchmark Summary")
    summary.add_column("Metric", style="bold")
    summary.add_column("Result")
    summary.add_row(
        "Correctly Resolved",
        f"{card.correctly_resolved_count}/{card.total_incidents} ({card.overall_resolution_rate:.1%})",
    )
    summary.add_row("Root-Cause Accuracy", f"{card.root_cause_accuracy:.1%}")
    summary.add_row("Actionability Gate Accuracy", f"{card.actionability_gate_accuracy:.1%}")
    summary.add_row("Validated Patch Precision", f"{card.validated_patch_precision:.1%}")
    summary.add_row(
        "Harmful-Fix Rate (6 No-PR Traps)",
        f"{card.harmful_fix_count}/{card.nopr_trap_incidents} ({card.harmful_fix_rate:.1%})",
    )
    summary.add_row(
        "Cost / Correct Incident (2026 Std)",
        f"${card.cost_per_correct_2026_std:.4f} (~{card.estimated_incidents_per_100_usd_2026_std:,} / $100)"
        if card.cost_per_correct_2026_std
        else "N/A",
    )
    summary.add_row(
        "Cost / Correct Incident (2027 Std)",
        f"${card.cost_per_correct_2027_std:.4f} (~{card.estimated_incidents_per_100_usd_2027_std:,} / $100)"
        if card.cost_per_correct_2027_std
        else "N/A",
    )
    summary.add_row(
        "Cost / Correct Incident (2026 Flex)",
        f"${card.cost_per_correct_2026_flex:.4f}" if card.cost_per_correct_2026_flex else "N/A",
    )
    summary.add_row("Avg Turnaround Time", f"{card.avg_elapsed_seconds:.2f}s")
    summary.add_row("Scorecard Path", str(runs_dir / "eval_scorecard.md"))
    console.print(summary)


if __name__ == "__main__":
    app()
