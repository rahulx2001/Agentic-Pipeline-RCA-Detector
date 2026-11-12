"""Isolated dbt CLI execution against a SandboxDatabase in a temporary scratch copy."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import yaml

from pipeline_rca.contracts import CandidatePatch
from pipeline_rca.sandbox.docker_pg import SandboxDatabase


@dataclass
class DbtExecutionResult:
    """Result of executing dbt inside a scratch sandbox workspace."""

    command: list[str]
    exit_code: int
    stdout: str
    stderr: str
    scratch_project_dir: Path
    target_dir: Path
    log_dir: Path

    @property
    def combined_output(self) -> str:
        out = self.stdout.strip()
        err = self.stderr.strip()
        if out and err:
            return f"{out}\n{err}"
        return out or err


def detect_dbt_profile_name(project_dir: Path) -> str:
    dbt_project_yml = project_dir / "dbt_project.yml"
    if dbt_project_yml.exists():
        doc = yaml.safe_load(dbt_project_yml.read_text(encoding="utf-8")) or {}
        if isinstance(doc.get("profile"), str):
            return str(doc["profile"])
    return "rca_ref"


def resolve_dbt_executable() -> str:
    """Locate the dbt CLI inside the active Python 3.12 virtualenv."""
    venv_dbt = Path(sys.executable).parent / "dbt"
    if venv_dbt.exists():
        return str(venv_dbt)
    found = shutil.which("dbt")
    if found:
        return found
    raise RuntimeError("Could not locate `dbt` executable in active Python environment.")


def prepare_scratch_project(
    source_project_dir: Path,
    scratch_root: Path,
    patch: CandidatePatch | None = None,
) -> Path:
    """Copy a dbt project into an isolated scratch folder and optionally apply FileEdits."""
    dest = scratch_root / "project"
    shutil.copytree(
        source_project_dir,
        dest,
        ignore=shutil.ignore_patterns("target", "logs", "dbt_packages", "__pycache__", ".git"),
    )
    if patch:
        for edit in patch.edits:
            clean_rel = Path(edit.relative_path)
            if clean_rel.is_absolute() or ".." in clean_rel.parts:
                raise ValueError(f"Unsafe relative path in CandidatePatch: {edit.relative_path}")
            target_file = dest / clean_rel
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(edit.updated_content, encoding="utf-8")
    return dest


def run_dbt_in_sandbox(
    db: SandboxDatabase,
    scratch_project_dir: Path,
    subcommand: list[str],
    extra_env: dict[str, str] | None = None,
    timeout_s: int = 120,
) -> DbtExecutionResult:
    """Run a dbt subcommand (e.g. `['build', '--select', '+fct_orders+']`) in scratch isolation."""
    scratch_parent = scratch_project_dir.parent
    profiles_dir = scratch_parent / "profiles"
    target_dir = scratch_project_dir / "target"
    log_dir = scratch_project_dir / "logs"
    target_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    profile_name = detect_dbt_profile_name(scratch_project_dir)
    db.write_dbt_profiles(profiles_dir, profile_name=profile_name)

    dbt_bin = resolve_dbt_executable()
    cmd = [
        dbt_bin,
        "--no-use-colors",
        "--log-path",
        str(log_dir),
        *subcommand,
        "--project-dir",
        str(scratch_project_dir),
        "--profiles-dir",
        str(profiles_dir),
        "--target-path",
        str(target_dir),
    ]

    env = {
        **os.environ,
        "DBT_SEND_ANONYMOUS_USAGE_STATS": "False",
        "DBT_PARTIAL_PARSE": "False",
    }
    if extra_env:
        env.update(extra_env)

    proc = subprocess.run(
        cmd,
        cwd=str(scratch_project_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    return DbtExecutionResult(
        command=cmd,
        exit_code=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        scratch_project_dir=scratch_project_dir,
        target_dir=target_dir,
        log_dir=log_dir,
    )
