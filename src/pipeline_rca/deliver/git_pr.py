"""Optional `--open-pr` integration creating a branch and opening a GitHub Draft PR via `gh`."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

from pipeline_rca.contracts import RunOutcome


def open_github_draft_pr(
    outcome: RunOutcome,
    target_repo_dir: Path,
) -> str:
    """Apply validated CandidatePatch onto a new branch in `target_repo_dir` and run `gh pr create --draft`."""
    if not outcome.pr_emitted or outcome.validated_patch is None:
        raise RuntimeError(
            f"Incident `{outcome.incident_id}` has no validated patch eligible for a Draft PR."
        )

    gh_bin = shutil.which("gh")
    if not gh_bin:
        raise RuntimeError("GitHub CLI (`gh`) is not installed or not in PATH.")

    branch_name = f"fix/rca-{outcome.incident_id}"
    subprocess.run(
        ["git", "checkout", "-b", branch_name],
        cwd=str(target_repo_dir),
        check=True,
        capture_output=True,
        text=True,
    )

    for edit in outcome.validated_patch.edits:
        dest = target_repo_dir / edit.relative_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(edit.updated_content, encoding="utf-8")

    subprocess.run(
        ["git", "add", "--", *[e.relative_path for e in outcome.validated_patch.edits]],
        cwd=str(target_repo_dir),
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "commit", "-m", outcome.validated_patch.patch_title],
        cwd=str(target_repo_dir),
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "push", "-u", "origin", branch_name],
        cwd=str(target_repo_dir),
        check=True,
        capture_output=True,
        text=True,
    )

    body_path = outcome.output_dir / "pr_draft.md" if outcome.output_dir else None
    body_arg = (
        body_path.read_text(encoding="utf-8")
        if body_path and body_path.exists()
        else outcome.validated_patch.patch_summary
    )
    pr_proc = subprocess.run(
        [
            gh_bin,
            "pr",
            "create",
            "--draft",
            "--title",
            outcome.validated_patch.patch_title,
            "--body",
            body_arg,
        ],
        cwd=str(target_repo_dir),
        check=True,
        capture_output=True,
        text=True,
    )
    return pr_proc.stdout.strip()
