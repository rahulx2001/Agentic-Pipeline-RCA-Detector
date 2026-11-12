"""Stage 1: Parse offline dbt failure bundles (manifest, run_results, catalog, logs, git diff).

Supports both execution-time failures (where `manifest.json` and `run_results.json` exist)
and early parse/compilation failures (where dbt exited before writing JSON artifacts and the
error lives in `dbt.log`).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import yaml

from pipeline_rca.contracts import (
    FailedResultEntry,
    GitCommitHunk,
    IncidentBundle,
    NodeSummary,
)

_REF_RE = re.compile(r"\{\{\s*ref\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)\s*\}\}")
_SOURCE_RE = re.compile(
    r"\{\{\s*source\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*,\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)\s*\}\}"
)
_LOG_MODEL_RE = re.compile(r"model\.[a-zA-Z0-9_]+\.([a-zA-Z0-9_]+)")


def parse_git_diff(patch_text: str) -> list[GitCommitHunk]:
    """Parse a unified git diff into per-file GitCommitHunk records."""
    if not patch_text.strip():
        return []

    hunks: list[GitCommitHunk] = []
    chunks = re.split(r"(?=^diff --git )", patch_text, flags=re.MULTILINE)
    for chunk in chunks:
        if not chunk.startswith("diff --git "):
            continue
        lines = chunk.splitlines()
        file_path = ""
        added: list[str] = []
        removed: list[str] = []
        for line in lines:
            if line.startswith("+++ b/"):
                file_path = line[len("+++ b/") :].strip()
            elif line.startswith("+") and not line.startswith("+++"):
                added.append(line[1:])
            elif line.startswith("-") and not line.startswith("---"):
                removed.append(line[1:])
        if file_path:
            hunks.append(
                GitCommitHunk(
                    file_path=file_path,
                    added_lines=added,
                    removed_lines=removed,
                    raw_patch=chunk.strip(),
                )
            )
    return hunks


def _load_catalog_columns(catalog_path: Path) -> dict[str, dict[str, str]]:
    """Map node/source unique_id and short table name -> {column_name: column_type}."""
    out: dict[str, dict[str, str]] = {}
    if not catalog_path.exists():
        return out
    try:
        doc = json.loads(catalog_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return out

    for section in ("nodes", "sources"):
        for uid, entry in (doc.get(section) or {}).items():
            cols_raw = entry.get("columns") or {}
            col_map = {
                str(cname).lower(): str(cmeta.get("type", "TEXT"))
                for cname, cmeta in cols_raw.items()
            }
            out[uid] = col_map
            short = uid.split(".")[-1]
            out.setdefault(short, col_map)
    return out


def _extract_error_from_log(log_text: str) -> str:
    """Extract the most informative error block from dbt.log / CLI output."""
    if not log_text.strip():
        return "Unknown dbt failure (empty log)"

    # Prefer CLI summary after `--- CLI OUTPUT ---` if present
    target_section = log_text.split("--- CLI OUTPUT ---")[-1] if "--- CLI OUTPUT ---" in log_text else log_text
    lines = [ln.rstrip() for ln in target_section.splitlines() if ln.strip()]

    err_lines: list[str] = []
    capture = False
    for ln in lines:
        if any(
            marker in ln
            for marker in (
                "[ERROR]",
                "Compilation Error",
                "Database Error",
                "Parsing Error",
                "Runtime Error",
                "Failure in ",
                "FAIL ",
                "ERROR creating",
            )
        ):
            capture = True
        if capture:
            err_lines.append(ln)

    if err_lines:
        return "\n".join(err_lines[-35:])
    return "\n".join(lines[-25:])


def _scan_static_project_graph(
    project_dir: Path, catalog_cols: dict[str, dict[str, str]]
) -> tuple[dict[str, NodeSummary], dict[str, NodeSummary], dict[str, list[str]], dict[str, list[str]]]:
    """Fallback static scanner when dbt exited during parse/compile before writing manifest.json."""
    pkg_name = "dbt_pkg"
    dbt_proj = project_dir / "dbt_project.yml"
    if dbt_proj.exists():
        try:
            doc = yaml.safe_load(dbt_proj.read_text(encoding="utf-8")) or {}
            pkg_name = str(doc.get("name") or pkg_name)
        except Exception:  # noqa: BLE001
            pass

    nodes: dict[str, NodeSummary] = {}
    sources: dict[str, NodeSummary] = {}
    parent_map: dict[str, list[str]] = {}
    child_map: dict[str, list[str]] = {}

    # Scan sources from YAML
    for yml_file in sorted((project_dir / "models").rglob("*.yml")) if (project_dir / "models").exists() else []:
        try:
            doc = yaml.safe_load(yml_file.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001
            continue
        rel_yml = str(yml_file.relative_to(project_dir))
        for src in doc.get("sources", []) or []:
            src_name = src.get("name", "raw")
            for tbl in src.get("tables", []) or []:
                tname = tbl.get("name")
                if not tname:
                    continue
                uid = f"source.{pkg_name}.{src_name}.{tname}"
                cols = {
                    c["name"]: str(c.get("data_type", "TEXT"))
                    for c in (tbl.get("columns") or [])
                    if isinstance(c, dict) and c.get("name")
                }
                cols.update(catalog_cols.get(tname, {}))
                sources[uid] = NodeSummary(
                    unique_id=uid,
                    name=f"{src_name}.{tname}",
                    resource_type="source",
                    original_file_path=rel_yml,
                    catalog_columns=cols,
                )

    # Scan SQL models
    for sql_file in sorted((project_dir / "models").rglob("*.sql")) if (project_dir / "models").exists() else []:
        name = sql_file.stem
        uid = f"model.{pkg_name}.{name}"
        raw_sql = sql_file.read_text(encoding="utf-8")
        rel_path = str(sql_file.relative_to(project_dir))

        deps: list[str] = []
        for ref_match in _REF_RE.findall(raw_sql):
            deps.append(f"model.{pkg_name}.{ref_match}")
        for src_schema, src_table in _SOURCE_RE.findall(raw_sql):
            deps.append(f"source.{pkg_name}.{src_schema}.{src_table}")

        nodes[uid] = NodeSummary(
            unique_id=uid,
            name=name,
            resource_type="model",
            original_file_path=rel_path,
            raw_code=raw_sql,
            depends_on=deps,
            catalog_columns=catalog_cols.get(uid) or catalog_cols.get(name, {}),
        )
        parent_map[uid] = deps
        child_map.setdefault(uid, [])

    for uid, parents in parent_map.items():
        for p in parents:
            child_map.setdefault(p, []).append(uid)

    return nodes, sources, parent_map, child_map


def load_incident_bundle(bundle_dir: Path) -> IncidentBundle:
    """Load and validate an offline dbt failure bundle from disk."""
    bundle_dir = bundle_dir.resolve()
    if not bundle_dir.exists():
        raise FileNotFoundError(f"Incident bundle directory does not exist: {bundle_dir}")

    project_dir = bundle_dir / "project"
    artifacts_dir = bundle_dir / "artifacts"
    seeds_dir = bundle_dir / "seeds" if (bundle_dir / "seeds").exists() else None

    if not project_dir.exists():
        raise FileNotFoundError(f"Bundle missing `project/` directory: {project_dir}")
    if not artifacts_dir.exists():
        raise FileNotFoundError(f"Bundle missing `artifacts/` directory: {artifacts_dir}")

    catalog_cols = _load_catalog_columns(artifacts_dir / "catalog.json")
    log_path = artifacts_dir / "dbt.log"
    raw_log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    log_excerpt = _extract_error_from_log(raw_log)

    git_patch_path = bundle_dir / "git_diff.patch"
    raw_git_diff = (
        git_patch_path.read_text(encoding="utf-8", errors="replace")
        if git_patch_path.exists()
        else ""
    )
    git_hunks = parse_git_diff(raw_git_diff)

    manifest_path = artifacts_dir / "manifest.json"
    run_results_path = artifacts_dir / "run_results.json"

    nodes: dict[str, NodeSummary] = {}
    sources: dict[str, NodeSummary] = {}
    parent_map: dict[str, list[str]] = {}
    child_map: dict[str, list[str]] = {}
    failed_results: list[FailedResultEntry] = []

    if manifest_path.exists():
        manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        parent_map = {
            k: list(v or []) for k, v in (manifest.get("parent_map") or {}).items()
        }
        child_map = {
            k: list(v or []) for k, v in (manifest.get("child_map") or {}).items()
        }

        # Collect attached schema test names per model unique_id
        tests_by_model: dict[str, list[str]] = {}
        for uid, n in (manifest.get("nodes") or {}).items():
            if n.get("resource_type") == "test":
                tname = str(n.get("name") or uid)
                for dep in (n.get("depends_on") or {}).get("nodes") or []:
                    tests_by_model.setdefault(dep, []).append(tname)

        for uid, n in (manifest.get("nodes") or {}).items():
            rtype = str(n.get("resource_type") or "")
            if rtype not in {"model", "test", "seed", "snapshot"}:
                continue
            name = str(n.get("name") or uid.split(".")[-1])
            deps = list((n.get("depends_on") or {}).get("nodes") or [])
            nodes[uid] = NodeSummary(
                unique_id=uid,
                name=name,
                resource_type=rtype,
                original_file_path=str(n.get("original_file_path") or ""),
                raw_code=str(n.get("raw_code") or n.get("raw_sql") or ""),
                compiled_code=str(n.get("compiled_code") or n.get("compiled_sql") or ""),
                depends_on=deps,
                catalog_columns=catalog_cols.get(uid) or catalog_cols.get(name, {}),
                schema_tests=sorted(tests_by_model.get(uid, [])),
            )

        for uid, s in (manifest.get("sources") or {}).items():
            sname = f"{s.get('source_name', 'raw')}.{s.get('name', uid.split('.')[-1])}"
            tname = str(s.get("name") or uid.split(".")[-1])
            cols = {
                str(cname).lower(): str(cmeta.get("data_type") or "TEXT")
                for cname, cmeta in (s.get("columns") or {}).items()
            }
            cols.update(catalog_cols.get(uid) or catalog_cols.get(tname, {}))
            sources[uid] = NodeSummary(
                unique_id=uid,
                name=sname,
                resource_type="source",
                original_file_path=str(s.get("original_file_path") or ""),
                catalog_columns=cols,
            )
    else:
        nodes, sources, parent_map, child_map = _scan_static_project_graph(project_dir, catalog_cols)

    if run_results_path.exists():
        rr: dict[str, Any] = json.loads(run_results_path.read_text(encoding="utf-8"))
        for item in rr.get("results") or []:
            status = str(item.get("status") or "")
            if status not in {"error", "fail"}:
                continue
            uid = str(item.get("unique_id") or "")
            node_obj = nodes.get(uid)
            rtype = node_obj.resource_type if node_obj else uid.split(".")[0]
            nname = node_obj.name if node_obj else uid.split(".")[-1]
            failed_results.append(
                FailedResultEntry(
                    unique_id=uid,
                    node_name=nname,
                    resource_type=rtype,
                    status=status,
                    message=str(item.get("message") or log_excerpt),
                    compiled_code=item.get("compiled_code") or (node_obj.compiled_code if node_obj else None),
                    failures=item.get("failures"),
                )
            )

    if not failed_results:
        # Early parse/compile abort before run_results.json was written
        m = _LOG_MODEL_RE.search(log_excerpt)
        if m:
            model_name = m.group(1)
            matching_uid = next(
                (uid for uid, n in nodes.items() if n.name == model_name),
                f"model.project.{model_name}",
            )
            failed_results.append(
                FailedResultEntry(
                    unique_id=matching_uid,
                    node_name=model_name,
                    resource_type="model",
                    status="error",
                    message=log_excerpt,
                )
            )
        else:
            failed_results.append(
                FailedResultEntry(
                    unique_id="config.dbt_project",
                    node_name="dbt_project.yml",
                    resource_type="config",
                    status="error",
                    message=log_excerpt,
                )
            )

    return IncidentBundle(
        incident_id=bundle_dir.name,
        bundle_dir=bundle_dir,
        project_dir=project_dir,
        artifacts_dir=artifacts_dir,
        seeds_dir=seeds_dir,
        failed_results=failed_results,
        nodes=nodes,
        sources=sources,
        parent_map=parent_map,
        child_map=child_map,
        git_hunks=git_hunks,
        raw_git_diff=raw_git_diff,
        dbt_log_excerpt=log_excerpt,
    )
