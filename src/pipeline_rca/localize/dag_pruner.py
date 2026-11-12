"""Stage 2: Deterministic DAG subgraph pruning and blast-radius computation (0 LLM tokens)."""

from __future__ import annotations

from collections import deque
from pathlib import Path

from pipeline_rca.contracts import IncidentBundle, LocalizedContext, NodeSummary
from pipeline_rca.localize.ast_lineage import analyze_node_lineage

_INFRA_LOCK_PATTERNS = (
    "canceling statement due to lock timeout",
    "canceling statement due to statement timeout",
    "could not obtain lock on relation",
    "deadlock detected",
    "connection refused",
    "server closed the connection unexpectedly",
)

_MISSING_VAR_PATTERNS = (
    "env var required but not provided",
    "required var",
)


def _resolve_primary_failed_model(bundle: IncidentBundle) -> tuple[str, str, str]:
    """Return `(model_unique_id, model_name, failure_type)` for the primary failed item."""
    first = bundle.failed_results[0]
    combined_msg = "\n".join(r.message for r in bundle.failed_results).lower()

    if any(p in combined_msg for p in _MISSING_VAR_PATTERNS) or first.resource_type == "config":
        # Check if fct_orders or dbt_project.yml is the primary failure locus
        return first.unique_id, first.node_name, "runtime_config"

    if first.resource_type == "model":
        return first.unique_id, first.node_name, "model_error"

    if first.resource_type == "test":
        # Resolve attached model(s) from parent_map; if a cross-model relationships test
        # links staging + fact (e.g. stg_orders -> fct_orders), prefer the downstream model
        # if git_hunks modified it, otherwise the first parent model.
        parents = [
            p for p in bundle.parent_map.get(first.unique_id, []) if p.startswith("model.")
        ]
        touched_files = {h.file_path for h in bundle.git_hunks}
        for p_uid in parents:
            p_node = bundle.nodes.get(p_uid)
            if p_node and p_node.original_file_path in touched_files:
                return p_uid, p_node.name, "data_test_fail"

        # Prefer fact/mart over staging on cross-layer relationship failures with git changes,
        # else first tested model (for source data tests like stg_refunds -> stg_orders).
        if len(parents) > 1 and not touched_files:
            # For `relationships_stg_refunds_order_id__order_id__ref_stg_orders_`, dbt puts
            # the tested model last or matches the test name prefix.
            for p_uid in parents:
                p_node = bundle.nodes.get(p_uid)
                if p_node and p_node.name in first.node_name:
                    # Pick the model whose name comes earliest in the test name!
                    pass
            ordered = sorted(
                parents,
                key=lambda uid: first.node_name.find(bundle.nodes[uid].name)
                if uid in bundle.nodes and bundle.nodes[uid].name in first.node_name
                else 999,
            )
            chosen = ordered[0]
            return chosen, bundle.nodes[chosen].name, "data_test_fail"

        if parents:
            chosen = parents[0]
            node = bundle.nodes.get(chosen)
            return chosen, (node.name if node else chosen.split(".")[-1]), "data_test_fail"

    return first.unique_id, first.node_name, "model_error"


def _walk_upstream(
    start_uid: str,
    parent_map: dict[str, list[str]],
    max_hops: int = 2,
) -> list[str]:
    visited: list[str] = []
    q: deque[tuple[str, int]] = deque([(start_uid, 0)])
    seen = {start_uid}
    while q:
        cur, depth = q.popleft()
        if depth >= max_hops:
            continue
        for parent in parent_map.get(cur, []):
            if parent not in seen:
                seen.add(parent)
                visited.append(parent)
                q.append((parent, depth + 1))
    return visited


def _walk_downstream_models(
    start_uid: str,
    child_map: dict[str, list[str]],
    nodes: dict[str, NodeSummary],
) -> list[str]:
    downstream: list[str] = []
    q: deque[str] = deque([start_uid])
    seen = {start_uid}
    while q:
        cur = q.popleft()
        for child in child_map.get(cur, []):
            if child not in seen:
                seen.add(child)
                q.append(child)
                cnode = nodes.get(child)
                if cnode and cnode.resource_type == "model":
                    downstream.append(cnode.name)
    return sorted(downstream)


def localize_incident(bundle: IncidentBundle) -> LocalizedContext:
    """Prune the dbt DAG around the failed node and compute deterministic AST & git signals."""
    primary_uid, primary_name, failure_type = _resolve_primary_failed_model(bundle)

    upstream_uids = _walk_upstream(primary_uid, bundle.parent_map, max_hops=2)
    downstream_models = _walk_downstream_models(primary_uid, bundle.child_map, bundle.nodes)

    focal_uids: list[str] = []
    if primary_uid in bundle.nodes:
        focal_uids.append(primary_uid)
    for uid in upstream_uids:
        if uid in bundle.nodes and bundle.nodes[uid].resource_type == "model":
            focal_uids.append(uid)

    # Also include any model directly edited in git_hunks + its direct downstream models
    # so upstream column changes affecting sibling/child marts are visible on Try 1.
    touched_paths = {h.file_path for h in bundle.git_hunks}
    touched_model_uids: list[str] = []
    for uid, n in bundle.nodes.items():
        if n.resource_type == "model" and n.original_file_path in touched_paths:
            touched_model_uids.append(uid)
            if uid not in focal_uids:
                focal_uids.append(uid)

    for anchor_uid in [primary_uid, *touched_model_uids]:
        for child_uid in bundle.child_map.get(anchor_uid, []):
            cnode = bundle.nodes.get(child_uid)
            if cnode and cnode.resource_type == "model" and child_uid not in focal_uids:
                focal_uids.append(child_uid)

    # Include failing singular test SQL if a singular test failed
    for fr in bundle.failed_results:
        if fr.resource_type == "test" and fr.unique_id in bundle.nodes:
            tnode = bundle.nodes[fr.unique_id]
            if tnode.original_file_path.startswith("tests/") and fr.unique_id not in focal_uids:
                focal_uids.append(fr.unique_id)

    focal_nodes = [bundle.nodes[uid] for uid in focal_uids if uid in bundle.nodes]
    upstream_sources = [
        bundle.sources[uid] for uid in upstream_uids if uid in bundle.sources
    ]
    # Also attach direct sources of focal nodes
    seen_src = {s.unique_id for s in upstream_sources}
    for fn in focal_nodes:
        for dep in fn.depends_on:
            if dep in bundle.sources and dep not in seen_src:
                upstream_sources.append(bundle.sources[dep])
                seen_src.add(dep)

    # Load schema.yml / sources.yml / dbt_project.yml files relevant to focal dirs
    schema_yaml_files: dict[str, str] = {}
    dbt_proj_file = bundle.project_dir / "dbt_project.yml"
    if dbt_proj_file.exists():
        schema_yaml_files["dbt_project.yml"] = dbt_proj_file.read_text(encoding="utf-8")

    for yml_path in sorted(bundle.project_dir.glob("models/**/*.yml")):
        rel = str(yml_path.relative_to(bundle.project_dir))
        schema_yaml_files[rel] = yml_path.read_text(encoding="utf-8")

    all_model_names = {n.name for n in bundle.nodes.values() if n.resource_type == "model"}
    ast_signals = []
    for fn in focal_nodes:
        if fn.resource_type != "model":
            continue
        parents = [
            bundle.nodes[p]
            for p in bundle.parent_map.get(fn.unique_id, [])
            if p in bundle.nodes
        ] + [
            bundle.sources[p]
            for p in bundle.parent_map.get(fn.unique_id, [])
            if p in bundle.sources
        ]
        ast_signals.append(analyze_node_lineage(fn, parents, bundle.git_hunks, all_model_names))

    error_messages = [
        f"[{r.status.upper()}] {r.resource_type} `{r.node_name}`: {r.message.strip()}"
        for r in bundle.failed_results
    ]
    combined_err_lower = ("\n".join(error_messages) + "\n" + bundle.dbt_log_excerpt).lower()

    infra_sig = any(pat in combined_err_lower for pat in _INFRA_LOCK_PATTERNS)
    missing_var_sig = any(pat in combined_err_lower for pat in _MISSING_VAR_PATTERNS)
    zero_git = len(bundle.git_hunks) == 0

    char_budget = (
        sum(len(fn.raw_code) for fn in focal_nodes)
        + sum(len(v) for v in schema_yaml_files.values())
        + sum(len(m) for m in error_messages)
        + len(bundle.raw_git_diff)
    )
    est_tokens = max(800, char_budget // 4)

    return LocalizedContext(
        incident_id=bundle.incident_id,
        primary_failed_node=primary_name,
        primary_failed_unique_id=primary_uid,
        failure_type=failure_type,
        error_messages=error_messages,
        focal_nodes=focal_nodes,
        upstream_sources=upstream_sources,
        downstream_blast_radius=downstream_models,
        relevant_git_hunks=bundle.git_hunks,
        schema_yaml_files=schema_yaml_files,
        ast_signals=ast_signals,
        zero_code_changes_detected=zero_git,
        infra_timeout_signature=infra_sig,
        missing_var_signature=missing_var_sig,
        estimated_prompt_tokens=est_tokens,
    )
