"""SQLGlot-based Postgres AST parser for dbt Jinja SQL models and column lineage diffs."""

from __future__ import annotations

import re
import sqlglot
from sqlglot import exp

from pipeline_rca.contracts import ColumnLineageSignal, GitCommitHunk, NodeSummary

_JINJA_REF_RE = re.compile(r"\{\{\s*ref\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)\s*\}\}")
_JINJA_SOURCE_RE = re.compile(
    r"\{\{\s*source\(\s*['\"]([a-zA-Z0-9_]+)['\"]\s*,\s*['\"]([a-zA-Z0-9_]+)['\"]\s*\)\s*\}\}"
)
_JINJA_QUOTED_EXPR_RE = re.compile(r"'\s*\{\{.*?\}\}\s*'", flags=re.DOTALL)
_JINJA_EXPR_RE = re.compile(r"\{\{.*?\}\}", flags=re.DOTALL)
_JINJA_STMT_RE = re.compile(r"\{%.*?%\}", flags=re.DOTALL)


def strip_dbt_jinja(raw_sql: str) -> str:
    """Replace dbt Jinja macros (`ref`, `source`, `var`) with valid Postgres SQL tokens."""
    s = _JINJA_STMT_RE.sub("", raw_sql)
    s = _JINJA_REF_RE.sub(r"\1", s)
    s = _JINJA_SOURCE_RE.sub(r"\1.\2", s)
    s = _JINJA_QUOTED_EXPR_RE.sub("'2026-12-31'", s)
    s = _JINJA_EXPR_RE.sub("'2026-12-31'", s)
    return s


def parse_postgres_ast(raw_sql: str) -> exp.Expression | None:
    """Parse dbt SQL as a Postgres AST via SQLGlot."""
    cleaned = strip_dbt_jinja(raw_sql)
    if not cleaned.strip():
        return None
    try:
        return sqlglot.parse_one(cleaned, read="postgres")
    except Exception:  # noqa: BLE001
        return None


def extract_projected_columns(raw_sql: str) -> list[str]:
    """Return outer SELECT output column names/aliases for a dbt SQL model."""
    tree = parse_postgres_ast(raw_sql)
    if tree is None:
        return []

    select_node = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if select_node is None:
        return []

    cols: list[str] = []
    for proj in select_node.expressions:
        alias = proj.alias_or_name
        if alias and alias != "*":
            cols.append(alias.lower())
    return cols


def analyze_node_lineage(
    node: NodeSummary,
    parent_nodes: list[NodeSummary],
    git_hunks: list[GitCommitHunk],
    all_model_names: set[str],
) -> ColumnLineageSignal:
    """Inspect a focal SQL node against its upstream parents and recent git hunks."""
    cleaned = strip_dbt_jinja(node.raw_code)
    try:
        tree = sqlglot.parse_one(cleaned, read="postgres")
    except Exception as exc:  # noqa: BLE001
        return ColumnLineageSignal(node_name=node.name, parse_error=str(exc))

    cte_names = {
        cte.alias_or_name.lower()
        for cte in tree.find_all(exp.CTE)
        if cte.alias_or_name
    }

    referenced_cols = sorted(
        {col.name.lower() for col in tree.find_all(exp.Column) if col.name}
    )

    # Available columns across direct parent projections + catalog metadata
    parent_available: set[str] = set()
    for p in parent_nodes:
        parent_available.update(extract_projected_columns(p.raw_code))
        parent_available.update(k.lower() for k in p.catalog_columns.keys())

    # Map CTE projections inside the same file so internal CTE columns are known
    internal_cte_cols: set[str] = set()
    for cte in tree.find_all(exp.CTE):
        cte_sel = cte.this
        if isinstance(cte_sel, exp.Select):
            for proj in cte_sel.expressions:
                if proj.alias_or_name and proj.alias_or_name != "*":
                    internal_cte_cols.add(proj.alias_or_name.lower())

    missing: list[str] = []
    if parent_available or internal_cte_cols:
        known = parent_available | internal_cte_cols
        # Check outer SELECT column references against CTE + parent outputs
        outer_select = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
        if outer_select is not None:
            for col in outer_select.find_all(exp.Column):
                cname = col.name.lower()
                if cname and cname not in known and cname not in cte_names:
                    if cname not in missing:
                        missing.append(cname)

    # Candidate renamed tokens spotted in added lines of git hunks
    rename_candidates: list[str] = []
    as_alias_re = re.compile(r"\bas\s+([a-zA-Z_][a-zA-Z0-9_]*)", re.IGNORECASE)
    yml_name_re = re.compile(r"-\s*name:\s*([a-zA-Z_][a-zA-Z0-9_]*)")
    for hunk in git_hunks:
        for added in hunk.added_lines:
            for m in as_alias_re.findall(added):
                tok = m.lower()
                if tok not in rename_candidates:
                    rename_candidates.append(tok)
            for m in yml_name_re.findall(added):
                tok = m.lower()
                if tok not in rename_candidates:
                    rename_candidates.append(tok)

    # Detect direct unaggregated join to `stg_<entity>` when `int_*_<entity>` exists
    has_unagg_stg_join = False
    outer = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    has_outer_group = bool(outer and outer.args.get("group"))
    if not has_outer_group:
        for tbl in tree.find_all(exp.Table):
            tname = tbl.name.lower()
            if tname.startswith("stg_"):
                suffix = tname[len("stg_") :]
                matching_int = [
                    m for m in all_model_names if m.startswith("int_") and m.endswith(suffix)
                ]
                if matching_int and node.name.startswith("fct_"):
                    has_unagg_stg_join = True

    return ColumnLineageSignal(
        node_name=node.name,
        referenced_columns=referenced_cols,
        missing_from_parents=missing,
        renamed_candidates=rename_candidates,
        has_unaggregated_multi_join=has_unagg_stg_join,
    )
