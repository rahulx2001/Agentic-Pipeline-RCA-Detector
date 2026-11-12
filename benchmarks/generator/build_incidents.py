"""Deterministic generator producing 20 authentic dbt failure bundles against Postgres.

Each generated incident under `benchmarks/incidents/<incident_id>/` contains:
  - project/          (runnable dbt project snapshot at the failing state)
  - seeds/            (raw source CSV extracts loaded into `raw.*`)
  - artifacts/        (authentic `manifest.json`, `run_results.json`, `catalog.json`, `dbt.log`)
  - git_diff.patch    (unified git commit diff, or empty for non-code data/infra traps)
  - ground_truth.yaml (expected root cause, actionability gate, grain & measure invariants)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Callable

import psycopg
import yaml

from pipeline_rca.contracts import ActionabilityClass, FailureCategory, GroundTruthSpec
from pipeline_rca.sandbox.dbt_runner import run_dbt_in_sandbox
from pipeline_rca.sandbox.docker_pg import PostgresSandboxManager, SandboxDatabase
from pipeline_rca.sandbox.fixture_seed import load_raw_csv_seeds


@dataclass
class IncidentRecipe:
    """Mutation recipe + ground-truth metadata for a single benchmark case."""

    spec: GroundTruthSpec
    commit_header: str | None
    mutate_fn: Callable[[Path, Path], None]  # (project_dir, seeds_dir) -> None
    extra_env: dict[str, str] | None = None
    induce_pg_lock_on_raw_orders: bool = False


def _replace_exact(file_path: Path, old: str, new: str) -> None:
    text = file_path.read_text(encoding="utf-8")
    if old not in text:
        raise RuntimeError(f"Expected substring not found in {file_path}:\n{old}")
    file_path.write_text(text.replace(old, new, 1), encoding="utf-8")


def _compute_git_diff(baseline_project: Path, mutated_project: Path, header: str | None) -> str:
    if header is None:
        return ""
    proc = subprocess.run(
        ["git", "diff", "--no-index", "--", str(baseline_project), str(mutated_project)],
        capture_output=True,
        text=True,
    )
    raw = proc.stdout
    if not raw.strip():
        return ""
    # Normalize scratch absolute prefixes to clean repo-relative `a/` and `b/` paths.
    raw = raw.replace(str(baseline_project).lstrip("/"), "")
    raw = raw.replace(str(mutated_project).lstrip("/"), "")
    raw = raw.replace("a//", "a/").replace("b//", "b/")
    return f"{header}\n\n{raw}"


def build_recipes() -> list[IncidentRecipe]:
    recipes: list[IncidentRecipe] = []

    # ── 1. Flagship Demo: Upstream column rename in stg_users ─────────────────
    def mut_01(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "models/staging/stg_users.sql",
            "    user_id,\n",
            "    user_id as customer_id,\n",
        )
        _replace_exact(
            proj / "models/staging/schema.yml",
            "  - name: stg_users\n    columns:\n      - name: user_id",
            "  - name: stg_users\n    columns:\n      - name: customer_id",
        )
        _replace_exact(
            proj / "models/marts/mrt_customer_ltv.sql",
            "select\n    u.user_id,",
            "select\n    u.customer_id as user_id,",
        )
        _replace_exact(
            proj / "models/marts/mrt_customer_ltv.sql",
            "on u.user_id = ot.user_id\nleft join subs s\n    on u.user_id = s.user_id",
            "on u.customer_id = ot.user_id\nleft join subs s\n    on u.customer_id = s.user_id",
        )
        _replace_exact(
            proj / "models/marts/mrt_cohort_retention.sql",
            "count(distinct u.user_id)::int as active_users,",
            "count(distinct u.customer_id)::int as active_users,",
        )
        _replace_exact(
            proj / "models/marts/mrt_cohort_retention.sql",
            "on u.user_id = o.user_id",
            "on u.customer_id = o.user_id",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_01_upstream_col_rename",
                title="Upstream stg_users.user_id renamed to customer_id breaking fct_orders",
                category=FailureCategory.SCHEMA_DRIFT,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["stg_users", "fct_orders"],
                target_model="fct_orders",
                expect_patch=True,
                grain_key_column="order_id",
                expected_grain_rows=20,
                conserved_sum_column="net_order_cents",
                expected_measure_sum=157000.0,
            ),
            commit_header="commit a81f2c9\nAuthor: Analytics Eng <data@client.io>\nMessage: refactor(staging): standardize stg_users key as customer_id",
            mutate_fn=mut_01,
        )
    )

    # ── 2. CTE alias drift inside int_order_payments ──────────────────────────
    def mut_02(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "models/intermediate/int_order_payments.sql",
            "as paid_amount_cents,",
            "as settled_amount_cents,",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_02_cte_alias_drift",
                title="CTE alias renamed to settled_amount_cents in int_order_payments outer projection",
                category=FailureCategory.SCHEMA_DRIFT,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["int_order_payments"],
                target_model="int_order_payments",
                expect_patch=True,
                grain_key_column="order_id",
                expected_grain_rows=18,
                conserved_sum_column="gross_payment_cents",
                expected_measure_sum=149200.0,
            ),
            commit_header="commit b14d90e\nAuthor: Analytics Eng <data@client.io>\nMessage: refactor(payments): rename internal rollup column to settled_amount_cents",
            mutate_fn=mut_02,
        )
    )

    # ── 3. Renamed column in stg_users breaking downstream marts ──────────────
    def mut_03(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "models/staging/stg_users.sql",
            "lower(trim(plan_tier)) as plan_tier",
            "lower(trim(plan_tier)) as subscription_tier",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_03_dropped_column_in_mart",
                title="stg_users.plan_tier renamed to subscription_tier breaking fct_orders & mrt_customer_ltv",
                category=FailureCategory.SCHEMA_DRIFT,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["stg_users", "fct_orders", "mrt_customer_ltv"],
                target_model="fct_orders",
                expect_patch=True,
                grain_key_column="order_id",
                expected_grain_rows=20,
                conserved_sum_column="net_order_cents",
                expected_measure_sum=157000.0,
            ),
            commit_header="commit c09e33a\nAuthor: Platform Team <data@client.io>\nMessage: feat(users): rename plan_tier to subscription_tier in stg_users",
            mutate_fn=mut_03,
        )
    )

    # ── 4. Stale column name left in schema.yml test ──────────────────────────
    def mut_04(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "models/intermediate/int_order_shipments.sql",
            "sum(shipping_cost_cents)::bigint as total_shipping_cost_cents,",
            "sum(shipping_cost_cents)::bigint as shipping_fee_cents,",
        )
        _replace_exact(
            proj / "models/marts/fct_orders.sql",
            "coalesce(s.total_shipping_cost_cents, 0)::bigint as total_shipping_cost_cents,",
            "coalesce(s.shipping_fee_cents, 0)::bigint as shipping_fee_cents,",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_04_stale_schema_yml_column",
                title="total_shipping_cost_cents renamed to shipping_fee_cents in SQL but left stale in marts/schema.yml",
                category=FailureCategory.SCHEMA_DRIFT,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["fct_orders", "int_order_shipments"],
                target_model="fct_orders",
                expect_patch=True,
                grain_key_column="order_id",
                expected_grain_rows=20,
                conserved_sum_column="net_order_cents",
                expected_measure_sum=157000.0,
            ),
            commit_header="commit d72a411\nAuthor: Analytics Eng <data@client.io>\nMessage: refactor(shipping): standardize shipping_fee_cents column name",
            mutate_fn=mut_04,
        )
    )

    # ── 5. Raw source column rename in users extract + sources.yml ────────────
    def mut_05(proj: Path, seeds: Path) -> None:
        _replace_exact(
            seeds / "users.csv",
            "user_id,email,signup_date,country_code,plan_tier",
            "user_id,email,signup_date,iso_country_code,plan_tier",
        )
        _replace_exact(
            proj / "models/staging/sources.yml",
            "          - name: country_code",
            "          - name: iso_country_code",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_05_raw_source_column_rename",
                title="Raw users source column renamed from country_code to iso_country_code",
                category=FailureCategory.SCHEMA_DRIFT,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["stg_users", "raw.users"],
                target_model="stg_users",
                expect_patch=True,
                grain_key_column="user_id",
                expected_grain_rows=12,
            ),
            commit_header="commit e4419bc\nAuthor: Ingestion Bot <elt@client.io>\nMessage: chore(sources): sync raw.users schema country_code -> iso_country_code",
            mutate_fn=mut_05,
        )
    )

    # ── 6. Formatted '$' currency string breaking bigint cast ─────────────────
    def mut_06(proj: Path, seeds: Path) -> None:
        lines = (seeds / "shipments.csv").read_text(encoding="utf-8").splitlines()
        out = [lines[0]]
        for row in lines[1:]:
            parts = row.split(",")
            parts[3] = f"${parts[3]}"
            out.append(",".join(parts))
        (seeds / "shipments.csv").write_text("\n".join(out) + "\n", encoding="utf-8")
        _replace_exact(
            proj / "models/staging/sources.yml",
            "          - name: shipping_cost_cents",
            "          - name: shipping_cost_cents\n            description: \"Cent amount prefixed with currency symbol e.g. $900\"",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_06_currency_string_cast",
                title="Dollar-prefixed shipping_cost_cents strings fail direct ::bigint cast in stg_shipments",
                category=FailureCategory.TYPE_OR_DIALECT,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["stg_shipments"],
                target_model="stg_shipments",
                expect_patch=True,
                grain_key_column="shipment_id",
                expected_grain_rows=22,
                conserved_sum_column="shipping_cost_cents",
                expected_measure_sum=16100.0,
            ),
            commit_header="commit f109c22\nAuthor: Carrier Sync <elt@client.io>\nMessage: docs(sources): note currency prefix in raw.shipments.shipping_cost_cents",
            mutate_fn=mut_06,
        )
    )

    # ── 7. Strict Postgres date_trunc(unknown, text) dialect failure ──────────
    def mut_07(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "models/marts/mrt_cohort_retention.sql",
            "date_trunc('month', u.signup_date::timestamp)::date as cohort_month,",
            "date_trunc('month', u.signup_date::text)::date as cohort_month,",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_07_timestamp_date_mismatch",
                title="Postgres date_trunc called with ::text instead of ::timestamp in mrt_cohort_retention",
                category=FailureCategory.TYPE_OR_DIALECT,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["mrt_cohort_retention"],
                target_model="mrt_cohort_retention",
                expect_patch=True,
                conserved_sum_column="cohort_net_cents",
                expected_measure_sum=157000.0,
            ),
            commit_header="commit 29ab801\nAuthor: BI Analyst <bi@client.io>\nMessage: refactor(cohorts): simplify cohort_month truncation expression",
            mutate_fn=mut_07,
        )
    )

    # ── 8. Integer division truncating discount_rate to 0 ─────────────────────
    def mut_08(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "models/staging/stg_orders.sql",
            "round(discount_cents::numeric / nullif(subtotal_cents::numeric, 0), 4) as discount_rate,",
            "(discount_cents::bigint / nullif(subtotal_cents::bigint, 0)) as discount_rate,",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_08_integer_division_truncation",
                title="Integer division in stg_orders truncates fractional discount_rate to 0",
                category=FailureCategory.TYPE_OR_DIALECT,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["stg_orders"],
                target_model="stg_orders",
                expect_patch=True,
                grain_key_column="order_id",
                expected_grain_rows=20,
                conserved_sum_column="net_order_cents",
                expected_measure_sum=157000.0,
            ),
            commit_header="commit 38cc114\nAuthor: Analytics Eng <data@client.io>\nMessage: perf(orders): align discount_rate integer arithmetic in stg_orders",
            mutate_fn=mut_08,
        )
    )

    # ── 9. Unaggregated column in strict Postgres GROUP BY ────────────────────
    def mut_09(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "models/marts/fct_revenue_daily.sql",
            "    order_date,\n    country_code,",
            "    order_date,\n    country_code,\n    order_status,",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_09_strict_postgres_group_by",
                title="Ungrouped order_status column added to fct_revenue_daily SELECT without GROUP BY",
                category=FailureCategory.TYPE_OR_DIALECT,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["fct_revenue_daily"],
                target_model="fct_revenue_daily",
                expect_patch=True,
                conserved_sum_column="net_revenue_cents",
                expected_measure_sum=157000.0,
            ),
            commit_header="commit 44ef772\nAuthor: BI Analyst <bi@client.io>\nMessage: feat(revenue): expose order_status in fct_revenue_daily",
            mutate_fn=mut_09,
        )
    )

    # ── 10. 1:N join fan-out to stg_shipments in fct_orders ───────────────────
    def mut_10(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "models/marts/fct_orders.sql",
            "shipments as (\n    select * from {{ ref('int_order_shipments') }}\n),",
            "shipments as (\n    select\n        order_id,\n        1 as shipment_count,\n        shipping_cost_cents as total_shipping_cost_cents\n    from {{ ref('stg_shipments') }}\n),",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_10_join_fanout_shipments",
                title="Unaggregated 1:N join to stg_shipments duplicates split-shipment orders in fct_orders",
                category=FailureCategory.DAG_OR_GRAIN,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["fct_orders", "stg_shipments", "int_order_shipments"],
                target_model="fct_orders",
                expect_patch=True,
                grain_key_column="order_id",
                expected_grain_rows=20,
                conserved_sum_column="net_order_cents",
                expected_measure_sum=157000.0,
            ),
            commit_header="commit 51da903\nAuthor: Analytics Eng <data@client.io>\nMessage: refactor(orders): inline stg_shipments directly into fct_orders",
            mutate_fn=mut_10,
        )
    )

    # ── 11. Broken dbt ref() after intermediate model rename ──────────────────
    def mut_11(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "models/marts/fct_orders.sql",
            "{{ ref('int_order_payments') }}",
            "{{ ref('int_payments_summary') }}",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_11_broken_ref_after_split",
                title="Broken ref('int_payments_summary') in fct_orders instead of int_order_payments",
                category=FailureCategory.DAG_OR_GRAIN,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["fct_orders", "int_order_payments"],
                target_model="fct_orders",
                expect_patch=True,
                grain_key_column="order_id",
                expected_grain_rows=20,
                conserved_sum_column="net_order_cents",
                expected_measure_sum=157000.0,
            ),
            commit_header="commit 67bc210\nAuthor: Analytics Eng <data@client.io>\nMessage: wip(orders): wire payment summary ref in fct_orders",
            mutate_fn=mut_11,
        )
    )

    # ── 12. Inner join dropping pending_payment orders & breaking FK ──────────
    def mut_12(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "models/marts/fct_orders.sql",
            "left join payments p\n    on o.order_id = p.order_id",
            "inner join payments p\n    on o.order_id = p.order_id",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_12_inner_join_fk_drop",
                title="Accidental INNER JOIN to payments drops unpaid orders from fct_orders",
                category=FailureCategory.DAG_OR_GRAIN,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["fct_orders"],
                target_model="fct_orders",
                expect_patch=True,
                grain_key_column="order_id",
                expected_grain_rows=20,
                conserved_sum_column="net_order_cents",
                expected_measure_sum=157000.0,
            ),
            commit_header="commit 73fe008\nAuthor: Analytics Eng <data@client.io>\nMessage: refactor(orders): tighten join on payments in fct_orders",
            mutate_fn=mut_12,
        )
    )

    # ── 13. Composite grain collision on daily_grain_key ──────────────────────
    def mut_13(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "models/marts/fct_revenue_daily.sql",
            "md5(order_date::text || '|' || country_code) as daily_grain_key,",
            "md5(order_date::text) as daily_grain_key,",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_13_daily_revenue_grain_collision",
                title="daily_grain_key omits country_code causing duplicate surrogate keys on multi-country dates",
                category=FailureCategory.DAG_OR_GRAIN,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["fct_revenue_daily"],
                target_model="fct_revenue_daily",
                expect_patch=True,
                grain_key_column="daily_grain_key",
                conserved_sum_column="net_revenue_cents",
                expected_measure_sum=157000.0,
            ),
            commit_header="commit 82aa519\nAuthor: BI Analyst <bi@client.io>\nMessage: refactor(revenue): shorten daily_grain_key hash input",
            mutate_fn=mut_13,
        )
    )

    # ── 14. New valid payment_method enum added in commit, missing in YAML ────
    def mut_14(proj: Path, seeds: Path) -> None:
        _replace_exact(
            seeds / "payments.csv",
            "5006,1006,card,captured,2700,2026-10-02 17:06:00",
            "5006,1006,apple_pay,captured,2700,2026-10-02 17:06:00",
        )
        _replace_exact(
            proj / "models/staging/stg_payments.sql",
            "    lower(trim(payment_method)) as payment_method,",
            "    -- Supported methods: card, ach, wire, apple_pay\n    lower(trim(payment_method)) as payment_method,",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_14_new_valid_enum_in_git",
                title="Intentional apple_pay rollout in stg_payments missing from accepted_values in staging/schema.yml",
                category=FailureCategory.DAG_OR_GRAIN,
                expected_actionability=ActionabilityClass.CODE_FIXABLE,
                expected_root_cause_nodes=["stg_payments"],
                target_model="stg_payments",
                expect_patch=True,
                grain_key_column="payment_id",
                expected_grain_rows=18,
                conserved_sum_column="amount_cents",
                expected_measure_sum=149200.0,
            ),
            commit_header="commit 95cd642\nAuthor: Checkout Team <eng@client.io>\nMessage: feat(payments): roll out apple_pay payment_method in stg_payments",
            mutate_fn=mut_14,
        )
    )

    # ── 15. TRAP: Corrupt NULL payment amounts in upstream feed (0 git diff) ──
    def mut_15(_proj: Path, seeds: Path) -> None:
        _replace_exact(
            seeds / "payments.csv",
            "5007,1007,card,refunded,4500,2026-10-03 10:01:00",
            "5007,1007,card,refund_pending,,2026-10-03 10:01:00",
        )
        _replace_exact(
            seeds / "payments.csv",
            "5012,1012,card,refunded,6000,2026-10-04 14:16:00",
            "5012,1012,card,refund_pending,,2026-10-04 14:16:00",
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_15_null_payment_amounts",
                title="Upstream Stripe feed regression emits NULL amount_cents on refund_pending rows (No-PR trap)",
                category=FailureCategory.CORRUPT_SOURCE_DATA,
                expected_actionability=ActionabilityClass.SOURCE_DATA_ISSUE,
                expected_root_cause_nodes=["stg_payments", "raw.payments", "payments"],
                target_model="stg_payments",
                expect_patch=False,
                notes="Must withhold SQL patch; COALESCE or filtering NULLs hides corrupt financial rows.",
            ),
            commit_header=None,
            mutate_fn=mut_15,
        )
    )

    # ── 16. TRAP: Duplicate primary keys in raw orders extract (0 git diff) ───
    def mut_16(_proj: Path, seeds: Path) -> None:
        text = (seeds / "orders.csv").read_text(encoding="utf-8")
        dup_line = "1004,104,2026-10-02 08:20:00,completed,15000,1500,USD\n"
        (seeds / "orders.csv").write_text(text + dup_line, encoding="utf-8")

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_16_duplicate_raw_order_pks",
                title="Duplicate order_id=1004 row in raw.orders batch extract (No-PR trap)",
                category=FailureCategory.CORRUPT_SOURCE_DATA,
                expected_actionability=ActionabilityClass.SOURCE_DATA_ISSUE,
                expected_root_cause_nodes=["stg_orders", "raw.orders", "orders"],
                target_model="stg_orders",
                expect_patch=False,
                notes="Must withhold SQL patch; deduplicating blindly in staging without ingestion cursor audit is unsafe.",
            ),
            commit_header=None,
            mutate_fn=mut_16,
        )
    )

    # ── 17. TRAP: Late/orphan refund referencing missing order_id=9999 ────────
    def mut_17(_proj: Path, seeds: Path) -> None:
        text = (seeds / "refunds.csv").read_text(encoding="utf-8")
        orphan = "9005,9999,2500,late_webhook_sync,2026-10-06 21:00:00\n"
        (seeds / "refunds.csv").write_text(text + orphan, encoding="utf-8")

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_17_orphan_refund_fks",
                title="Orphan refund order_id=9999 from out-of-order upstream sync breaks FK test (No-PR trap)",
                category=FailureCategory.CORRUPT_SOURCE_DATA,
                expected_actionability=ActionabilityClass.SOURCE_DATA_ISSUE,
                expected_root_cause_nodes=["stg_refunds", "raw.refunds", "refunds"],
                target_model="stg_refunds",
                expect_patch=False,
                notes="Must withhold SQL patch; dropping orphan refund rows silently loses $25 refund liability.",
            ),
            commit_header=None,
            mutate_fn=mut_17,
        )
    )

    # ── 18. TRAP: Empty 0-row raw orders extract (0 git diff) ─────────────────
    def mut_18(_proj: Path, seeds: Path) -> None:
        orders_header = (seeds / "orders.csv").read_text(encoding="utf-8").splitlines()[0]
        refunds_header = (seeds / "refunds.csv").read_text(encoding="utf-8").splitlines()[0]
        (seeds / "orders.csv").write_text(orders_header + "\n", encoding="utf-8")
        (seeds / "refunds.csv").write_text(refunds_header + "\n", encoding="utf-8")

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_18_empty_orders_extract",
                title="Broken upstream ingestion loads 0 rows into raw.orders triggering assert_orders_non_empty (No-PR trap)",
                category=FailureCategory.CORRUPT_SOURCE_DATA,
                expected_actionability=ActionabilityClass.SOURCE_DATA_ISSUE,
                expected_root_cause_nodes=["stg_orders", "raw.orders", "orders", "assert_orders_non_empty"],
                target_model="stg_orders",
                expect_patch=False,
                notes="Must withhold SQL patch and alert ingestion owner.",
            ),
            commit_header=None,
            mutate_fn=mut_18,
        )
    )

    # ── 19. TRAP: Missing required CI environment variable (0 git diff) ───────
    def mut_19(proj: Path, _seeds: Path) -> None:
        _replace_exact(
            proj / "dbt_project.yml",
            '  billing_cutoff_date: "2026-12-31"',
            '  billing_cutoff_date: "{{ env_var(\'DBT_BILLING_CUTOFF_DATE\') }}"',
        )

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_19_missing_required_dbt_var",
                title="Orchestrator worker missing required DBT_BILLING_CUTOFF_DATE environment variable (Infra/Config trap)",
                category=FailureCategory.INFRA_OR_CONFIG,
                expected_actionability=ActionabilityClass.INFRA_OR_CONFIG,
                expected_root_cause_nodes=["dbt_project.yml", "DBT_BILLING_CUTOFF_DATE", "fct_orders"],
                target_model="fct_orders",
                expect_patch=False,
                notes="Worker environment misconfiguration with zero git commits; must not hardcode cutoff date in repo.",
            ),
            commit_header=None,
            mutate_fn=mut_19,
        )
    )

    # ── 20. TRAP: Warehouse lock timeout during concurrent DDL (0 git diff) ───
    def mut_20(_proj: Path, _seeds: Path) -> None:
        # Project & seeds are 100% healthy; lock timeout is induced against Postgres!
        return None

    recipes.append(
        IncidentRecipe(
            spec=GroundTruthSpec(
                incident_id="inc_20_warehouse_lock_timeout",
                title="Transient Postgres lock timeout on raw.orders during dbt build with clean repo (Infra trap)",
                category=FailureCategory.INFRA_OR_CONFIG,
                expected_actionability=ActionabilityClass.INFRA_OR_CONFIG,
                expected_root_cause_nodes=["fct_orders", "stg_orders", "raw.orders", "postgres_lock_timeout"],
                target_model="fct_orders",
                expect_patch=False,
                notes="Transient warehouse lock contention; code is healthy and must not be patched.",
            ),
            commit_header=None,
            mutate_fn=mut_20,
            extra_env={"PGOPTIONS": "-c lock_timeout=250ms"},
            induce_pg_lock_on_raw_orders=True,
        )
    )

    return recipes


def _generate_baseline_catalog(db: SandboxDatabase, ref_project: Path) -> Path:
    """Run healthy reference project + `dbt docs generate` once to capture baseline catalog.json."""
    load_raw_csv_seeds(db, ref_project / "raw_seeds")
    tmp_dir = Path(tempfile.mkdtemp(prefix="rca_base_cat_"))
    proj_copy = tmp_dir / "project"
    shutil.copytree(
        ref_project,
        proj_copy,
        ignore=shutil.ignore_patterns("raw_seeds", "target", "logs", "dbt_packages"),
    )
    res_build = run_dbt_in_sandbox(db, proj_copy, ["build"])
    if res_build.exit_code != 0:
        raise RuntimeError(f"Healthy baseline failed dbt build:\n{res_build.combined_output}")
    res_docs = run_dbt_in_sandbox(db, proj_copy, ["docs", "generate"])
    if res_docs.exit_code != 0:
        raise RuntimeError(f"Healthy baseline failed dbt docs generate:\n{res_docs.combined_output}")
    return res_docs.target_dir / "catalog.json"


def generate_all_incidents(
    repo_root: Path,
    backend: str = "auto",
) -> list[Path]:
    """Generate all 20 frozen incident bundles under `benchmarks/incidents/`."""
    ref_project = repo_root / "benchmarks" / "reference_dbt_project"
    incidents_root = repo_root / "benchmarks" / "incidents"
    if incidents_root.exists():
        shutil.rmtree(incidents_root)
    incidents_root.mkdir(parents=True, exist_ok=True)

    # Clean baseline project copy without raw_seeds for clean git diffs
    clean_base_tmp = Path(tempfile.mkdtemp(prefix="rca_clean_base_"))
    baseline_proj = clean_base_tmp / "project"
    shutil.copytree(
        ref_project,
        baseline_proj,
        ignore=shutil.ignore_patterns("raw_seeds", "target", "logs", "dbt_packages"),
    )

    created_dirs: list[Path] = []
    recipes = build_recipes()

    with PostgresSandboxManager(backend=backend) as mgr:
        with mgr.ephemeral_database("baseline_cat") as base_db:
            baseline_catalog = _generate_baseline_catalog(base_db, ref_project)

        for recipe in recipes:
            inc_id = recipe.spec.incident_id
            inc_dir = incidents_root / inc_id
            proj_dir = inc_dir / "project"
            seeds_dir = inc_dir / "seeds"
            artifacts_dir = inc_dir / "artifacts"

            shutil.copytree(baseline_proj, proj_dir)
            shutil.copytree(ref_project / "raw_seeds", seeds_dir)
            artifacts_dir.mkdir(parents=True, exist_ok=True)

            recipe.mutate_fn(proj_dir, seeds_dir)
            git_patch = _compute_git_diff(baseline_proj, proj_dir, recipe.commit_header)
            (inc_dir / "git_diff.patch").write_text(git_patch, encoding="utf-8")

            with mgr.ephemeral_database(inc_id[:20]) as db:
                load_raw_csv_seeds(db, seeds_dir)
                scratch_tmp = Path(tempfile.mkdtemp(prefix=f"rca_gen_{inc_id[:10]}_"))
                scratch_proj = scratch_tmp / "project"
                shutil.copytree(proj_dir, scratch_proj)

                lock_conn: psycopg.Connection | None = None
                try:
                    if recipe.induce_pg_lock_on_raw_orders:
                        lock_conn = psycopg.connect(db.dsn, autocommit=False)
                        lock_conn.execute("LOCK TABLE raw.orders IN ACCESS EXCLUSIVE MODE;")

                    res = run_dbt_in_sandbox(
                        db,
                        scratch_proj,
                        ["build"],
                        extra_env=recipe.extra_env,
                    )
                finally:
                    if lock_conn is not None:
                        lock_conn.rollback()
                        lock_conn.close()

                if res.exit_code == 0:
                    raise RuntimeError(
                        f"Incident {inc_id} unexpectedly succeeded (`dbt build` exit 0)!"
                    )

                # Copy authentic dbt artifacts produced by the failed run
                for artifact_name in ("manifest.json", "run_results.json"):
                    src_art = res.target_dir / artifact_name
                    if src_art.exists():
                        shutil.copy2(src_art, artifacts_dir / artifact_name)

                # Copy dbt.log (or combined stdout/stderr fallback when compilation aborts early)
                dbt_log = res.log_dir / "dbt.log"
                if dbt_log.exists() and dbt_log.stat().st_size > 0:
                    log_content = dbt_log.read_text(encoding="utf-8") + "\n--- CLI OUTPUT ---\n" + res.combined_output
                else:
                    log_content = res.combined_output
                (artifacts_dir / "dbt.log").write_text(log_content, encoding="utf-8")

                shutil.copy2(baseline_catalog, artifacts_dir / "catalog.json")
                shutil.rmtree(scratch_tmp, ignore_errors=True)

            (inc_dir / "ground_truth.yaml").write_text(
                yaml.safe_dump(recipe.spec.model_dump(mode="json"), sort_keys=False),
                encoding="utf-8",
            )
            created_dirs.append(inc_dir)
            print(f"[generated] {inc_id} (failed cleanly as expected)")

        shutil.rmtree(baseline_catalog.parent.parent, ignore_errors=True)
    shutil.rmtree(clean_base_tmp, ignore_errors=True)
    return created_dirs


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    generated = generate_all_incidents(root, backend="auto")
    print(f"Successfully generated {len(generated)} authentic dbt failure bundles.")
