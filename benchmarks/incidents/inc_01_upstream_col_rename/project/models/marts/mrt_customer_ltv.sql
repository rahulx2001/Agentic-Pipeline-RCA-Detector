with users as (
    select * from {{ ref('stg_users') }}
),

order_totals as (
    select
        user_id,
        count(*)::int as lifetime_orders,
        sum(net_order_cents)::bigint as lifetime_net_order_cents,
        sum(paid_amount_cents)::bigint as lifetime_paid_cents
    from {{ ref('fct_orders') }}
    group by user_id
),

subs as (
    select * from {{ ref('int_user_subscriptions') }}
)

select
    u.customer_id as user_id,
    u.email,
    u.country_code,
    u.plan_tier,
    u.signup_date,
    coalesce(ot.lifetime_orders, 0)::int as lifetime_orders,
    coalesce(ot.lifetime_net_order_cents, 0)::bigint as lifetime_net_order_cents,
    coalesce(ot.lifetime_paid_cents, 0)::bigint as lifetime_paid_cents,
    coalesce(s.active_mrr_cents, 0)::bigint as active_mrr_cents
from users u
left join order_totals ot
    on u.customer_id = ot.user_id
left join subs s
    on u.customer_id = s.user_id
