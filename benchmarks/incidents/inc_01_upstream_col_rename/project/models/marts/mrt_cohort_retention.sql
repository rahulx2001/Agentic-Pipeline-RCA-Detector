with users as (
    select * from {{ ref('stg_users') }}
),

orders as (
    select * from {{ ref('fct_orders') }}
)

select
    date_trunc('month', u.signup_date::timestamp)::date as cohort_month,
    date_trunc('month', o.order_date::timestamp)::date as activity_month,
    count(distinct u.customer_id)::int as active_users,
    count(o.order_id)::int as cohort_orders,
    coalesce(sum(o.net_order_cents), 0)::bigint as cohort_net_cents
from users u
left join orders o
    on u.customer_id = o.user_id
group by 1, 2
