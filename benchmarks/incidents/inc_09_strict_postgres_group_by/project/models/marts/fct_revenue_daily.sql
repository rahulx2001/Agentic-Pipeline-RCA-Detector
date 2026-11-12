with orders as (
    select * from {{ ref('fct_orders') }}
)

select
    md5(order_date::text || '|' || country_code) as daily_grain_key,
    order_date,
    country_code,
    order_status,
    count(*)::int as order_count,
    sum(subtotal_cents)::bigint as gross_revenue_cents,
    sum(net_order_cents)::bigint as net_revenue_cents,
    sum(paid_amount_cents)::bigint as paid_revenue_cents,
    sum(refunded_cents)::bigint as refunded_revenue_cents
from orders
group by order_date, country_code
