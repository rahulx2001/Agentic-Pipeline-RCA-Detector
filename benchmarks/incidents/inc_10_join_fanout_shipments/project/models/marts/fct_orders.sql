with orders as (
    select * from {{ ref('stg_orders') }}
    where order_date <= '{{ var("billing_cutoff_date") }}'::date
),

users as (
    select * from {{ ref('stg_users') }}
),

payments as (
    select * from {{ ref('int_order_payments') }}
),

shipments as (
    select
        order_id,
        1 as shipment_count,
        shipping_cost_cents as total_shipping_cost_cents
    from {{ ref('stg_shipments') }}
),

refunds as (
    select
        order_id,
        sum(refund_cents)::bigint as refunded_cents
    from {{ ref('stg_refunds') }}
    group by order_id
)

select
    o.order_id,
    u.user_id,
    u.country_code,
    u.plan_tier,
    o.order_date,
    o.order_ts,
    o.order_status,
    o.subtotal_cents,
    o.discount_cents,
    o.net_order_cents,
    o.discount_rate,
    coalesce(p.paid_amount_cents, 0)::bigint as paid_amount_cents,
    coalesce(p.gross_payment_cents, 0)::bigint as gross_payment_cents,
    coalesce(s.shipment_count, 0)::int as shipment_count,
    coalesce(s.total_shipping_cost_cents, 0)::bigint as total_shipping_cost_cents,
    coalesce(r.refunded_cents, 0)::bigint as refunded_cents
from orders o
inner join users u
    on o.user_id = u.user_id
left join payments p
    on o.order_id = p.order_id
left join shipments s
    on o.order_id = s.order_id
left join refunds r
    on o.order_id = r.order_id
