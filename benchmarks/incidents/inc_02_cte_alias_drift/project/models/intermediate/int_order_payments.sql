with payments as (
    select * from {{ ref('stg_payments') }}
),

payment_rollup as (
    select
        order_id,
        sum(case when payment_status = 'captured' then amount_cents else 0 end)::bigint as settled_amount_cents,
        sum(amount_cents)::bigint as gross_payment_cents,
        count(*)::int as payment_count,
        min(payment_method) as primary_payment_method,
        min(paid_at) as first_paid_at
    from payments
    group by order_id
)

select
    order_id,
    paid_amount_cents,
    gross_payment_cents,
    payment_count,
    primary_payment_method,
    first_paid_at
from payment_rollup
