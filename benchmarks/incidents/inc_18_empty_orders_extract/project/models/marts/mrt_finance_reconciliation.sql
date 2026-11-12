with orders as (
    select * from {{ ref('fct_orders') }}
)

select
    order_id,
    order_date,
    order_status,
    net_order_cents,
    gross_payment_cents,
    paid_amount_cents,
    refunded_cents,
    (gross_payment_cents - refunded_cents)::bigint as net_settled_cents,
    case
        when order_status = 'pending_payment' and gross_payment_cents = 0 then 'awaiting_settlement'
        when refunded_cents > 0 and refunded_cents = gross_payment_cents then 'fully_refunded'
        when refunded_cents > 0 and refunded_cents < gross_payment_cents then 'partially_refunded'
        when paid_amount_cents = net_order_cents then 'reconciled'
        else 'variance_detected'
    end as reconciliation_state
from orders
