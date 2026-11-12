with source as (
    select * from {{ source('raw', 'payments') }}
)

select
    payment_id,
    order_id,
    -- Supported methods: card, ach, wire, apple_pay
    lower(trim(payment_method)) as payment_method,
    lower(trim(payment_status)) as payment_status,
    amount_cents::bigint as amount_cents,
    paid_at::timestamp as paid_at
from source
