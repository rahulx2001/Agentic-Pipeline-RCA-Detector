with source as (
    select * from {{ source('raw', 'refunds') }}
)

select
    refund_id,
    order_id,
    refund_cents::bigint as refund_cents,
    lower(trim(reason)) as refund_reason,
    refunded_at::timestamp as refunded_at
from source
