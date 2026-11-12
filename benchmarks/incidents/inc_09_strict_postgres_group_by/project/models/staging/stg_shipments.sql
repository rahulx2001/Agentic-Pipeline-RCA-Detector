with source as (
    select * from {{ source('raw', 'shipments') }}
)

select
    shipment_id,
    order_id,
    lower(trim(carrier)) as carrier,
    shipping_cost_cents::bigint as shipping_cost_cents,
    shipped_at::timestamp as shipped_at
from source
