with shipments as (
    select * from {{ ref('stg_shipments') }}
)

select
    order_id,
    count(*)::int as shipment_count,
    sum(shipping_cost_cents)::bigint as total_shipping_cost_cents,
    min(shipped_at) as first_shipped_at,
    max(shipped_at) as last_shipped_at
from shipments
group by order_id
