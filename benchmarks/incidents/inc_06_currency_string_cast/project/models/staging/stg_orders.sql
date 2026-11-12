with source as (
    select * from {{ source('raw', 'orders') }}
)

select
    order_id,
    user_id,
    order_ts::timestamp as order_ts,
    (order_ts::timestamp)::date as order_date,
    lower(trim(status)) as order_status,
    subtotal_cents::bigint as subtotal_cents,
    discount_cents::bigint as discount_cents,
    (subtotal_cents - discount_cents)::bigint as net_order_cents,
    round(discount_cents::numeric / nullif(subtotal_cents::numeric, 0), 4) as discount_rate,
    upper(trim(currency)) as currency
from source
