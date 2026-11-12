with source as (
    select * from {{ source('raw', 'subscriptions') }}
)

select
    subscription_id,
    user_id,
    monthly_price_cents::bigint as monthly_price_cents,
    started_at::timestamp as started_at,
    lower(trim(sub_status)) as sub_status
from source
