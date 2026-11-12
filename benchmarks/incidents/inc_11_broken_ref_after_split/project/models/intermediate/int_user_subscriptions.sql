with subscriptions as (
    select * from {{ ref('stg_subscriptions') }}
)

select
    user_id,
    sum(case when sub_status = 'active' then monthly_price_cents else 0 end)::bigint as active_mrr_cents,
    count(*) filter (where sub_status = 'active')::int as active_sub_count
from subscriptions
group by user_id
