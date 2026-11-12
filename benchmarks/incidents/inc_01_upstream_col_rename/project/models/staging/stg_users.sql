with source as (
    select * from {{ source('raw', 'users') }}
)

select
    user_id as customer_id,
    lower(trim(email)) as email,
    signup_date::date as signup_date,
    upper(trim(country_code)) as country_code,
    lower(trim(plan_tier)) as plan_tier
from source
