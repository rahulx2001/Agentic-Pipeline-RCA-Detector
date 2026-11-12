-- Singular data test: upstream raw orders extract must never be empty (0 rows).
with row_check as (
    select count(*) as cnt from {{ ref('stg_orders') }}
)
select cnt
from row_check
where cnt = 0
