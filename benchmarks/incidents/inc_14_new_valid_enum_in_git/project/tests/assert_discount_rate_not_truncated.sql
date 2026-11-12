-- Singular data test: discounted orders must have non-zero fractional discount_rate.
select
    order_id,
    subtotal_cents,
    discount_cents,
    discount_rate
from {{ ref('stg_orders') }}
where discount_cents > 0
  and subtotal_cents > discount_cents
  and discount_rate <= 0
