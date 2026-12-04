- `happy_hour.max_discount` caps the `percent_off` discount in api-sats, as
  its schema and Pricing Studio say (0 = no cap). Before, it took that many
  api-sats off on top of the percent discount, so "50% off, at most 10 sats"
  priced a 100-sat call at 40 instead of 90. A happy hour with `max_discount`
  and no `percent_off` no longer gives a flat discount. `PriceModifier` gains
  `max_discount_sats` for the cap.
