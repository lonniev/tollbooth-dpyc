- A `periodic_refresh` step with `scope: "global"` (the default) limits by
  every patron's calls of the tool in the last `window_duration`. Before, it
  read a `current_window_count` param that nothing ever wrote, so the limit
  never applied. The count is summed from the `tool_demand` counters, which
  now keep one row per tool per UTC minute (`YYYY-MM-DDTHH:MM`) instead of
  per hour. Surge pricing sums the current hour's minutes, so it reads the
  same count as before. When the count can't be read, the call is refused
  without charging, as for per-patron counts. Calls are counted after they
  succeed, so concurrent calls can go a few over the limit. At deploy, the
  current hour's old count reads as its first minute. No table change.
- Per-minute demand rows are pruned once an hour per process. They are kept
  for the longest global window in the active model and at least a day.
  Without an active model nothing is pruned. Lifetime totals are never pruned.
