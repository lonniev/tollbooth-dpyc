- `surge_pricing` now counts every patron's calls of the tool in a
  rolling `window` (short form: `15m`, `1h`, `24h`; units m, h or d).
  The default is still `1h`, so a model that omits `window` keeps a
  one-hour count, now rolling rather than the current UTC hour. A bad
  format is a `ConfigError` and the step is skipped. The count uses the
  same per-minute `tool_demand` rows as a global `periodic_refresh`,
  and pruning keeps rows for the longest surge window as well as the
  longest global periodic window. When the count can't be read, the
  call is refused without charging.
