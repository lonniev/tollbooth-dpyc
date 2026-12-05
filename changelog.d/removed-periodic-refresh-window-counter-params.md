- `periodic_refresh` no longer has the `current_window_count` and
  `window_start` params. They were never written by the runtime. A stored
  step that still has them loads and ignores them.
