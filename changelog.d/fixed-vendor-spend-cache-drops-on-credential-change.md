- `network_vendor_spend` drops its one-hour snapshot when Authority operator
  credentials are delivered, rotated, or forgotten, so a newly vaulted vendor
  key shows up on the next read. `force_refresh` still skips a fresh cache and
  replaces the stored snapshot.
