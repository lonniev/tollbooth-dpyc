- `service_status` and `held_identities` register from `tollbooth/tools/status.py`
  (keyword-only `slug`, `service_name`, `service_version`), and `request_echo` from
  `tollbooth/tools/request_echo.py`, which now also holds its `_as_plain_dict`
  helper. Names, schemas, descriptions and order are unchanged; the tool-surface
  snapshot is identical.
