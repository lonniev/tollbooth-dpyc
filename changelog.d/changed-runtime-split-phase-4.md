- The field-level credential tools (`update_patron_credential`,
  `update_operator_credential`, `delete_patron_credential`,
  `delete_operator_credential`, `get_patron_credential_fields`) register from the
  new `tollbooth/tools/credentials.py` instead of inline in
  `register_standard_tools`. Names, schemas, descriptions and order are
  unchanged; the tool-surface snapshot is identical.
