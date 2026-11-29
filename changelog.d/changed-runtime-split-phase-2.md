- Six more tool groups register from their own `tollbooth/tools/*` module instead
  of inline in `register_standard_tools`: the onboarding-status tools (joining
  `session_status` in `tools/session.py`), the property tools, the OAuth2 pair,
  `list_canonical_identities`, the Nostr profile tools (new
  `tools/nostr_profile.py`) and the OTS notarization tools. Each module's
  `register` keeps its group's conditional registry pruning. Tool names, schemas,
  descriptions, instructions and registration order are unchanged; the
  tool-surface snapshot is identical.
