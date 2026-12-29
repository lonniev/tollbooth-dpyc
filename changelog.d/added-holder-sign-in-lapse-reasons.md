- A refused refresh now names why the holder signed out. The token endpoint
  still answers `invalid_grant`; `error_description` begins with
  `holder_reset:refresh_replayed`, `refresh_expired`, or `refresh_unknown`.
  Every holder reset is logged with the reason and a short holder id. A
  `proof_invalid` refusal of an expired or revoked held grant includes
  `expires_at`, `lifetime_seconds`, and, when revoked, `revoked_before`.
