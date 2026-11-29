- Eight private `_npub_to_hex` copies are now one `tollbooth.npub.npub_to_hex`.
  Every call site sees exactly what it saw before: the credential, proof and
  signature paths keep the strict checks, and the other five keep pynostr's
  plain decode through `strict=False`. `nostr_audit` and `oauth2_collector`
  keep their own rules in thin adapters around it. The unused
  `nostr_diagnostics.DiagnosticError` is gone.
