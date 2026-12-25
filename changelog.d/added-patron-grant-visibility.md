- A patron can list live holder grants and peer grants (`list_active_grants`)
  and revoke selected holder connections or peers (`revoke_holder_grants`,
  `revoke_peer_grants`) without wiping saved third-party credentials.
  Holder wallets keep a short client label, origin, user agent and grant
  time. A holder signing itself out needs no extra confirmation; revoking
  any other connection, or every connection, from a holder session asks
  the patron to confirm by Secure Courier. `revoke_peer_grant` is unchanged.
