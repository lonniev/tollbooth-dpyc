- A second request for a courier channel that can still be answered no longer
  replaces it. The connection the request is bound to (`request_npub_proof`,
  `request_peer_grant`, `request_signature`) gets the open request's nonce and
  rendezvous relay back, with `request_still_open: true`, and the patron gets no
  second DM. Before, the second request minted a new nonce, so a reply to the
  first DM, or a collect with the first nonce, was refused with
  `courier_nonce_mismatch` before anything was read (Task Booth, 2026-11-29).
  A request stays answerable until its DM leaves the relays (`DM_EXPIRES_IN`,
  ten minutes) or its nonce expires; after that a new request opens a fresh
  channel as before.
- An unbound channel (`request_credential_channel`, patron credentials,
  Authority onboarding) is not handed to whoever asks, since anyone may ask for
  one: a second ask is refused with `courier_channel_busy` until the open
  request can no longer be answered. This replaces the fixed 120-second spacing.
- A collect on a process that remembers an older channel no longer refuses the
  current nonce. On a nonce mismatch, `_resolve_pinned_record` reads the
  vault's record, which every process writes, and adopts it when its nonce
  matches.
