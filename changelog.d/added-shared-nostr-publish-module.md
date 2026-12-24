- Tollbooth MCPs can import `tollbooth.nostr_publish` to sign kind-1 notes,
  NIP-23 articles, NIP-65 relay lists, and kind-0 bot profiles, encode NIP-19
  `nevent`/`naddr` pointers, and fan a signed event out to relays without
  duplicating Schnorr signing or per-relay OK handling.
