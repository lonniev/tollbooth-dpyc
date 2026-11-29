- `request_npub_proof`, `request_peer_grant` and `request_signature` now
  pass through the `courier_url` `open_channel` already builds, for a
  fresh request and for one that is still open. The response message tells
  the agent to give the user that link, so a patron can read and answer the
  DM in the browser at `https://courier.tollbooth-dpyc.com`. The link is
  omitted when `open_channel` does not return one.
