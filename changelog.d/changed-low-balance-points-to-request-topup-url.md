- A low-balance warning, an `insufficient_balance` error, and the MCP
  instructions now name both usual ways an agent can top up a patron, as
  equal options: `purchase_credits` then `check_payment`, or
  `request_topup_url` (free, no npub proof) for an L402 URL that funds
  the named npub. The warning keeps `purchase_command` and adds
  `topup_tool` and `topup_command`. It does not mint a URL.
