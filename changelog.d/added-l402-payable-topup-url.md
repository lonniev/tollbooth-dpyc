- **Opt-in L402 top-up (prototype).** `register_topup_route(mcp, rt, tool, base_url=…)` adds a
  `request_topup_url` tool and a `GET /topup` route. The tool returns an HTTPS URL; a GET on
  it answers HTTP 402 with `WWW-Authenticate: L402 macaroon="…", invoice="<bolt11>"`, and a
  retry carrying `Authorization: L402 <macaroon>:<preimage>` credits the balance. The invoice
  and the credit come from the existing `purchase_credits` / `check_payment` paths (now
  `buy_credits` / `settle_payment`), so crediting stays once-only via `credited_invoices`.
  Tokens are real v2 macaroons (`tollbooth.l402`) that lnget parses, keyed from the
  operator's nsec. Design: `docs/l402-topup.md`.
