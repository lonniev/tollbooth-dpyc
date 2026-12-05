- **L402 top-up (prototype), a standard tool.** `register_standard_tools` now also registers
  `request_topup_url` and a `GET /topup` route, so every Operator gets them. The tool returns an
  HTTPS URL on the Operator's own host (from the registry's `service_url`; a missing or unusable
  one is a `topup_url_unavailable` situation raised before anything is invoiced or certified). A
  GET on it answers HTTP 402 with `WWW-Authenticate: L402 macaroon="…", invoice="<bolt11>"`, and a
  retry carrying `Authorization: L402 <macaroon>:<preimage>` credits the balance. The invoice and
  the credit come from the existing `purchase_credits` / `check_payment` paths (now `buy_credits` /
  `settle_payment`), so crediting stays once-only via `credited_invoices`. Tokens are real v2
  macaroons (`tollbooth.l402`) that lnget parses, keyed from the operator's nsec. Design:
  `docs/l402-topup.md`.
