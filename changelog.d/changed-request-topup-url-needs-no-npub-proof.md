- `request_topup_url` no longer asks for proof of npub ownership. Anyone can
  get a payable top-up URL for any npub, as anyone can ask a Lightning
  address for an invoice: the credits land only on the npub the URL names.
  `check_balance`, `account_statement`, `check_payment` and
  `purchase_credits` still need that proof, as does every other patron tool,
  and peer grants still work on those four. There is no rate limit on the
  new path. In certified mode each URL is a `certify_credits` call at the
  Authority, whose fee is spent whether or not the invoice is paid, so an
  Operator can now be made to spend it.
